//! NVDEC hardware decoder using FFmpeg's CUVID decoders.
//!
//! This uses FFmpeg's cuvid decoders (h264_cuvid, hevc_cuvid, av1_cuvid, etc.)
//! which decode directly on the GPU using NVIDIA's NVDEC hardware.
//!
//! The decoded frames come out in NV12 format in CUDA memory.
//!
//! # Zero-Copy Path
//!
//! When GpuResources are provided, we use HwDecodeSurfacePool for efficient rendering:
//! 1. Pre-allocate wgpu textures in a pool
//! 2. Decode to CUDA memory (NVDEC)
//! 3. Copy directly from CUDA to wgpu textures (bypassing CPU)
//! 4. Renderer binds the textures directly

use std::ptr;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use ffmpeg_next as ffmpeg;
use ffmpeg_next::ffi;

use super::decoder::{VideoDecoder, VideoInfo};
use super::frame::{CpuFrame, PixelFormat, VideoFrame};
use super::gpu_frame::GpuFrame;
use crate::cuda::wgpu_interop::{
    copy_frame_to_shared_surface, HwDecodeSurfacePool, ZeroCopySharedPool,
};
use crate::render::GpuResources;

/// Interop capability levels
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteropCapability {
    /// True zero-copy: CUDA-Vulkan shared memory, no CPU involved
    TrueZeroCopy,
    /// Efficient staging: pre-allocated wgpu textures, still CPU roundtrip
    EfficientStaging,
    /// CPU fallback: no hardware acceleration for upload
    CpuFallback,
}

/// NVDEC hardware decoder using FFmpeg's CUVID decoders.
///
/// Field order matters for Drop! Rust drops fields in declaration order.
/// We must drop pools BEFORE hw_device_ctx to ensure CUDA resources are
/// released before FFmpeg cleans up its CUDA context.
pub struct NvdecDecoder {
    decoder: ffmpeg::decoder::Video,
    info: VideoInfo,
    time_base: f64,
    /// GPU resources for zero-copy rendering
    gpu_resources: Option<GpuResources>,
    /// True zero-copy pool (CUDA-Vulkan interop)
    /// MUST be before hw_device_ctx for correct drop order!
    zero_copy_pool: Option<Arc<ZeroCopySharedPool>>,
    /// Fallback surface pool for efficient staging
    /// MUST be before hw_device_ctx for correct drop order!
    surface_pool: Option<Arc<HwDecodeSurfacePool>>,
    /// Hardware device context (must be kept alive)
    /// Dropped LAST to ensure CUDA pools clean up first
    hw_device_ctx: HwDeviceContext,
    /// Whether pool has been initialized
    pool_initialized: bool,
    /// Detected interop capability
    interop_capability: InteropCapability,
}

/// Wrapper to manage the hardware device context lifetime
struct HwDeviceContext {
    ptr: *mut ffi::AVBufferRef,
}

impl HwDeviceContext {
    /// Get the raw CUDA context (CUcontext) from FFmpeg's hardware device context.
    ///
    /// This extracts the CUcontext from AVHWDeviceContext -> hwctx -> AVCUDADeviceContext.
    /// The context is needed for CUDA-Vulkan interop to import external memory.
    pub fn cuda_context(&self) -> Option<*mut std::ffi::c_void> {
        if self.ptr.is_null() {
            return None;
        }

        unsafe {
            // AVBufferRef.data points to AVHWDeviceContext
            let buf_ref = *self.ptr;
            if buf_ref.data.is_null() {
                return None;
            }

            // Cast to AVHWDeviceContext
            let hw_device_ctx = buf_ref.data as *const ffi::AVHWDeviceContext;
            if (*hw_device_ctx).hwctx.is_null() {
                return None;
            }

            // hwctx points to AVCUDADeviceContext
            // AVCUDADeviceContext layout: { CUcontext cuda_ctx; CUstream stream; ... }
            // The first field is cuda_ctx (a pointer)
            let cuda_device_ctx = (*hw_device_ctx).hwctx as *const *mut std::ffi::c_void;
            let cuda_ctx = *cuda_device_ctx;

            if cuda_ctx.is_null() {
                log::warn!("FFmpeg CUDA context is NULL");
                return None;
            }

            Some(cuda_ctx)
        }
    }
}

impl Drop for HwDeviceContext {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::av_buffer_unref(&mut self.ptr);
            }
        }
    }
}

// Safety: The context is thread-safe once created
unsafe impl Send for HwDeviceContext {}
unsafe impl Sync for HwDeviceContext {}
unsafe impl Send for NvdecDecoder {}

impl NvdecDecoder {
    /// Create a new NVDEC decoder for the given stream.
    ///
    /// This will:
    /// 1. Find the appropriate cuvid decoder (e.g., av1_cuvid)
    /// 2. Create a CUDA hardware device context
    /// 3. Configure the decoder to use hardware acceleration
    /// 4. Create HwDecodeSurfacePool for zero-copy if gpu_resources provided
    pub fn new(stream: &ffmpeg::Stream, gpu_resources: Option<GpuResources>) -> Result<Self> {
        let codec_params = stream.parameters();
        let codec_id = codec_params.id();

        // Get the cuvid decoder name for this codec
        let cuvid_name = Self::get_cuvid_decoder_name(codec_id)
            .ok_or_else(|| anyhow!("No CUVID decoder for codec {:?}", codec_id))?;

        // Find the cuvid decoder
        let cuvid_decoder = ffmpeg::decoder::find_by_name(cuvid_name)
            .ok_or_else(|| anyhow!("CUVID decoder '{}' not found in FFmpeg", cuvid_name))?;

        // Create decoder context
        let mut context = ffmpeg::codec::context::Context::new_with_codec(cuvid_decoder);

        // Set parameters from stream
        context.set_parameters(codec_params)?;

        // Create CUDA hardware device context
        let hw_device_ctx = Self::create_cuda_device_context()?;

        // Set the hardware device context on the decoder
        unsafe {
            let ctx_ptr = context.as_mut_ptr();
            // Increase reference count since decoder will hold a reference
            (*ctx_ptr).hw_device_ctx = ffi::av_buffer_ref(hw_device_ctx.ptr);
            if (*ctx_ptr).hw_device_ctx.is_null() {
                return Err(anyhow!("Failed to reference hw_device_ctx"));
            }
        }

        // Open the decoder
        let decoder = context.decoder().video()?;

        let time_base = stream.time_base();
        let time_base_f64 = time_base.numerator() as f64 / time_base.denominator() as f64;

        let fps = stream.avg_frame_rate().numerator() as f64
            / stream.avg_frame_rate().denominator().max(1) as f64;

        let duration = if stream.duration() > 0 {
            Some(stream.duration() as f64 * time_base_f64)
        } else {
            None
        };

        let info = VideoInfo {
            width: decoder.width(),
            height: decoder.height(),
            fps: if fps > 0.0 { fps } else { 30.0 },
            duration,
            codec_name: format!("{} (NVDEC)", cuvid_name),
        };

        log::info!(
            "NVDEC decoder initialized: {}x{} @ {:.2}fps, codec: {}",
            info.width,
            info.height,
            info.fps,
            info.codec_name
        );

        // Detect interop capability
        let interop_capability = if let Some(ref resources) = gpu_resources {
            if crate::cuda::is_zero_copy_available(&resources.adapter) {
                InteropCapability::TrueZeroCopy
            } else {
                InteropCapability::EfficientStaging
            }
        } else {
            InteropCapability::CpuFallback
        };

        Ok(Self {
            decoder,
            info,
            time_base: time_base_f64,
            gpu_resources,
            zero_copy_pool: None, // Created lazily
            surface_pool: None,   // Created lazily
            hw_device_ctx,        // Dropped LAST (after pools)
            pool_initialized: false,
            interop_capability,
        })
    }

    /// Get the CUVID decoder name for a given codec ID.
    fn get_cuvid_decoder_name(codec_id: ffmpeg::codec::Id) -> Option<&'static str> {
        match codec_id {
            ffmpeg::codec::Id::H264 => Some("h264_cuvid"),
            ffmpeg::codec::Id::HEVC => Some("hevc_cuvid"),
            ffmpeg::codec::Id::VP8 => Some("vp8_cuvid"),
            ffmpeg::codec::Id::VP9 => Some("vp9_cuvid"),
            ffmpeg::codec::Id::AV1 => Some("av1_cuvid"),
            ffmpeg::codec::Id::MPEG1VIDEO => Some("mpeg1_cuvid"),
            ffmpeg::codec::Id::MPEG2VIDEO => Some("mpeg2_cuvid"),
            ffmpeg::codec::Id::MPEG4 => Some("mpeg4_cuvid"),
            ffmpeg::codec::Id::VC1 => Some("vc1_cuvid"),
            ffmpeg::codec::Id::MJPEG => Some("mjpeg_cuvid"),
            _ => None,
        }
    }

    /// Create a CUDA hardware device context.
    fn create_cuda_device_context() -> Result<HwDeviceContext> {
        let mut hw_device_ctx: *mut ffi::AVBufferRef = ptr::null_mut();

        // Find CUDA device type
        let cuda_type = unsafe {
            let type_name = std::ffi::CString::new("cuda").unwrap();
            ffi::av_hwdevice_find_type_by_name(type_name.as_ptr())
        };

        if cuda_type == ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_NONE {
            return Err(anyhow!("CUDA hardware device type not found"));
        }

        // Create the hardware device context
        let ret = unsafe {
            ffi::av_hwdevice_ctx_create(
                &mut hw_device_ctx,
                cuda_type,
                ptr::null(), // Use default device
                ptr::null_mut(),
                0,
            )
        };

        if ret < 0 {
            return Err(anyhow!(
                "Failed to create CUDA hardware device context: {}",
                ffmpeg::Error::from(ret)
            ));
        }

        Ok(HwDeviceContext { ptr: hw_device_ctx })
    }

    /// Convert a decoded frame to VideoFrame.
    ///
    /// Hardware decoded frames need to be transferred from GPU to CPU,
    /// or we keep them in GPU memory for zero-copy rendering.
    fn convert_frame(&mut self, frame: &ffmpeg::frame::Video) -> Result<VideoFrame> {
        let pts = frame.pts().unwrap_or(0) as f64 * self.time_base;

        // Check if this is a hardware frame
        let is_hw_frame = unsafe {
            let frame_ptr = frame.as_ptr();
            !(*frame_ptr).hw_frames_ctx.is_null()
        };

        if is_hw_frame {
            // Hardware frame - transfer to CPU or use GPU path
            self.convert_hw_frame(frame, pts)
        } else {
            // Software frame (shouldn't happen with cuvid, but handle it)
            log::warn!("Got software frame from CUVID decoder, expected hardware frame");
            self.convert_sw_frame(frame, pts)
        }
    }

    /// Convert a hardware frame.
    ///
    /// Three paths depending on interop capability:
    ///
    /// 1. **True Zero-Copy** (TrueZeroCopy capability):
    ///    - Get CUDA pointers directly from AVFrame (no av_hwframe_transfer_data!)
    ///    - cuMemcpy2D to shared CUDA-Vulkan memory (GPU-to-GPU, stays on GPU)
    ///    - Return GpuFrame with zero_copy_surface (renderer just binds, no upload)
    ///
    /// 2. **Efficient Staging** (EfficientStaging capability):
    ///    - av_hwframe_transfer_data to CPU (GPU→CPU, unavoidable)
    ///    - Upload to pre-allocated wgpu textures
    ///    - Return GpuFrame with surface reference
    ///
    /// 3. **CPU Fallback** (CpuFallback capability):
    ///    - av_hwframe_transfer_data to CPU
    ///    - Return CpuFrame or GpuFrame with cpu_data
    fn convert_hw_frame(&mut self, frame: &ffmpeg::frame::Video, pts: f64) -> Result<VideoFrame> {
        // Detect format from hardware frame
        let hw_format = Self::detect_hw_frame_format(frame)?;
        let _is_nv12 = hw_format == ffmpeg::format::Pixel::NV12;
        let is_p010 = hw_format == ffmpeg::format::Pixel::P010LE;
        let is_10bit = is_p010;

        // Lazily create pools on first frame (now we know the bit depth)
        // Also reinitialize if dimensions or bit depth changed (new video opened)
        let needs_reinit = if let Some(pool) = &self.zero_copy_pool {
            pool.width != self.info.width || pool.height != self.info.height || pool.is_10bit != is_10bit
        } else if let Some(pool) = &self.surface_pool {
            pool.width != self.info.width || pool.height != self.info.height || pool.is_10bit != is_10bit
        } else {
            !self.pool_initialized
        };

        if needs_reinit {
            if self.pool_initialized {
                // Video dimensions changed, recreate pool
                self.zero_copy_pool = None;
                self.surface_pool = None;
            }
            self.pool_initialized = true;
            self.initialize_pools(is_10bit);
        }

        // Try TRUE ZERO-COPY path first (no av_hwframe_transfer_data!)
        // Set DISABLE_ZERO_COPY=1 to force staging path for debugging
        let force_staging = std::env::var("DISABLE_ZERO_COPY").map(|v| v == "1").unwrap_or(false);
        if !force_staging && self.interop_capability == InteropCapability::TrueZeroCopy {
            if let Some(pool) = &self.zero_copy_pool {
                match self.copy_to_zero_copy_surface(frame, pts, pool, is_10bit) {
                    Ok(video_frame) => return Ok(video_frame),
                    Err(e) => {
                        // Zero-copy failed, fall back to staging
                        static FALLBACK_LOGGED: std::sync::atomic::AtomicBool =
                            std::sync::atomic::AtomicBool::new(false);
                        if !FALLBACK_LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                            log::warn!(
                                "True zero-copy failed ({}), falling back to efficient staging",
                                e
                            );
                        }
                        // Continue to staging path below
                    }
                }
            }
        }

        // Fallback: need to transfer from GPU to CPU
        let mut sw_frame = ffmpeg::frame::Video::empty();
        let ret = unsafe {
            ffi::av_hwframe_transfer_data(sw_frame.as_mut_ptr(), frame.as_ptr(), 0)
        };

        if ret < 0 {
            return Err(anyhow!(
                "Failed to transfer frame from GPU: {}",
                ffmpeg::Error::from(ret)
            ));
        }

        unsafe {
            ffi::av_frame_copy_props(sw_frame.as_mut_ptr(), frame.as_ptr());
        }

        let sw_format = sw_frame.format();

        // Use efficient staging if available
        if let (Some(pool), Some(resources)) = (&self.surface_pool, &self.gpu_resources) {
            let is_nv12 = sw_format == ffmpeg::format::Pixel::NV12;
            let is_p010 = sw_format == ffmpeg::format::Pixel::P010LE;

            if is_nv12 || is_p010 {
                // Log once when staging path is used
                static LOGGED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    let format = if is_p010 { "10-bit" } else { "8-bit" };
                    log::info!("Staging path active: NVDEC → CPU → wgpu ({})", format);
                }
                return self.upload_to_surface_pool(&sw_frame, pts, pool, resources, is_p010);
            }
        }

        // Fallback to CPU staging path
        if sw_format == ffmpeg::format::Pixel::NV12 {
            self.convert_nv12_frame(&sw_frame, pts)
        } else if sw_format == ffmpeg::format::Pixel::YUV420P {
            self.convert_yuv420p_frame(&sw_frame, pts)
        } else {
            // Convert to YUV420P
            self.convert_other_frame(&sw_frame, pts)
        }
    }

    /// Upload NV12/P010 frame directly to a surface from the pool.
    ///
    /// This is the efficient path: we upload to pre-allocated textures
    /// and return a reference to the surface. The renderer just binds
    /// the texture views without any additional upload.
    fn upload_to_surface_pool(
        &self,
        frame: &ffmpeg::frame::Video,
        pts: f64,
        pool: &Arc<HwDecodeSurfacePool>,
        resources: &GpuResources,
        is_10bit: bool,
    ) -> Result<VideoFrame> {
        let width = frame.width();
        let height = frame.height();

        // Acquire a surface from the pool (with timeout to allow shutdown)
        let surface = pool.acquire()
            .ok_or_else(|| anyhow!("Surface pool timeout - shutting down?"))?;

        // Get Y plane data
        let y_stride = frame.stride(0);
        let y_data = frame.data(0);

        // Get UV plane data (interleaved)
        let uv_stride = frame.stride(1);
        let uv_height = height as usize / 2;
        let uv_data = frame.data(1);

        if is_10bit {
            // P010: 10-bit in 16-bit containers (R16Unorm, RG16Unorm)
            Self::upload_plane_16bit_to_texture(
                &resources.queue,
                &surface.y_texture,
                y_data,
                y_stride,
                width,
                height,
            );

            Self::upload_plane_rg16_to_texture(
                &resources.queue,
                &surface.uv_texture,
                uv_data,
                uv_stride,
                width / 2,
                uv_height as u32,
            );
        } else {
            // NV12: 8-bit (R8Unorm, RG8Unorm)
            Self::upload_plane_to_texture(
                &resources.queue,
                &surface.y_texture,
                y_data,
                y_stride,
                width,
                height,
            );

            Self::upload_plane_rg_to_texture(
                &resources.queue,
                &surface.uv_texture,
                uv_data,
                uv_stride,
                width / 2,
                uv_height as u32,
            );
        }

        // Return GpuFrame with surface reference
        Ok(VideoFrame::Gpu(GpuFrame::from_surface(surface, pts)))
    }

    /// Detect the pixel format of a hardware frame without transferring it.
    fn detect_hw_frame_format(frame: &ffmpeg::frame::Video) -> Result<ffmpeg::format::Pixel> {
        unsafe {
            let frame_ptr = frame.as_ptr();
            if (*frame_ptr).hw_frames_ctx.is_null() {
                return Err(anyhow!("Not a hardware frame"));
            }

            // Get the hw_frames_ctx
            let hw_frames_ref = (*frame_ptr).hw_frames_ctx;
            let hw_frames_ctx = (*hw_frames_ref).data as *const ffi::AVHWFramesContext;

            // The sw_format tells us the underlying pixel format
            let sw_format = (*hw_frames_ctx).sw_format;
            Ok(ffmpeg::format::Pixel::from(sw_format))
        }
    }

    /// Initialize pools based on detected format.
    fn initialize_pools(&mut self, is_10bit: bool) {
        // Clone resources to avoid borrow issues
        let resources = match &self.gpu_resources {
            Some(r) => r.clone(),
            None => return,
        };

        match self.interop_capability {
            InteropCapability::TrueZeroCopy => {
                // Get CUDA context from FFmpeg's hardware device context
                let cuda_ctx = self.hw_device_ctx.cuda_context();

                // Try to create true zero-copy pool
                if let Some(pool) = ZeroCopySharedPool::new(
                    &resources.device,
                    &resources.queue,
                    &resources.adapter,
                    self.info.width,
                    self.info.height,
                    16, // Pool size
                    is_10bit,
                    cuda_ctx,
                ) {
                    self.zero_copy_pool = Some(Arc::new(pool));
                    // Also create staging pool as fallback
                    self.create_staging_pool(&resources, is_10bit);
                } else {
                    // Fallback to efficient staging
                    log::warn!("Zero-copy pool creation failed, using staging path");
                    self.interop_capability = InteropCapability::EfficientStaging;
                    self.create_staging_pool(&resources, is_10bit);
                }
            }
            InteropCapability::EfficientStaging => {
                self.create_staging_pool(&resources, is_10bit);
            }
            InteropCapability::CpuFallback => {}
        }
    }

    /// Create the efficient staging pool.
    fn create_staging_pool(&mut self, resources: &GpuResources, is_10bit: bool) {
        let pool = HwDecodeSurfacePool::new_with_format(
            &resources.device,
            &resources.adapter,
            self.info.width,
            self.info.height,
            16, // Pool size
            is_10bit,
        );
        self.surface_pool = Some(Arc::new(pool));
    }

    /// Copy frame directly from NVDEC CUDA memory to zero-copy shared surface,
    /// then copy to display textures.
    ///
    /// This is the TRUE ZERO-COPY path (with display texture copy to fix blinking):
    /// 1. CUDA copy: NVDEC output → shared surface 0 (GPU-to-GPU)
    /// 2. Vulkan copy: shared surface 0 → display texture (GPU-to-GPU)
    /// 3. Renderer binds display texture (always the same texture, no switching)
    ///
    /// The display texture copy fixes the blinking issue caused by wgpu's HAL
    /// texture switching. Total overhead is minimal (both copies are GPU-to-GPU).
    ///
    /// Returns Err if the copy fails (caller should fall back to staging path).
    fn copy_to_zero_copy_surface(
        &self,
        frame: &ffmpeg::frame::Video,
        pts: f64,
        pool: &Arc<ZeroCopySharedPool>,
        is_10bit: bool,
    ) -> Result<VideoFrame> {
        // Get CUDA device pointers directly from AVFrame
        let (src_y_ptr, src_uv_ptr, src_y_pitch, src_uv_pitch) = unsafe {
            let frame_ptr = frame.as_ptr();
            // For CUDA frames, data[0] and data[1] are device pointers
            let y_ptr = (*frame_ptr).data[0] as u64;
            let uv_ptr = (*frame_ptr).data[1] as u64;
            let y_pitch = (*frame_ptr).linesize[0] as usize;
            let uv_pitch = (*frame_ptr).linesize[1] as usize;
            (y_ptr, uv_ptr, y_pitch, uv_pitch)
        };

        // Get the single write surface (always surface 0)
        let surface = pool.get_write_surface();

        // Get contexts for cross-context copy:
        // - dst_context: primary context where external memory was imported
        // - src_context: FFmpeg's context where NVDEC frames live
        let dst_context = pool.cuda_context();
        let src_context = self.hw_device_ctx.cuda_context()
            .unwrap_or(std::ptr::null_mut());

        // Step 1: CUDA copy - NVDEC output → shared surface 0
        let copy_result = unsafe {
            copy_frame_to_shared_surface(
                surface,
                src_y_ptr,
                src_uv_ptr,
                src_y_pitch,
                src_uv_pitch,
                dst_context,
                src_context,
            )
        };

        if let Err(cuda_err) = copy_result {
            return Err(anyhow!("CUDA copy failed: error {}", cuda_err));
        }

        // Step 2: Vulkan copy - shared surface 0 → display texture
        // We need the wgpu device for this. Get it from gpu_resources.
        if let Some(resources) = &self.gpu_resources {
            pool.copy_to_display(&resources.device, &resources.queue)?;
        } else {
            return Err(anyhow!("No GPU resources for display texture copy"));
        }

        // Log first successful zero-copy frame
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
            let format = if is_10bit { "10-bit" } else { "8-bit" };
            log::info!("Zero-copy active: NVDEC → CUDA → Vulkan ({})", format);
        }

        // Return GpuFrame with pool reference - renderer will use pool.display_y_view/display_uv_view
        Ok(VideoFrame::Gpu(GpuFrame::from_zero_copy_pool(pool.clone(), pts, is_10bit)))
    }

    /// Upload a single R8 plane to a texture, handling stride.
    fn upload_plane_to_texture(
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        data: &[u8],
        stride: usize,
        width: u32,
        height: u32,
    ) {
        if stride == width as usize {
            // Direct upload when stride matches
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data[..stride * height as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            // Pack data when stride doesn't match
            let mut packed_data = Vec::with_capacity((width * height) as usize);
            for row in 0..height as usize {
                let row_start = row * stride;
                let row_end = row_start + width as usize;
                if row_end <= data.len() {
                    packed_data.extend_from_slice(&data[row_start..row_end]);
                }
            }

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &packed_data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(width),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Upload an RG8 plane (interleaved UV) to a texture, handling stride.
    fn upload_plane_rg_to_texture(
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        data: &[u8],
        stride: usize,
        width: u32,
        height: u32,
    ) {
        let bytes_per_row = width * 2; // RG8 = 2 bytes per pixel

        if stride == bytes_per_row as usize {
            // Direct upload when stride matches
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data[..stride * height as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            // Pack data when stride doesn't match
            let mut packed_data = Vec::with_capacity((bytes_per_row * height) as usize);
            for row in 0..height as usize {
                let row_start = row * stride;
                let row_end = row_start + bytes_per_row as usize;
                if row_end <= data.len() {
                    packed_data.extend_from_slice(&data[row_start..row_end]);
                }
            }

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &packed_data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Upload a 16-bit R16 plane (P010 Y) to a texture, handling stride.
    fn upload_plane_16bit_to_texture(
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        data: &[u8],
        stride: usize,
        width: u32,
        height: u32,
    ) {
        let bytes_per_row = width * 2; // R16 = 2 bytes per pixel

        if stride == bytes_per_row as usize {
            // Direct upload when stride matches
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data[..stride * height as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            // Pack data when stride doesn't match
            let mut packed_data = Vec::with_capacity((bytes_per_row * height) as usize);
            for row in 0..height as usize {
                let row_start = row * stride;
                let row_end = row_start + bytes_per_row as usize;
                if row_end <= data.len() {
                    packed_data.extend_from_slice(&data[row_start..row_end]);
                }
            }

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &packed_data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Upload a 16-bit RG16 plane (P010 UV interleaved) to a texture, handling stride.
    fn upload_plane_rg16_to_texture(
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        data: &[u8],
        stride: usize,
        width: u32,
        height: u32,
    ) {
        let bytes_per_row = width * 4; // RG16 = 4 bytes per pixel (2 bytes per component)

        if stride == bytes_per_row as usize {
            // Direct upload when stride matches
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data[..stride * height as usize],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            // Pack data when stride doesn't match
            let mut packed_data = Vec::with_capacity((bytes_per_row * height) as usize);
            for row in 0..height as usize {
                let row_start = row * stride;
                let row_end = row_start + bytes_per_row as usize;
                if row_end <= data.len() {
                    packed_data.extend_from_slice(&data[row_start..row_end]);
                }
            }

            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &packed_data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(height),
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
    }

    /// Convert a software frame (fallback path).
    fn convert_sw_frame(&self, frame: &ffmpeg::frame::Video, pts: f64) -> Result<VideoFrame> {
        let format = frame.format();

        if format == ffmpeg::format::Pixel::NV12 {
            self.convert_nv12_frame(frame, pts)
        } else if format == ffmpeg::format::Pixel::YUV420P {
            self.convert_yuv420p_frame(frame, pts)
        } else {
            self.convert_other_frame(frame, pts)
        }
    }

    /// Convert NV12 frame to GpuFrame.
    fn convert_nv12_frame(&self, frame: &ffmpeg::frame::Video, pts: f64) -> Result<VideoFrame> {
        let width = frame.width();
        let height = frame.height();

        // Copy Y plane
        let y_stride = frame.stride(0);
        let y_data: Vec<u8> = frame.data(0)[..y_stride * height as usize].to_vec();

        // Copy UV plane (interleaved)
        let uv_stride = frame.stride(1);
        let uv_height = height as usize / 2;
        let uv_data: Vec<u8> = frame.data(1)[..uv_stride * uv_height].to_vec();

        // Create GpuFrame with CPU staging data
        // TODO: When zero-copy is available, use HwDecodeSurface instead
        let gpu_frame = GpuFrame::from_data(
            y_data,
            uv_data,
            y_stride,
            uv_stride,
            width,
            height,
            pts,
        );

        Ok(VideoFrame::Gpu(gpu_frame))
    }

    /// Convert YUV420P frame to CpuFrame.
    fn convert_yuv420p_frame(&self, frame: &ffmpeg::frame::Video, pts: f64) -> Result<VideoFrame> {
        let width = frame.width();
        let height = frame.height();

        let y_stride = frame.stride(0);
        let u_stride = frame.stride(1);
        let v_stride = frame.stride(2);

        let y_data: Vec<u8> = frame.data(0)[..y_stride * height as usize].to_vec();
        let uv_height = height as usize / 2;
        let u_data: Vec<u8> = frame.data(1)[..u_stride * uv_height].to_vec();
        let v_data: Vec<u8> = frame.data(2)[..v_stride * uv_height].to_vec();

        Ok(VideoFrame::Cpu(CpuFrame {
            y_data,
            u_data,
            v_data,
            y_stride,
            u_stride,
            v_stride,
            width,
            height,
            pts,
            format: PixelFormat::Yuv420p,
        }))
    }

    /// Convert other format frame through scaler.
    fn convert_other_frame(&self, frame: &ffmpeg::frame::Video, pts: f64) -> Result<VideoFrame> {
        let mut scaler = ffmpeg::software::scaling::Context::get(
            frame.format(),
            frame.width(),
            frame.height(),
            ffmpeg::format::Pixel::YUV420P,
            frame.width(),
            frame.height(),
            ffmpeg::software::scaling::Flags::BILINEAR,
        )?;

        let mut output = ffmpeg::frame::Video::empty();
        scaler.run(frame, &mut output)?;

        self.convert_yuv420p_frame(&output, pts)
    }

    /// Check if NVDEC is available for a given codec.
    pub fn is_available(codec_id: ffmpeg::codec::Id) -> bool {
        // Check if we have a cuvid decoder for this codec
        if let Some(cuvid_name) = Self::get_cuvid_decoder_name(codec_id) {
            // Check if the decoder exists
            if ffmpeg::decoder::find_by_name(cuvid_name).is_some() {
                // Check if CUDA is available
                return crate::cuda::context::is_cuda_available();
            }
        }
        false
    }
}

impl VideoDecoder for NvdecDecoder {
    fn decode(&mut self, packet: &ffmpeg::Packet) -> Result<Option<VideoFrame>> {
        self.decoder.send_packet(packet)?;

        let mut frame = ffmpeg::frame::Video::empty();
        match self.decoder.receive_frame(&mut frame) {
            Ok(()) => {
                let video_frame = self.convert_frame(&frame)?;

                Ok(Some(video_frame))
            }
            Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    fn flush(&mut self) -> Result<Vec<VideoFrame>> {
        self.decoder.send_eof()?;

        let mut frames = Vec::new();
        let mut frame = ffmpeg::frame::Video::empty();

        loop {
            match self.decoder.receive_frame(&mut frame) {
                Ok(()) => {
                    frames.push(self.convert_frame(&frame)?);
                }
                Err(ffmpeg::Error::Eof) => break,
                Err(ffmpeg::Error::Other { errno }) if errno == ffmpeg::error::EAGAIN => break,
                Err(e) => return Err(e.into()),
            }
        }

        Ok(frames)
    }

    fn reset(&mut self) {
        self.decoder.flush();
    }

    fn info(&self) -> &VideoInfo {
        &self.info
    }
}

/// Try to create an NVDEC decoder, returning None if unavailable.
pub fn try_create_nvdec_decoder(
    stream: &ffmpeg::Stream,
    gpu_resources: Option<GpuResources>,
) -> Option<Box<dyn VideoDecoder>> {
    let codec_id = stream.parameters().id();

    if !NvdecDecoder::is_available(codec_id) {
        log::debug!("NVDEC not available for codec {:?}", codec_id);
        return None;
    }

    match NvdecDecoder::new(stream, gpu_resources) {
        Ok(decoder) => Some(Box::new(decoder)),
        Err(e) => {
            log::warn!("NVDEC initialization failed: {}", e);
            None
        }
    }
}
