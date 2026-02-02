//! CUDA-wgpu interop for zero-copy frame sharing.
//!
//! This module provides two paths for hardware-decoded frames:
//!
//! 1. **True Zero-copy path** (native Linux/Windows with real Vulkan + NVIDIA):
//!    - Uses wgpu's internal Vulkan device via HAL API
//!    - Creates VkImages with external memory using wgpu's device
//!    - Exports handles and imports to CUDA
//!    - Wraps VkImages as wgpu textures via `texture_from_raw` + `create_texture_from_hal`
//!    - NVDEC → cuMemcpy3DPeerAsync → Shared memory → wgpu samples directly
//!    - No CPU copy, no PCIe roundtrip for frame data
//!
//! 2. **Efficient staging path** (WSL2, fallback):
//!    - NVDEC decodes to CUDA memory
//!    - av_hwframe_transfer_data to CPU (GPU→CPU, unavoidable)
//!    - queue.write_texture to wgpu (CPU→GPU)
//!
//! # WSL2 Limitation
//!
//! On WSL2, wgpu uses Mesa's Dozen layer (Vulkan-on-D3D12). This means:
//! - The "Vulkan" device is actually D3D12 underneath
//! - VK_KHR_external_memory_fd won't work for CUDA interop
//! - Need CUDA-D3D12 interop instead (not yet implemented)
//!
//! For now, WSL2 uses the efficient staging path which still keeps
//! the heavy decode work on NVDEC while using fast pinned memory copies.

use std::sync::Arc;

use ash::vk;

use super::interop::cuda_ffi;

#[cfg(unix)]
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};

#[cfg(windows)]
use std::os::windows::io::{FromRawHandle, IntoRawHandle, OwnedHandle};

/// A frame surface for hardware-decoded video.
///
/// Can be backed by either:
/// - Zero-copy CUDA-Vulkan shared memory (native Linux)
/// - Efficient staging buffers (WSL2, fallback)
#[allow(dead_code)]
#[derive(Debug)]
pub struct HwDecodeSurface {
    /// Surface ID
    pub id: u32,
    /// Width in pixels
    pub width: u32,
    /// Height in pixels
    pub height: u32,
    /// Y plane texture
    pub y_texture: wgpu::Texture,
    /// UV plane texture (NV12 interleaved)
    pub uv_texture: wgpu::Texture,
    /// Y texture view
    pub y_view: wgpu::TextureView,
    /// UV texture view
    pub uv_view: wgpu::TextureView,
    /// Whether this is true zero-copy (vs staging)
    pub is_zero_copy: bool,
}

/// Pool of surfaces for hardware-decoded frames.
///
/// Uses Arc reference counting to track surface usage:
/// - Pool keeps Arc<HwDecodeSurface> for each surface
/// - acquire() clones the Arc and returns it
/// - When strong_count == 1, only pool has it, so it's free
#[allow(dead_code)]
pub struct HwDecodeSurfacePool {
    /// Pre-allocated surfaces (pool always holds a reference)
    surfaces: Vec<Arc<HwDecodeSurface>>,
    /// Pool dimensions
    pub width: u32,
    pub height: u32,
    /// Whether zero-copy is enabled
    pub is_zero_copy: bool,
    /// Whether pool uses 10-bit format (P010) vs 8-bit (NV12)
    pub is_10bit: bool,
}

#[allow(dead_code)]
impl HwDecodeSurfacePool {
    /// Create a new pool of hardware decode surfaces.
    ///
    /// Attempts zero-copy if available, falls back to staging.
    /// Set `is_10bit` to true for HDR10/P010 content (uses R16/RG16 textures).
    pub fn new(
        device: &wgpu::Device,
        adapter: &wgpu::Adapter,
        width: u32,
        height: u32,
        count: usize,
    ) -> Self {
        // Default to 8-bit (NV12)
        Self::new_with_format(device, adapter, width, height, count, false)
    }

    /// Create a new pool with explicit bit depth.
    pub fn new_with_format(
        device: &wgpu::Device,
        adapter: &wgpu::Adapter,
        width: u32,
        height: u32,
        count: usize,
        is_10bit: bool,
    ) -> Self {
        let is_zero_copy = is_zero_copy_available(adapter);

        let mut surfaces = Vec::with_capacity(count);

        // Choose texture formats based on bit depth
        let (y_format, uv_format) = if is_10bit {
            // P010: 10-bit packed in 16-bit
            (wgpu::TextureFormat::R16Unorm, wgpu::TextureFormat::Rg16Unorm)
        } else {
            // NV12: 8-bit
            (wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm)
        };

        for i in 0..count {
            let id = i as u32;

            // Create Y texture (full resolution)
            let y_texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("HwDecode Y Texture {}", id)),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: y_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });

            // Create UV texture (half resolution)
            let uv_texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("HwDecode UV Texture {}", id)),
                size: wgpu::Extent3d {
                    width: width / 2,
                    height: height / 2,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: uv_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });

            let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let uv_view = uv_texture.create_view(&wgpu::TextureViewDescriptor::default());

            let surface = Arc::new(HwDecodeSurface {
                id,
                width,
                height,
                y_texture,
                uv_texture,
                y_view,
                uv_view,
                is_zero_copy,
            });

            surfaces.push(surface);
        }

        Self {
            surfaces,
            width,
            height,
            is_zero_copy,
            is_10bit,
        }
    }

    /// Acquire a surface with timeout. Returns None if timeout expires.
    ///
    /// Uses Arc::strong_count to determine availability:
    /// - strong_count == 1 means only pool has it, so it's free
    /// - strong_count > 1 means someone else is using it
    pub fn acquire_timeout(&self, timeout_ms: u32) -> Option<Arc<HwDecodeSurface>> {
        let mut wait_count = 0u32;
        loop {
            // Find a surface with strong_count == 1 (only pool has reference)
            for surface in &self.surfaces {
                if Arc::strong_count(surface) == 1 {
                    return Some(surface.clone());
                }
            }

            // No surface available - wait a bit and try again
            wait_count += 1;
            if wait_count >= timeout_ms {
                log::warn!("Surface pool: timeout after {}ms (all {} in use)", timeout_ms, self.surfaces.len());
                return None;
            }
            if wait_count == 100 {
                log::debug!("Surface pool: waiting for surface (all {} in use)", self.surfaces.len());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Acquire a surface. Blocks if none available (with 500ms timeout to prevent hangs).
    pub fn acquire(&self) -> Option<Arc<HwDecodeSurface>> {
        self.acquire_timeout(500)
    }

    /// Try to acquire without blocking.
    pub fn try_acquire(&self) -> Option<Arc<HwDecodeSurface>> {
        for surface in &self.surfaces {
            if Arc::strong_count(surface) == 1 {
                return Some(surface.clone());
            }
        }
        None
    }

    /// Get available count.
    pub fn available_count(&self) -> usize {
        self.surfaces.iter().filter(|s| Arc::strong_count(s) == 1).count()
    }

    /// Get total count.
    pub fn total_count(&self) -> usize {
        self.surfaces.len()
    }
}

/// Check if zero-copy CUDA-wgpu interop is available.
///
/// Returns true only when:
/// 1. Running on native Windows/Linux (not WSL2)
/// 2. Using real NVIDIA Vulkan (not Vulkan-on-D3D12)
/// 3. VK_KHR_external_memory_fd (Linux) or VK_KHR_external_memory_win32 (Windows) is available
/// 4. CUDA can import external memory
pub fn is_zero_copy_available(adapter: &wgpu::Adapter) -> bool {
    let info = adapter.get_info();

    // Check if CUDA is available first
    if !super::context::is_cuda_available() {
        log::debug!("Zero-copy requires CUDA");
        return false;
    }

    // Must be Vulkan backend
    if info.backend != wgpu::Backend::Vulkan {
        log::debug!("Zero-copy requires Vulkan backend, got {:?}", info.backend);
        return false;
    }

    // Check for WSL2's Dozen layer (Vulkan-on-D3D12)
    if info.name.contains("Direct3D12") || info.driver.contains("Dozen") || info.driver.contains("dzn") {
        log::debug!("WSL2 Vulkan-on-D3D12 detected, zero-copy not available");
        return false;
    }

    // Check for NVIDIA vendor (0x10de)
    if info.vendor == 0x10de {
        return true;
    }

    // Other vendors (AMD, Intel) - no CUDA support
    log::debug!("Non-NVIDIA GPU, CUDA interop not applicable");
    false
}

// Legacy type aliases for compatibility
#[allow(dead_code)]
pub type ZeroCopySurface = HwDecodeSurface;
#[allow(dead_code)]
pub type ZeroCopySurfacePool = HwDecodeSurfacePool;

/// True zero-copy shared surface for CUDA-Vulkan interop.
///
/// This surface contains:
/// - VkImages with external memory (wrapped as wgpu textures via HAL)
/// - CUDA device pointers for the same memory (for cuMemcpy3DPeerAsync destination)
/// - wgpu texture views for shader sampling
///
/// Data flow: NVDEC → cuMemcpy3DPeerAsync → Shared memory → wgpu samples directly
#[allow(dead_code)]
pub struct ZeroCopySharedSurface {
    /// Surface ID for pool management
    pub id: u32,
    /// Width in pixels
    pub width: u32,
    /// Height in pixels
    pub height: u32,

    /// Raw Vulkan image handles
    pub vk_y_image: vk::Image,
    pub vk_uv_image: vk::Image,

    /// wgpu textures (VkImages wrapped via HAL API)
    pub y_texture: wgpu::Texture,
    pub uv_texture: wgpu::Texture,

    /// Texture views for shader sampling
    pub y_view: wgpu::TextureView,
    pub uv_view: wgpu::TextureView,

    /// CUDA arrays for cuMemcpy2D destination (mapped from external memory)
    pub cuda_y_array: cuda_ffi::CUarray,
    pub cuda_uv_array: cuda_ffi::CUarray,
    /// CUDA mipmapped arrays (need to keep alive for cleanup)
    cuda_y_mipmap: cuda_ffi::CUmipmappedArray,
    cuda_uv_mipmap: cuda_ffi::CUmipmappedArray,
    /// Y plane pitch (bytes per row, for reference)
    pub y_pitch: usize,
    /// UV plane pitch (bytes per row, for reference)
    pub uv_pitch: usize,

    /// Whether this is 10-bit (P010) or 8-bit (NV12)
    pub is_10bit: bool,
}

impl std::fmt::Debug for ZeroCopySharedSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroCopySharedSurface")
            .field("id", &self.id)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

unsafe impl Send for ZeroCopySharedSurface {}
unsafe impl Sync for ZeroCopySharedSurface {}

/// Vulkan resources for a shared surface (used for cleanup).
/// The VkImage and VkDeviceMemory are owned by wgpu's internal Vulkan device.
/// We store handles here so we can destroy them on pool drop.
#[allow(dead_code)]
struct VulkanSurfaceResources {
    /// Y plane VkImage
    y_image: vk::Image,
    /// UV plane VkImage
    uv_image: vk::Image,
    /// Y plane memory
    y_memory: vk::DeviceMemory,
    /// UV plane memory
    uv_memory: vk::DeviceMemory,
    /// CUDA external memory for Y
    cuda_y_ext_mem: cuda_ffi::CUexternalMemory,
    /// CUDA external memory for UV
    cuda_uv_ext_mem: cuda_ffi::CUexternalMemory,
    /// CUDA mipmapped array for Y (needs cleanup)
    cuda_y_mipmap: cuda_ffi::CUmipmappedArray,
    /// CUDA mipmapped array for UV (needs cleanup)
    cuda_uv_mipmap: cuda_ffi::CUmipmappedArray,
}

/// Vulkan resources for the display texture copy operation.
#[allow(dead_code)]
struct VulkanCopyResources {
    /// Command pool for copy commands
    command_pool: vk::CommandPool,
    /// Pre-allocated command buffer
    command_buffer: vk::CommandBuffer,
    /// Fence for synchronization
    fence: vk::Fence,
}

/// Pool of true zero-copy shared surfaces.
///
/// Uses a single shared surface for CUDA writes, then copies to wgpu-managed
/// display textures. This avoids the blinking issue caused by wgpu's HAL
/// texture switching.
///
/// Architecture:
/// 1. ONE shared surface (VkImage + CUDA memory) for CUDA writes
/// 2. ONE pair of display textures (wgpu-managed) for rendering
/// 3. vkCmdCopyImage to copy from shared surface to display texture
///
/// This ensures wgpu only ever sees one set of textures (display textures),
/// avoiding the HAL texture switching issue.
#[allow(dead_code)]
pub struct ZeroCopySharedPool {
    /// Single shared surface for CUDA writes (only surface 0 is used)
    surfaces: Vec<Arc<ZeroCopySharedSurface>>,
    /// Vulkan resources (for cleanup) - indexed by surface ID
    vk_resources: Vec<VulkanSurfaceResources>,
    /// Pool dimensions
    pub width: u32,
    pub height: u32,
    /// Whether pool uses 10-bit format
    pub is_10bit: bool,
    /// CUDA context used for external memory import (must use same context for copies)
    cuda_context: cuda_ffi::CUcontext,

    // === Display textures (wgpu-managed, for rendering) ===
    /// Y plane display texture
    pub display_y_texture: wgpu::Texture,
    /// UV plane display texture
    pub display_uv_texture: wgpu::Texture,
    /// Y plane display texture view
    pub display_y_view: wgpu::TextureView,
    /// UV plane display texture view
    pub display_uv_view: wgpu::TextureView,

    // === Vulkan copy resources ===
    /// Resources for vkCmdCopyImage
    copy_resources: VulkanCopyResources,
    /// Mutex for synchronizing CUDA writes and Vulkan copies
    copy_mutex: std::sync::Mutex<()>,
}

// SAFETY: The pool contains CUDA and Vulkan handles which are safe to send across threads.
// All operations on the pool are properly synchronized:
// - CUDA operations use cuCtxSynchronize
// - Vulkan operations use queue_wait_idle
// - wgpu textures are Send+Sync
unsafe impl Send for ZeroCopySharedPool {}
unsafe impl Sync for ZeroCopySharedPool {}

#[allow(dead_code)]
impl ZeroCopySharedPool {
    /// Create a new pool of true zero-copy shared surfaces.
    ///
    /// Uses wgpu's HAL API to:
    /// 1. Access wgpu's internal Vulkan device
    /// 2. Create VkImages with external memory
    /// 3. Export handles and import to CUDA
    /// 4. Wrap VkImages as wgpu textures
    ///
    /// # Arguments
    /// * `cuda_context` - Optional CUDA context from FFmpeg/NVDEC. If provided, external memory
    ///   will be imported into this context. If None, a primary context will be created.
    ///   **Important:** For cuMemcpy3DPeerAsync to work, source (NVDEC) and destination (shared memory)
    ///   must use contexts from the same device.
    ///
    /// Returns None if interop is not available (WSL2, non-NVIDIA, etc.)
    pub fn new(
        wgpu_device: &wgpu::Device,
        wgpu_queue: &wgpu::Queue,
        wgpu_adapter: &wgpu::Adapter,
        width: u32,
        height: u32,
        _count: usize,  // Not used - we always create 1 surface to avoid HAL texture switching
        is_10bit: bool,
        _cuda_context: Option<cuda_ffi::CUcontext>,  // Not used - we always use primary context
    ) -> Option<Self> {
        // Check if zero-copy is available
        if !is_zero_copy_available(wgpu_adapter) {
            log::info!("Zero-copy not available, falling back to staging path");
            return None;
        }

        let bit_depth = if is_10bit { "10-bit" } else { "8-bit" };

        // Use the PRIMARY context for external memory import.
        // FFmpeg's context doesn't work reliably for Driver API operations.
        unsafe {
            let result = cuda_ffi::cuInit(0);
            if result != 0 && result != 100 {
                log::error!("cuInit failed: {}", result);
                return None;
            }

            let mut primary_ctx: cuda_ffi::CUcontext = std::ptr::null_mut();
            let result = cuda_ffi::cuDevicePrimaryCtxRetain(&mut primary_ctx, 0);
            if result != 0 {
                log::error!("cuDevicePrimaryCtxRetain failed: {}", result);
                return None;
            }

            // Use cuCtxSetCurrent (not Push) - Push fails after pool is dropped
            let result = cuda_ffi::cuCtxSetCurrent(primary_ctx);
            if result != 0 {
                log::error!("cuCtxSetCurrent failed: {}", result);
                return None;
            }

            // Only create ONE shared surface for CUDA writes (surface 0)
            // This avoids the blinking issue caused by switching between HAL textures
            let mut surfaces = Vec::with_capacity(1);
            let mut vk_resources = Vec::with_capacity(1);

            match Self::create_shared_surface_via_hal(wgpu_device, 0, width, height, is_10bit) {
                Ok((surface, resources)) => {
                    surfaces.push(Arc::new(surface));
                    vk_resources.push(resources);
                }
                Err(e) => {
                    log::warn!("Zero-copy surface creation failed: {}", e);
                    return None;
                }
            }
            // Note: We don't pop context since we used cuCtxSetCurrent, not cuCtxPushCurrent

            // Create wgpu-managed display textures (these are what the renderer will bind)
            let (y_format, uv_format) = if is_10bit {
                (wgpu::TextureFormat::R16Unorm, wgpu::TextureFormat::Rg16Unorm)
            } else {
                (wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm)
            };

            let display_y_texture = wgpu_device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ZeroCopy Display Y Texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: y_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });

            let display_uv_texture = wgpu_device.create_texture(&wgpu::TextureDescriptor {
                label: Some("ZeroCopy Display UV Texture"),
                size: wgpu::Extent3d {
                    width: width / 2,
                    height: height / 2,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: uv_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });

            let display_y_view = display_y_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let display_uv_view = display_uv_texture.create_view(&wgpu::TextureViewDescriptor::default());

            // Initialize display textures to black to avoid green flash on startup.
            // In YUV: Y=0 (black luminance), UV=128 (neutral chroma, not 0 which is green!)
            // For 10-bit (P010): values are in 16-bit containers, so Y=0, UV=32768 (0x8000)
            if is_10bit {
                // P010: R16Unorm for Y, RG16Unorm for UV
                let y_bytes_per_row = width * 2; // R16 = 2 bytes per pixel
                let uv_bytes_per_row = (width / 2) * 4; // RG16 = 4 bytes per pixel
                let y_black: Vec<u8> = vec![0u8; (width * height * 2) as usize];
                // UV neutral for 10-bit: 0x8000 in little-endian = [0x00, 0x80] per channel
                let uv_neutral: Vec<u8> = (0..((width / 2) * (height / 2)) as usize)
                    .flat_map(|_| [0x00u8, 0x80, 0x00, 0x80]) // U=0x8000, V=0x8000 in LE
                    .collect();

                wgpu_queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &display_y_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &y_black,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(y_bytes_per_row),
                        rows_per_image: Some(height),
                    },
                    wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                );

                wgpu_queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &display_uv_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &uv_neutral,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(uv_bytes_per_row),
                        rows_per_image: Some(height / 2),
                    },
                    wgpu::Extent3d { width: width / 2, height: height / 2, depth_or_array_layers: 1 },
                );
            } else {
                // NV12: R8Unorm for Y, RG8Unorm for UV
                let y_black: Vec<u8> = vec![0u8; (width * height) as usize];
                let uv_neutral: Vec<u8> = vec![128u8; ((width / 2) * (height / 2) * 2) as usize]; // RG8, so 2 bytes per pixel

                wgpu_queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &display_y_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &y_black,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width),
                        rows_per_image: Some(height),
                    },
                    wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                );

                wgpu_queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &display_uv_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &uv_neutral,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width), // width/2 pixels * 2 bytes = width
                        rows_per_image: Some(height / 2),
                    },
                    wgpu::Extent3d { width: width / 2, height: height / 2, depth_or_array_layers: 1 },
                );
            }

            // CRITICAL: Submit the queue to ensure write_texture completes before any raw Vulkan operations.
            // Without this, wgpu batches the writes and they might execute AFTER our vkCmdCopyImage,
            // overwriting video frames with black!
            wgpu_queue.submit([]);

            // Create Vulkan copy resources using HAL
            let copy_resources = match Self::create_copy_resources(wgpu_device) {
                Ok(res) => res,
                Err(e) => {
                    log::error!("Failed to create Vulkan copy resources: {}", e);
                    // Clean up CUDA resources
                    for res in &vk_resources {
                        if !res.cuda_y_ext_mem.is_null() {
                            cuda_ffi::cuDestroyExternalMemory(res.cuda_y_ext_mem);
                        }
                        if !res.cuda_uv_ext_mem.is_null() {
                            cuda_ffi::cuDestroyExternalMemory(res.cuda_uv_ext_mem);
                        }
                    }
                    return None;
                }
            };

            log::info!("Zero-copy pool created: {}x{} {}", width, height, bit_depth);

            Some(Self {
                surfaces,
                vk_resources,
                width,
                height,
                is_10bit,
                cuda_context: primary_ctx,
                display_y_texture,
                display_uv_texture,
                display_y_view,
                display_uv_view,
                copy_resources,
                copy_mutex: std::sync::Mutex::new(()),
            })
        }
    }

    /// Get the CUDA context used for this pool.
    ///
    /// This MUST be passed to `copy_frame_to_shared_surface` for cuMemcpy3DPeerAsync to work.
    pub fn cuda_context(&self) -> cuda_ffi::CUcontext {
        self.cuda_context
    }

    /// Get the single shared surface for CUDA writes.
    ///
    /// Always returns surface 0. This surface should be written to via CUDA,
    /// then `copy_to_display()` should be called to copy to the display textures.
    pub fn get_write_surface(&self) -> &ZeroCopySharedSurface {
        // Surface 0 is always available for writing
        &self.surfaces[0]
    }

    /// Create Vulkan command pool, command buffer, and fence for copy operations.
    fn create_copy_resources(wgpu_device: &wgpu::Device) -> anyhow::Result<VulkanCopyResources> {
        use anyhow::anyhow;
        use std::ops::Deref;

        unsafe {
            let hal_device_guard = wgpu_device.as_hal::<wgpu::hal::vulkan::Api>()
                .ok_or_else(|| anyhow!("Not a Vulkan device"))?;
            let hal_device = hal_device_guard.deref();

            let ash_device = hal_device.raw_device();
            let queue_family_index = hal_device.queue_family_index();

            // Create command pool
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

            let command_pool = ash_device.create_command_pool(&pool_info, None)
                .map_err(|e| anyhow!("Failed to create command pool: {:?}", e))?;

            // Allocate command buffer
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);

            let command_buffers = ash_device.allocate_command_buffers(&alloc_info)
                .map_err(|e| anyhow!("Failed to allocate command buffer: {:?}", e))?;

            // Create fence
            let fence_info = vk::FenceCreateInfo::default();
            let fence = ash_device.create_fence(&fence_info, None)
                .map_err(|e| anyhow!("Failed to create fence: {:?}", e))?;

            log::debug!("Created Vulkan copy resources: pool={:?}, cmd={:?}, fence={:?}",
                command_pool, command_buffers[0], fence);

            Ok(VulkanCopyResources {
                command_pool,
                command_buffer: command_buffers[0],
                fence,
            })
        }
    }

    /// Copy from the shared surface to the display textures.
    ///
    /// This uses vkCmdCopyImage to copy from the CUDA-written VkImage (surface 0)
    /// to the wgpu-managed display textures. This is a GPU-to-GPU copy.
    ///
    /// Call this after CUDA has finished writing to the shared surface.
    pub fn copy_to_display(&self, wgpu_device: &wgpu::Device, _wgpu_queue: &wgpu::Queue) -> anyhow::Result<()> {
        use anyhow::anyhow;
        use std::ops::Deref;

        // Lock mutex to prevent concurrent copies
        let _lock = self.copy_mutex.lock().unwrap();

        // CRITICAL: Ensure wgpu has finished all pending work before we do raw Vulkan operations.
        // Without this, we might access resources that wgpu is still using, causing device lost.
        let _ = wgpu_device.poll(wgpu::PollType::wait_indefinitely());

        let surface = &self.surfaces[0];

        // Track copy count - reset on pool change
        static LAST_POOL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static VK_COPY_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

        let pool_addr = self as *const _ as usize;
        let last_pool = LAST_POOL.load(std::sync::atomic::Ordering::Relaxed);
        if pool_addr != last_pool {
            LAST_POOL.store(pool_addr, std::sync::atomic::Ordering::Relaxed);
            VK_COPY_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
            log::debug!("vkCmdCopyImage: new pool detected, resetting counter");
        }
        let vk_copy_num = VK_COPY_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        unsafe {
            let hal_device_guard = wgpu_device.as_hal::<wgpu::hal::vulkan::Api>()
                .ok_or_else(|| anyhow!("Not a Vulkan device"))?;
            let hal_device = hal_device_guard.deref();

            let ash_device = hal_device.raw_device();
            let vk_queue = hal_device.raw_queue();

            let cmd = self.copy_resources.command_buffer;
            let fence = self.copy_resources.fence;

            // Reset command buffer
            ash_device.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| anyhow!("Failed to reset command buffer: {:?}", e))?;

            // Begin command buffer
            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            ash_device.begin_command_buffer(cmd, &begin_info)
                .map_err(|e| anyhow!("Failed to begin command buffer: {:?}", e))?;

            // Get raw VkImage handles from wgpu display textures
            let display_y_hal_guard = self.display_y_texture.as_hal::<wgpu::hal::vulkan::Api>()
                .ok_or_else(|| anyhow!("Display Y texture not Vulkan"))?;
            let display_y_image = display_y_hal_guard.deref().raw_handle();

            let display_uv_hal_guard = self.display_uv_texture.as_hal::<wgpu::hal::vulkan::Api>()
                .ok_or_else(|| anyhow!("Display UV texture not Vulkan"))?;
            let display_uv_image = display_uv_hal_guard.deref().raw_handle();

            // CRITICAL: Memory barrier for SOURCE images (shared surface)
            // This ensures Vulkan sees the data that CUDA wrote to external memory.
            // Without this barrier, the GPU cache might not be flushed and we'd read stale data.
            let source_barriers = [
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE) // External write from CUDA
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL) // Keep in GENERAL
                    .image(surface.vk_y_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE) // External write from CUDA
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL) // Keep in GENERAL
                    .image(surface.vk_uv_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
            ];

            ash_device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS, // Wait for external writes
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &source_barriers,
            );

            // Transition display textures from UNDEFINED to TRANSFER_DST_OPTIMAL
            let barriers_to_dst = [
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(display_y_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .image(display_uv_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
            ];

            ash_device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers_to_dst,
            );

            // Log first few copies for debugging
            if vk_copy_num < 2 {
                log::debug!(
                    "vkCmdCopyImage #{}: Y {:?}→{:?}, UV {:?}→{:?}",
                    vk_copy_num,
                    surface.vk_y_image, display_y_image,
                    surface.vk_uv_image, display_uv_image
                );
            }

            // Copy Y plane
            let y_copy_region = vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .extent(vk::Extent3D {
                    width: self.width,
                    height: self.height,
                    depth: 1,
                });

            ash_device.cmd_copy_image(
                cmd,
                surface.vk_y_image,
                vk::ImageLayout::GENERAL, // Source is in GENERAL (set at creation)
                display_y_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[y_copy_region],
            );

            // Copy UV plane
            let uv_copy_region = vk::ImageCopy::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .extent(vk::Extent3D {
                    width: self.width / 2,
                    height: self.height / 2,
                    depth: 1,
                });

            ash_device.cmd_copy_image(
                cmd,
                surface.vk_uv_image,
                vk::ImageLayout::GENERAL, // Source is in GENERAL (set at creation)
                display_uv_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[uv_copy_region],
            );

            // Transition display textures to SHADER_READ_ONLY_OPTIMAL
            let barriers_to_shader = [
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(display_y_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(display_uv_image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
            ];

            ash_device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers_to_shader,
            );

            // End and submit
            ash_device.end_command_buffer(cmd)
                .map_err(|e| anyhow!("Failed to end command buffer: {:?}", e))?;

            // Reset fence before submit
            ash_device.reset_fences(&[fence])
                .map_err(|e| anyhow!("Failed to reset fence: {:?}", e))?;

            let cmd_buffers = [cmd];
            let submit_info = vk::SubmitInfo::default()
                .command_buffers(&cmd_buffers);

            ash_device.queue_submit(vk_queue, &[submit_info], fence)
                .map_err(|e| anyhow!("Failed to submit: {:?}", e))?;

            // Wait for completion
            ash_device.wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| anyhow!("Failed to wait for fence: {:?}", e))?;
        }

        Ok(())
    }

    /// Create a shared surface using wgpu's HAL API.
    ///
    /// This is the key function for true zero-copy:
    /// 1. Access wgpu's Vulkan device via HAL
    /// 2. Create VkImage with external memory using that device
    /// 3. Export handle and import to CUDA
    /// 4. Use texture_from_raw + create_texture_from_hal to wrap as wgpu texture
    fn create_shared_surface_via_hal(
        wgpu_device: &wgpu::Device,
        id: u32,
        width: u32,
        height: u32,
        is_10bit: bool,
    ) -> anyhow::Result<(ZeroCopySharedSurface, VulkanSurfaceResources)> {
        use anyhow::anyhow;
        use std::ops::Deref;

        // Choose Vulkan formats
        let (y_vk_format, uv_vk_format) = if is_10bit {
            (vk::Format::R16_UNORM, vk::Format::R16G16_UNORM)
        } else {
            (vk::Format::R8_UNORM, vk::Format::R8G8_UNORM)
        };

        // Choose wgpu formats
        let (y_wgpu_format, uv_wgpu_format) = if is_10bit {
            (wgpu::TextureFormat::R16Unorm, wgpu::TextureFormat::Rg16Unorm)
        } else {
            (wgpu::TextureFormat::R8Unorm, wgpu::TextureFormat::Rg8Unorm)
        };

        // Access wgpu's Vulkan device via HAL (wgpu 28 API - returns Option<impl Deref>)
        unsafe {
            let hal_device_guard = wgpu_device.as_hal::<wgpu::hal::vulkan::Api>()
                .ok_or_else(|| anyhow!("Not a Vulkan device"))?;
            let hal_device = hal_device_guard.deref();

            // Check if external memory extension is enabled on wgpu's device
            let enabled_extensions = hal_device.enabled_device_extensions();

            #[cfg(unix)]
            let ext_name = "external_memory_fd";
            #[cfg(windows)]
            let ext_name = "external_memory_win32";

            let has_external_memory = enabled_extensions.iter().any(|ext| {
                ext.to_str().map(|s| s.contains(ext_name)).unwrap_or(false)
            });

            if !has_external_memory {
                log::info!(
                    "wgpu Vulkan device doesn't have VK_KHR_{} enabled. \
                     True zero-copy not available, falling back to staging. \
                     Enabled extensions: {:?}",
                    ext_name,
                    enabled_extensions.iter()
                        .filter_map(|e| e.to_str().ok())
                        .collect::<Vec<_>>()
                );
                return Err(anyhow!("External memory extension not enabled on wgpu device"));
            }

            // Get the raw ash device from wgpu's HAL
            let ash_device = hal_device.raw_device();
            let instance = hal_device.shared_instance().raw_instance();

            // Get physical device for memory properties
            let physical_device = hal_device.raw_physical_device();
            let mem_props = instance.get_physical_device_memory_properties(physical_device);

            // Find device-local memory type
            let memory_type_index = Self::find_device_local_memory_type(&mem_props)?;

            // Load external memory extension functions and create shared images
            #[cfg(unix)]
            let (y_image, y_memory, uv_image, uv_memory, cuda_y_ext_mem, cuda_y_array, cuda_y_mipmap, cuda_uv_ext_mem, cuda_uv_array, cuda_uv_mipmap, y_pitch, uv_pitch) = {
                let external_memory_fd =
                    ash::khr::external_memory_fd::Device::new(instance, ash_device);

                // Create Y plane (full resolution)
                let (y_image, y_memory, y_size, y_fd, y_row_pitch, _y_data_offset) = Self::create_external_image_hal(
                    ash_device,
                    &external_memory_fd,
                    width,
                    height,
                    y_vk_format,
                    memory_type_index,
                )?;

                // Create UV plane (half resolution)
                let (uv_image, uv_memory, uv_size, uv_fd, uv_row_pitch, _uv_data_offset) = Self::create_external_image_hal(
                    ash_device,
                    &external_memory_fd,
                    width / 2,
                    height / 2,
                    uv_vk_format,
                    memory_type_index,
                )?;

                // Import into CUDA as mipmapped arrays (preferred for Vulkan image interop)
                // With OPTIMAL tiling, use the actual image dimensions
                let y_format = if is_10bit {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT16
                } else {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT8
                };
                let (cuda_y_ext_mem, cuda_y_mipmap, cuda_y_array) = Self::import_fd_to_cuda_array(
                    y_fd,
                    y_size,
                    width,
                    height,
                    1, // 1 channel for Y (R8)
                    y_format,
                )?;

                // UV plane: RG8 format (2 channels)
                let uv_format = if is_10bit {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT16
                } else {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT8
                };
                let (cuda_uv_ext_mem, cuda_uv_mipmap, cuda_uv_array) = Self::import_fd_to_cuda_array(
                    uv_fd,
                    uv_size,
                    width / 2,
                    height / 2,
                    2, // 2 channels for UV (RG8)
                    uv_format,
                )?;

                (y_image, y_memory, uv_image, uv_memory, cuda_y_ext_mem, cuda_y_array, cuda_y_mipmap, cuda_uv_ext_mem, cuda_uv_array, cuda_uv_mipmap, y_row_pitch, uv_row_pitch)
            };

            #[cfg(windows)]
            let (y_image, y_memory, uv_image, uv_memory, cuda_y_ext_mem, cuda_y_array, cuda_y_mipmap, cuda_uv_ext_mem, cuda_uv_array, cuda_uv_mipmap, y_pitch, uv_pitch) = {
                let external_memory_win32 =
                    ash::khr::external_memory_win32::Device::new(instance, ash_device);

                // Create Y plane (full resolution)
                let (y_image, y_memory, y_size, y_handle, y_row_pitch, _y_data_offset) = Self::create_external_image_hal(
                    ash_device,
                    &external_memory_win32,
                    width,
                    height,
                    y_vk_format,
                    memory_type_index,
                )?;

                // Create UV plane (half resolution)
                let (uv_image, uv_memory, uv_size, uv_handle, uv_row_pitch, _uv_data_offset) = Self::create_external_image_hal(
                    ash_device,
                    &external_memory_win32,
                    width / 2,
                    height / 2,
                    uv_vk_format,
                    memory_type_index,
                )?;

                // Import into CUDA as mipmapped arrays (preferred for Vulkan image interop)
                // With OPTIMAL tiling, use the actual image dimensions
                let y_format = if is_10bit {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT16
                } else {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT8
                };
                let (cuda_y_ext_mem, cuda_y_mipmap, cuda_y_array) = Self::import_handle_to_cuda_array(
                    y_handle,
                    y_size,
                    width,
                    height,
                    1, // 1 channel for Y (R8)
                    y_format,
                )?;

                // UV plane: RG8 format (2 channels)
                let uv_format = if is_10bit {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT16
                } else {
                    cuda_ffi::CUarray_format::CU_AD_FORMAT_UNSIGNED_INT8
                };
                let (cuda_uv_ext_mem, cuda_uv_mipmap, cuda_uv_array) = Self::import_handle_to_cuda_array(
                    uv_handle,
                    uv_size,
                    width / 2,
                    height / 2,
                    2, // 2 channels for UV (RG8)
                    uv_format,
                )?;

                (y_image, y_memory, uv_image, uv_memory, cuda_y_ext_mem, cuda_y_array, cuda_y_mipmap, cuda_uv_ext_mem, cuda_uv_array, cuda_uv_mipmap, y_row_pitch, uv_row_pitch)
            };

            // Transition images to GENERAL layout once at creation time.
            // GENERAL layout supports both shader reads and external writes (CUDA).
            Self::transition_image_layout_initial(
                hal_device,
                y_image,
                "Y",
                id,
            )?;
            Self::transition_image_layout_initial(
                hal_device,
                uv_image,
                "UV",
                id,
            )?;

            // Wrap VkImages as wgpu textures via HAL API
            let y_texture = Self::wrap_vk_image_as_wgpu_texture(
                wgpu_device,
                hal_device,
                y_image,
                width,
                height,
                y_wgpu_format,
                &format!("ZeroCopy Y Surface {}", id),
            )?;

            let uv_texture = Self::wrap_vk_image_as_wgpu_texture(
                wgpu_device,
                hal_device,
                uv_image,
                width / 2,
                height / 2,
                uv_wgpu_format,
                &format!("ZeroCopy UV Surface {}", id),
            )?;

            // Create texture views for shader sampling
            let y_view = y_texture.create_view(&wgpu::TextureViewDescriptor::default());
            let uv_view = uv_texture.create_view(&wgpu::TextureViewDescriptor::default());

            let surface = ZeroCopySharedSurface {
                id,
                width,
                height,
                vk_y_image: y_image,
                vk_uv_image: uv_image,
                y_texture,
                uv_texture,
                y_view,
                uv_view,
                cuda_y_array,
                cuda_uv_array,
                cuda_y_mipmap,
                cuda_uv_mipmap,
                y_pitch,
                uv_pitch,
                is_10bit,
            };

            let resources = VulkanSurfaceResources {
                y_image,
                uv_image,
                y_memory,
                uv_memory,
                cuda_y_ext_mem,
                cuda_uv_ext_mem,
                cuda_y_mipmap,
                cuda_uv_mipmap,
            };

            Ok((surface, resources))
        }
    }

    /// Find a device-local memory type.
    fn find_device_local_memory_type(
        mem_props: &vk::PhysicalDeviceMemoryProperties,
    ) -> anyhow::Result<u32> {
        for i in 0..mem_props.memory_type_count {
            let mem_type = mem_props.memory_types[i as usize];
            if mem_type.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                return Ok(i);
            }
        }
        Err(anyhow::anyhow!("No device-local memory type found"))
    }

    /// Transition an image from UNDEFINED to GENERAL layout at creation time.
    /// This ensures the image is in a usable state for both CUDA writes and Vulkan reads.
    unsafe fn transition_image_layout_initial(
        hal_device: &wgpu::hal::vulkan::Device,
        image: vk::Image,
        plane_name: &str,
        surface_id: u32,
    ) -> anyhow::Result<()> {
        use anyhow::anyhow;

        let ash_device = hal_device.raw_device();
        let queue_family_index = hal_device.queue_family_index();
        let vk_queue = hal_device.raw_queue();

        // Create a one-time command buffer for the transition
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);

        let command_pool = ash_device.create_command_pool(&pool_info, None)
            .map_err(|e| anyhow!("Failed to create command pool: {:?}", e))?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);

        let command_buffers = ash_device.allocate_command_buffers(&alloc_info)
            .map_err(|e| anyhow!("Failed to allocate command buffer: {:?}", e))?;
        let cmd = command_buffers[0];

        // Begin and record the layout transition
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        ash_device.begin_command_buffer(cmd, &begin_info)
            .map_err(|e| anyhow!("Failed to begin command buffer: {:?}", e))?;

        // Transition from UNDEFINED to GENERAL
        // GENERAL layout works for both shader reads and external (CUDA) writes
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())  // No prior access
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });

        ash_device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );

        ash_device.end_command_buffer(cmd)
            .map_err(|e| anyhow!("Failed to end command buffer: {:?}", e))?;

        // Submit and wait
        let submit_info = vk::SubmitInfo::default()
            .command_buffers(&command_buffers);

        ash_device.queue_submit(vk_queue, &[submit_info], vk::Fence::null())
            .map_err(|e| anyhow!("Failed to submit: {:?}", e))?;

        ash_device.queue_wait_idle(vk_queue)
            .map_err(|e| anyhow!("Failed to wait: {:?}", e))?;

        // Cleanup
        ash_device.destroy_command_pool(command_pool, None);

        log::debug!("Surface {} {} plane transitioned to GENERAL layout", surface_id, plane_name);
        Ok(())
    }

    /// Create a Vulkan image with external memory and export as fd.
    ///
    /// Returns (image, memory, size, fd, row_pitch, data_offset) where:
    /// - row_pitch is the actual bytes per row from Vulkan (may include padding)
    /// - data_offset is where image data starts within the memory allocation
    #[cfg(unix)]
    unsafe fn create_external_image_hal(
        device: &ash::Device,
        external_memory_fd: &ash::khr::external_memory_fd::Device,
        width: u32,
        height: u32,
        format: vk::Format,
        memory_type_index: u32,
    ) -> anyhow::Result<(vk::Image, vk::DeviceMemory, usize, OwnedFd, usize, usize)> {
        use anyhow::anyhow;

        // Create image with external memory flag
        let mut external_memory_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);

        let image_create_info = vk::ImageCreateInfo::default()
            .push_next(&mut external_memory_info)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL) // OPTIMAL works for CUDA array mapping
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = device.create_image(&image_create_info, None)
            .map_err(|e| anyhow!("Failed to create image: {:?}", e))?;

        let mem_reqs = device.get_image_memory_requirements(image);

        // Allocate with export flag
        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);

        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut export_info)
            .allocation_size(mem_reqs.size)
            .memory_type_index(memory_type_index);

        let memory = device.allocate_memory(&alloc_info, None)
            .map_err(|e| anyhow!("Failed to allocate memory: {:?}", e))?;

        device.bind_image_memory(image, memory, 0)
            .map_err(|e| anyhow!("Failed to bind image memory: {:?}", e))?;

        // Query the actual image layout to get the true row pitch.
        let subresource = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            array_layer: 0,
        };
        let layout = device.get_image_subresource_layout(image, subresource);

        log::debug!(
            "Vulkan image layout (Linux): offset={}, size={}, row_pitch={}, array_pitch={}, depth_pitch={}",
            layout.offset, layout.size, layout.row_pitch, layout.array_pitch, layout.depth_pitch
        );

        // Export as fd
        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);

        let fd = external_memory_fd.get_memory_fd(&fd_info)
            .map_err(|e| anyhow!("Failed to export memory fd: {:?}", e))?;

        let owned_fd = OwnedFd::from_raw_fd(fd);

        // Return offset so we can add it to CUDA pointer
        Ok((image, memory, mem_reqs.size as usize, owned_fd, layout.row_pitch as usize, layout.offset as usize))
    }

    /// Create a Vulkan image with external memory and export as Windows handle.
    ///
    /// We use OPAQUE_WIN32_KMT (Kernel-Mode Transport) handles which are globally
    /// shared and don't require explicit security descriptor setup.
    ///
    /// Returns (image, memory, size, handle, row_pitch, data_offset) where:
    /// - row_pitch is the actual bytes per row from Vulkan (may include padding)
    /// - data_offset is where image data starts within the memory allocation
    #[cfg(windows)]
    unsafe fn create_external_image_hal(
        device: &ash::Device,
        external_memory_win32: &ash::khr::external_memory_win32::Device,
        width: u32,
        height: u32,
        format: vk::Format,
        memory_type_index: u32,
    ) -> anyhow::Result<(vk::Image, vk::DeviceMemory, usize, OwnedHandle, usize, usize)> {
        use anyhow::anyhow;

        // Use OPAQUE_WIN32_KMT for simpler same-process sharing
        let handle_type = vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32_KMT;

        // Create image with external memory flag
        let mut external_memory_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(handle_type);

        let image_create_info = vk::ImageCreateInfo::default()
            .push_next(&mut external_memory_info)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL) // OPTIMAL works for CUDA array mapping
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = device.create_image(&image_create_info, None)
            .map_err(|e| anyhow!("Failed to create image: {:?}", e))?;

        let mem_reqs = device.get_image_memory_requirements(image);

        // Allocate with export flag for KMT handle
        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(handle_type);

        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_reqs.size)
            .memory_type_index(memory_type_index);
        alloc_info.p_next = &mut export_info as *mut _ as *const _;

        let memory = device.allocate_memory(&alloc_info, None)
            .map_err(|e| anyhow!("Failed to allocate memory: {:?}", e))?;

        device.bind_image_memory(image, memory, 0)
            .map_err(|e| anyhow!("Failed to bind image memory: {:?}", e))?;

        // Query the actual image layout to get the true row pitch.
        let subresource = vk::ImageSubresource {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            array_layer: 0,
        };
        let layout = device.get_image_subresource_layout(image, subresource);

        log::debug!(
            "Vulkan image layout: offset={}, size={}, row_pitch={}, array_pitch={}, depth_pitch={}",
            layout.offset, layout.size, layout.row_pitch, layout.array_pitch, layout.depth_pitch
        );

        // Export as Windows KMT handle
        let handle_info = vk::MemoryGetWin32HandleInfoKHR::default()
            .memory(memory)
            .handle_type(handle_type);

        let raw_handle = external_memory_win32.get_memory_win32_handle(&handle_info)
            .map_err(|e| anyhow!("Failed to export memory KMT handle: {:?}", e))?;

        log::debug!(
            "Exported Win32 KMT handle: {:?} for memory size {}",
            raw_handle, mem_reqs.size
        );

        let owned_handle = OwnedHandle::from_raw_handle(raw_handle as *mut std::ffi::c_void);

        // Return offset so we can add it to CUDA pointer
        Ok((image, memory, mem_reqs.size as usize, owned_handle, layout.row_pitch as usize, layout.offset as usize))
    }

    /// Import fd into CUDA (Unix).
    #[cfg(unix)]
    unsafe fn import_fd_to_cuda(
        fd: OwnedFd,
        size: usize,
    ) -> anyhow::Result<(cuda_ffi::CUexternalMemory, u64)> {
        use anyhow::anyhow;

        let ext_mem_handle_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
            type_: cuda_ffi::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
            handle: cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle {
                fd: fd.into_raw_fd(),
            },
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };

        let mut ext_mem: cuda_ffi::CUexternalMemory = std::ptr::null_mut();
        let result = cuda_ffi::cuImportExternalMemory(&mut ext_mem, &ext_mem_handle_desc);
        if result != 0 {
            return Err(anyhow!("cuImportExternalMemory failed: error {}", result));
        }

        log::debug!("cuImportExternalMemory succeeded: ext_mem={:?}", ext_mem);

        let buffer_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
            offset: 0,
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };

        let mut dev_ptr: cuda_ffi::CUdeviceptr = 0;
        let result = cuda_ffi::cuExternalMemoryGetMappedBuffer(&mut dev_ptr, ext_mem, &buffer_desc);
        if result != 0 {
            cuda_ffi::cuDestroyExternalMemory(ext_mem);
            return Err(anyhow!("cuExternalMemoryGetMappedBuffer failed: error {}", result));
        }

        log::debug!("cuExternalMemoryGetMappedBuffer succeeded: dev_ptr=0x{:x}", dev_ptr);

        Ok((ext_mem, dev_ptr))
    }

    /// Import Windows KMT handle into CUDA.
    #[cfg(windows)]
    unsafe fn import_handle_to_cuda(
        handle: OwnedHandle,
        size: usize,
    ) -> anyhow::Result<(cuda_ffi::CUexternalMemory, u64)> {
        use anyhow::anyhow;
        use std::os::windows::io::AsRawHandle;

        let raw_handle = handle.as_raw_handle();
        log::debug!(
            "Importing Win32 KMT handle to CUDA: handle={:?}, size={}",
            raw_handle, size
        );

        if raw_handle.is_null() {
            return Err(anyhow!("Win32 KMT handle is NULL"));
        }

        let ext_mem_handle_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
            type_: cuda_ffi::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT,
            handle: cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle {
                win32: cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle_win32 {
                    handle: handle.into_raw_handle(),
                    name: std::ptr::null(),
                },
            },
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };

        let mut ext_mem: cuda_ffi::CUexternalMemory = std::ptr::null_mut();
        let result = cuda_ffi::cuImportExternalMemory(&mut ext_mem, &ext_mem_handle_desc);
        if result != 0 {
            let error_name = match result {
                1 => "CUDA_ERROR_INVALID_VALUE",
                201 => "CUDA_ERROR_INVALID_CONTEXT",
                400 => "CUDA_ERROR_INVALID_HANDLE",
                _ => "Unknown",
            };
            return Err(anyhow!(
                "cuImportExternalMemory failed: error {} ({}). Handle={:?}, size={}.",
                result, error_name, raw_handle, size
            ));
        }

        log::debug!("cuImportExternalMemory succeeded: ext_mem={:?}", ext_mem);

        let buffer_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
            offset: 0,
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };

        let mut dev_ptr: cuda_ffi::CUdeviceptr = 0;
        let result = cuda_ffi::cuExternalMemoryGetMappedBuffer(&mut dev_ptr, ext_mem, &buffer_desc);
        if result != 0 {
            cuda_ffi::cuDestroyExternalMemory(ext_mem);
            return Err(anyhow!("cuExternalMemoryGetMappedBuffer failed: error {}", result));
        }

        log::debug!("cuExternalMemoryGetMappedBuffer succeeded: dev_ptr=0x{:x}", dev_ptr);

        Ok((ext_mem, dev_ptr))
    }

    /// Import a Windows KMT handle to CUDA as a mipmapped array.
    ///
    /// This is the preferred method for Vulkan image interop - uses
    /// cuExternalMemoryGetMappedMipmappedArray instead of buffer mapping.
    #[cfg(windows)]
    unsafe fn import_handle_to_cuda_array(
        handle: OwnedHandle,
        size: usize,
        width: u32,
        height: u32,
        num_channels: u32,
        format: cuda_ffi::CUarray_format,
    ) -> anyhow::Result<(cuda_ffi::CUexternalMemory, cuda_ffi::CUmipmappedArray, cuda_ffi::CUarray)> {
        use anyhow::anyhow;
        use std::os::windows::io::AsRawHandle;

        let raw_handle = handle.as_raw_handle();
        log::debug!(
            "Importing Win32 KMT handle to CUDA array: handle={:?}, size={}, {}x{}, channels={}",
            raw_handle, size, width, height, num_channels
        );

        if raw_handle.is_null() {
            return Err(anyhow!("Win32 KMT handle is NULL"));
        }

        // Import external memory
        let ext_mem_handle_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
            type_: cuda_ffi::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT,
            handle: cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle {
                win32: cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle_win32 {
                    handle: handle.into_raw_handle(),
                    name: std::ptr::null(),
                },
            },
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };

        let mut ext_mem: cuda_ffi::CUexternalMemory = std::ptr::null_mut();
        let result = cuda_ffi::cuImportExternalMemory(&mut ext_mem, &ext_mem_handle_desc);
        if result != 0 {
            return Err(anyhow!("cuImportExternalMemory failed: error {}", result));
        }

        log::debug!("cuImportExternalMemory (array) succeeded: ext_mem={:?}", ext_mem);

        // Map as mipmapped array - this is key for proper Vulkan image interop
        let mipmap_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC {
            offset: 0,
            arrayDesc: cuda_ffi::CUDA_ARRAY3D_DESCRIPTOR {
                Width: width as usize,
                Height: height as usize,
                Depth: 0, // 2D array
                Format: format,
                NumChannels: num_channels,
                Flags: 0,
            },
            numLevels: 1,
            reserved: [0; 16],
        };

        let mut mipmap: cuda_ffi::CUmipmappedArray = std::ptr::null_mut();
        let result = cuda_ffi::cuExternalMemoryGetMappedMipmappedArray(&mut mipmap, ext_mem, &mipmap_desc);
        if result != 0 {
            cuda_ffi::cuDestroyExternalMemory(ext_mem);
            return Err(anyhow!(
                "cuExternalMemoryGetMappedMipmappedArray failed: error {} (size={}, {}x{}, channels={})",
                result, size, width, height, num_channels
            ));
        }

        log::debug!("cuExternalMemoryGetMappedMipmappedArray succeeded: mipmap={:?}", mipmap);

        // Get level 0 as a CUDA array
        let mut array: cuda_ffi::CUarray = std::ptr::null_mut();
        let result = cuda_ffi::cuMipmappedArrayGetLevel(&mut array, mipmap, 0);
        if result != 0 {
            cuda_ffi::cuMipmappedArrayDestroy(mipmap);
            cuda_ffi::cuDestroyExternalMemory(ext_mem);
            return Err(anyhow!("cuMipmappedArrayGetLevel failed: error {}", result));
        }

        log::debug!("cuMipmappedArrayGetLevel succeeded: array={:?}", array);

        Ok((ext_mem, mipmap, array))
    }

    /// Import a Linux fd to CUDA as a mipmapped array.
    #[cfg(unix)]
    unsafe fn import_fd_to_cuda_array(
        fd: OwnedFd,
        size: usize,
        width: u32,
        height: u32,
        num_channels: u32,
        format: cuda_ffi::CUarray_format,
    ) -> anyhow::Result<(cuda_ffi::CUexternalMemory, cuda_ffi::CUmipmappedArray, cuda_ffi::CUarray)> {
        use anyhow::anyhow;

        log::debug!(
            "Importing fd to CUDA array: size={}, {}x{}, channels={}",
            size, width, height, num_channels
        );

        // Import external memory
        let ext_mem_handle_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
            type_: cuda_ffi::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
            handle: cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle {
                fd: fd.into_raw_fd(),
            },
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };

        let mut ext_mem: cuda_ffi::CUexternalMemory = std::ptr::null_mut();
        let result = cuda_ffi::cuImportExternalMemory(&mut ext_mem, &ext_mem_handle_desc);
        if result != 0 {
            return Err(anyhow!("cuImportExternalMemory failed: error {}", result));
        }

        // Map as mipmapped array
        let mipmap_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC {
            offset: 0,
            arrayDesc: cuda_ffi::CUDA_ARRAY3D_DESCRIPTOR {
                Width: width as usize,
                Height: height as usize,
                Depth: 0,
                Format: format,
                NumChannels: num_channels,
                Flags: 0,
            },
            numLevels: 1,
            reserved: [0; 16],
        };

        let mut mipmap: cuda_ffi::CUmipmappedArray = std::ptr::null_mut();
        let result = cuda_ffi::cuExternalMemoryGetMappedMipmappedArray(&mut mipmap, ext_mem, &mipmap_desc);
        if result != 0 {
            cuda_ffi::cuDestroyExternalMemory(ext_mem);
            return Err(anyhow!(
                "cuExternalMemoryGetMappedMipmappedArray failed: error {}",
                result
            ));
        }

        // Get level 0
        let mut array: cuda_ffi::CUarray = std::ptr::null_mut();
        let result = cuda_ffi::cuMipmappedArrayGetLevel(&mut array, mipmap, 0);
        if result != 0 {
            cuda_ffi::cuMipmappedArrayDestroy(mipmap);
            cuda_ffi::cuDestroyExternalMemory(ext_mem);
            return Err(anyhow!("cuMipmappedArrayGetLevel failed: error {}", result));
        }

        Ok((ext_mem, mipmap, array))
    }

    /// Wrap a VkImage as a wgpu::Texture using HAL API.
    unsafe fn wrap_vk_image_as_wgpu_texture(
        wgpu_device: &wgpu::Device,
        hal_device: &wgpu::hal::vulkan::Device,
        vk_image: vk::Image,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        label: &str,
    ) -> anyhow::Result<wgpu::Texture> {
        use wgpu::TextureUses;

        let hal_desc = wgpu::hal::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: TextureUses::RESOURCE,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: vec![],
        };

        // Create HAL texture from raw VkImage
        // drop_callback = None means wgpu won't destroy the VkImage - we manage its lifetime
        let hal_texture = hal_device.texture_from_raw(
            vk_image,
            &hal_desc,
            None,
        );

        // Wrap HAL texture as wgpu::Texture
        let wgpu_texture = wgpu_device.create_texture_from_hal::<wgpu::hal::vulkan::Api>(
            hal_texture,
            &wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );

        Ok(wgpu_texture)
    }

    /// Acquire a surface from the pool.
    ///
    /// Uses Arc::strong_count to determine availability:
    /// - strong_count == 1 means only pool has it, so it's free
    /// - strong_count > 1 means someone else is using it
    ///
    /// Returns None if no surface becomes available within timeout (for clean shutdown).
    pub fn acquire(&self) -> Option<Arc<ZeroCopySharedSurface>> {
        let mut wait_count = 0u32;
        let max_wait = 500; // 500ms timeout for clean shutdown

        loop {
            // Find a surface with strong_count == 1 (only pool has reference)
            for surface in &self.surfaces {
                if Arc::strong_count(surface) == 1 {
                    return Some(surface.clone());
                }
            }

            // No surface available - wait a bit and try again
            wait_count += 1;
            if wait_count >= max_wait {
                log::debug!("ZeroCopy pool: timeout waiting for surface");
                return None;
            }
            if wait_count == 100 {
                log::debug!("ZeroCopy pool: waiting for surface (all {} in use)", self.surfaces.len());
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Try to acquire without blocking.
    pub fn try_acquire(&self) -> Option<Arc<ZeroCopySharedSurface>> {
        for surface in &self.surfaces {
            if Arc::strong_count(surface) == 1 {
                return Some(surface.clone());
            }
        }
        None
    }

    /// Get available count.
    pub fn available_count(&self) -> usize {
        self.surfaces
            .iter()
            .filter(|s| Arc::strong_count(s) == 1)
            .count()
    }

    /// Get total count.
    pub fn total_count(&self) -> usize {
        self.surfaces.len()
    }
}

impl Drop for ZeroCopySharedPool {
    fn drop(&mut self) {
        unsafe {
            // Set the context so we can destroy resources in the correct context
            // Note: We use cuCtxSetCurrent instead of cuCtxPushCurrent because after
            // video switching, cuCtxPushCurrent fails with error 201.
            if !self.cuda_context.is_null() {
                let result = cuda_ffi::cuCtxSetCurrent(self.cuda_context);
                if result != 0 {
                    log::warn!("cuCtxSetCurrent in drop failed: {}", result);
                }
            }

            // Destroy CUDA mipmapped arrays and external memory handles
            for resources in &self.vk_resources {
                // Destroy mipmapped arrays first (before external memory)
                if !resources.cuda_y_mipmap.is_null() {
                    cuda_ffi::cuMipmappedArrayDestroy(resources.cuda_y_mipmap);
                }
                if !resources.cuda_uv_mipmap.is_null() {
                    cuda_ffi::cuMipmappedArrayDestroy(resources.cuda_uv_mipmap);
                }
                // Then destroy external memory
                if !resources.cuda_y_ext_mem.is_null() {
                    cuda_ffi::cuDestroyExternalMemory(resources.cuda_y_ext_mem);
                }
                if !resources.cuda_uv_ext_mem.is_null() {
                    cuda_ffi::cuDestroyExternalMemory(resources.cuda_uv_ext_mem);
                }
            }

            // Note: We don't pop the context since we used cuCtxSetCurrent, not cuCtxPushCurrent.
            // We also do NOT release the primary context - this keeps external memory mappings
            // valid for subsequent videos.
        }

        // Note: Vulkan copy resources (command pool, fence) are NOT destroyed here.
        // They were created using wgpu's internal Vulkan device, and we don't have
        // a reference to that device in Drop. This is a minor leak at program exit.
        // The VkImages also leak (see below). Both are acceptable since this only
        // happens at program exit.
        //
        // Note: VkImages and VkDeviceMemory are owned by wgpu's device.
        // wgpu textures hold references but don't own the underlying VkImage
        // (we passed None for drop_callback in texture_from_raw).
        log::info!("ZeroCopySharedPool dropped, CUDA resources cleaned up");
    }
}

/// Copy frame data from CUDA to shared surface using CUDA arrays.
///
/// Uses cuMemcpy3DPeerAsync with CU_MEMORYTYPE_ARRAY for proper external memory interop.
/// Caller must ensure:
/// - src pointers are from FFmpeg's CUDA context (NVDEC output)
/// - surface was created in dst_context (pool's primary context)
///
/// # Safety
/// Caller must ensure the pointers and contexts are valid.
pub unsafe fn copy_frame_to_shared_surface(
    surface: &ZeroCopySharedSurface,
    src_y_ptr: u64,
    src_uv_ptr: u64,
    src_y_pitch: usize,
    src_uv_pitch: usize,
    dst_context: cuda_ffi::CUcontext,
    src_context: cuda_ffi::CUcontext,
) -> Result<(), u32> {
    // Set destination context (where shared memory lives)
    // Note: We use cuCtxSetCurrent instead of cuCtxPushCurrent because after a pool
    // is dropped and recreated, cuCtxPushCurrent fails with error 201 even though
    // the context handle is still valid for cuCtxSetCurrent.
    let result = cuda_ffi::cuCtxSetCurrent(dst_context);
    if result != 0 {
        log::error!("copy_frame: cuCtxSetCurrent(dst) failed: {}", result);
        return Err(result);
    }

    let width = surface.width as usize;
    let height = surface.height as usize;

    // Log copy parameters - always log first few of each pool (use pool address as key)
    static LAST_POOL_ADDR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    static COPY_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    let pool_addr = surface as *const _ as usize;
    let last_addr = LAST_POOL_ADDR.load(std::sync::atomic::Ordering::Relaxed);

    // Reset counter when pool changes
    if pool_addr != last_addr {
        LAST_POOL_ADDR.store(pool_addr, std::sync::atomic::Ordering::Relaxed);
        COPY_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
        log::debug!("CUDA copy: new pool detected, resetting counter");
    }

    let copy_num = COPY_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if copy_num < 3 {
        log::debug!(
            "CUDA copy #{}: Y 0x{:x}→{:?}, UV 0x{:x}→{:?}, {}x{}",
            copy_num,
            src_y_ptr, surface.cuda_y_array,
            src_uv_ptr, surface.cuda_uv_array,
            width, height
        );
    }

    // Y plane copy: DEVICE -> ARRAY
    // For arrays, we don't specify pitch - the array knows its own layout
    let y_copy = cuda_ffi::CUDA_MEMCPY3D_PEER {
        srcXInBytes: 0,
        srcY: 0,
        srcZ: 0,
        srcLOD: 0,
        srcMemoryType: cuda_ffi::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: src_y_ptr,
        srcArray: std::ptr::null_mut(),
        srcContext: src_context,
        srcPitch: src_y_pitch,
        srcHeight: height,

        dstXInBytes: 0,
        dstY: 0,
        dstZ: 0,
        dstLOD: 0,
        dstMemoryType: cuda_ffi::CUmemorytype::CU_MEMORYTYPE_ARRAY,
        dstHost: std::ptr::null_mut(),
        dstDevice: 0,
        dstArray: surface.cuda_y_array,
        dstContext: dst_context,
        dstPitch: 0, // Not used for arrays
        dstHeight: 0, // Not used for arrays

        // For 10-bit (P010): Y is R16 = 2 bytes per pixel
        // For 8-bit (NV12): Y is R8 = 1 byte per pixel
        WidthInBytes: if surface.is_10bit { width * 2 } else { width },
        Height: height,
        Depth: 1,
    };

    let result = cuda_ffi::cuMemcpy3DPeerAsync(&y_copy, std::ptr::null_mut());
    if result != 0 {
        log::error!("cuMemcpy3DPeerAsync (Y array) failed: {}", result);
        return Err(result);
    }

    // UV plane copy: DEVICE -> ARRAY (half resolution)
    let uv_width = width / 2;
    let uv_height = height / 2;

    let uv_copy = cuda_ffi::CUDA_MEMCPY3D_PEER {
        srcXInBytes: 0,
        srcY: 0,
        srcZ: 0,
        srcLOD: 0,
        srcMemoryType: cuda_ffi::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        srcHost: std::ptr::null(),
        srcDevice: src_uv_ptr,
        srcArray: std::ptr::null_mut(),
        srcContext: src_context,
        srcPitch: src_uv_pitch,
        srcHeight: uv_height,

        dstXInBytes: 0,
        dstY: 0,
        dstZ: 0,
        dstLOD: 0,
        dstMemoryType: cuda_ffi::CUmemorytype::CU_MEMORYTYPE_ARRAY,
        dstHost: std::ptr::null_mut(),
        dstDevice: 0,
        dstArray: surface.cuda_uv_array,
        dstContext: dst_context,
        dstPitch: 0, // Not used for arrays
        dstHeight: 0, // Not used for arrays

        // For 10-bit (P010): UV is RG16 = 4 bytes per pixel
        // For 8-bit (NV12): UV is RG8 = 2 bytes per pixel
        WidthInBytes: if surface.is_10bit { uv_width * 4 } else { uv_width * 2 },
        Height: uv_height,
        Depth: 1,
    };

    let result = cuda_ffi::cuMemcpy3DPeerAsync(&uv_copy, std::ptr::null_mut());
    if result != 0 {
        log::error!("cuMemcpy3DPeerAsync (UV array) failed: {}", result);
        return Err(result);
    }

    // CRITICAL: Synchronize before returning!
    // Vulkan may start sampling immediately after this function returns.
    // cuCtxSynchronize ensures the async copy is complete.
    let result = cuda_ffi::cuCtxSynchronize();
    if result != 0 {
        log::error!("cuCtxSynchronize failed: {}", result);
        return Err(result);
    }

    if copy_num < 3 {
        log::debug!("CUDA array copy #{} completed", copy_num);
    }

    // Note: We don't pop the context since we used cuCtxSetCurrent, not cuCtxPushCurrent.
    // The context remains set, which is fine since we always set it before operations.

    Ok(())
}
