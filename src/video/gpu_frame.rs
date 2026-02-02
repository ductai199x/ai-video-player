//! GPU-backed video frame types for hardware decoding.
//!
//! Three modes of operation:
//!
//! 1. **True Zero-copy** (best): Frames use ZeroCopySharedSurface with CUDA-Vulkan interop.
//!    NVDEC → cuMemcpy3DPeerAsync → shared memory → wgpu samples directly. No CPU involved!
//!
//! 2. **Pre-allocated textures** (good): Frames reference textures from HwDecodeSurfacePool.
//!    Still requires av_hwframe_transfer_data + queue.write_texture but textures are pooled.
//!
//! 3. **CPU staging** (fallback): Frames hold Vec<u8> data that needs to be uploaded.
//!    Used when zero-copy isn't available.

use std::sync::{Arc, Weak};

use super::frame::PixelFormat;

#[cfg(feature = "nvdec")]
use crate::cuda::HwDecodeSurface;

#[cfg(feature = "nvdec")]
use crate::cuda::ZeroCopySharedSurface;

#[cfg(feature = "nvdec")]
use crate::cuda::ZeroCopySharedPool;

/// GPU-backed frame with pre-allocated textures.
///
/// The frame holds a reference to a surface from the pool.
/// When dropped, the surface is returned to the pool for reuse.
pub struct GpuFrame {
    /// True zero-copy surface (CUDA-Vulkan interop, no CPU copy!)
    /// DEPRECATED: Use zero_copy_pool instead for the new display texture approach.
    #[cfg(feature = "nvdec")]
    pub zero_copy_surface: Option<Arc<ZeroCopySharedSurface>>,
    /// Zero-copy pool reference - tells renderer to use pool's display textures.
    /// This is the new approach that avoids HAL texture switching issues.
    #[cfg(feature = "nvdec")]
    pub zero_copy_pool: Option<Arc<ZeroCopySharedPool>>,
    /// Pre-allocated surface with textures (still requires upload)
    #[cfg(feature = "nvdec")]
    pub surface: Option<Arc<HwDecodeSurface>>,
    /// Fallback: CPU data for staging
    pub cpu_data: Option<GpuFrameData>,
    /// Frame width
    pub width: u32,
    /// Frame height
    pub height: u32,
    /// Presentation timestamp in seconds
    pub pts: f64,
    /// Pixel format
    pub format: PixelFormat,
}

impl std::fmt::Debug for GpuFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuFrame")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("pts", &self.pts)
            .field("format", &self.format)
            .finish()
    }
}

/// CPU staging data for GpuFrame (used when zero-copy not available).
#[derive(Debug)]
pub struct GpuFrameData {
    /// Y plane data
    pub y_data: Vec<u8>,
    /// UV plane data (NV12 interleaved)
    pub uv_data: Vec<u8>,
    /// Y stride
    pub y_stride: usize,
    /// UV stride
    pub uv_stride: usize,
}

#[allow(dead_code)]
impl GpuFrame {
    /// Create a new GPU frame backed by a true zero-copy shared surface.
    ///
    /// DEPRECATED: Use from_zero_copy_pool instead for the new display texture approach.
    #[cfg(feature = "nvdec")]
    pub fn from_zero_copy_surface(
        surface: Arc<ZeroCopySharedSurface>,
        pts: f64,
    ) -> Self {
        let width = surface.width;
        let height = surface.height;

        Self {
            zero_copy_surface: Some(surface),
            zero_copy_pool: None,
            surface: None,
            cpu_data: None,
            width,
            height,
            pts,
            format: PixelFormat::Nv12,
        }
    }

    /// Create a new GPU frame using the pool's display textures.
    ///
    /// This is the optimal path: CUDA has written to the pool's shared surface,
    /// then vkCmdCopyImage copied to the display textures. The renderer just
    /// binds the pool's display texture views.
    #[cfg(feature = "nvdec")]
    pub fn from_zero_copy_pool(
        pool: Arc<ZeroCopySharedPool>,
        pts: f64,
        is_10bit: bool,
    ) -> Self {
        let width = pool.width;
        let height = pool.height;

        Self {
            zero_copy_surface: None,
            zero_copy_pool: Some(pool),
            surface: None,
            cpu_data: None,
            width,
            height,
            pts,
            format: if is_10bit { PixelFormat::P010 } else { PixelFormat::Nv12 },
        }
    }

    /// Create a new GPU frame backed by a pool surface (still requires upload).
    #[cfg(feature = "nvdec")]
    pub fn from_surface(surface: Arc<HwDecodeSurface>, pts: f64) -> Self {
        let width = surface.width;
        let height = surface.height;

        Self {
            zero_copy_surface: None,
            zero_copy_pool: None,
            surface: Some(surface),
            cpu_data: None,
            width,
            height,
            pts,
            format: PixelFormat::Nv12,
        }
    }

    /// Create a new GPU frame with CPU staging data.
    pub fn from_data(
        y_data: Vec<u8>,
        uv_data: Vec<u8>,
        y_stride: usize,
        uv_stride: usize,
        width: u32,
        height: u32,
        pts: f64,
    ) -> Self {
        Self {
            #[cfg(feature = "nvdec")]
            zero_copy_surface: None,
            #[cfg(feature = "nvdec")]
            zero_copy_pool: None,
            #[cfg(feature = "nvdec")]
            surface: None,
            cpu_data: Some(GpuFrameData {
                y_data,
                uv_data,
                y_stride,
                uv_stride,
            }),
            width,
            height,
            pts,
            format: PixelFormat::Nv12,
        }
    }

    /// Check if this frame uses true zero-copy (CUDA-Vulkan interop).
    /// DEPRECATED: Use has_zero_copy_pool instead.
    #[cfg(feature = "nvdec")]
    pub fn has_zero_copy_surface(&self) -> bool {
        self.zero_copy_surface.is_some()
    }

    #[cfg(not(feature = "nvdec"))]
    pub fn has_zero_copy_surface(&self) -> bool {
        false
    }

    /// Check if this frame uses the pool's display textures (new approach).
    #[cfg(feature = "nvdec")]
    pub fn has_zero_copy_pool(&self) -> bool {
        self.zero_copy_pool.is_some()
    }

    #[cfg(not(feature = "nvdec"))]
    pub fn has_zero_copy_pool(&self) -> bool {
        false
    }

    /// Check if this frame uses pre-allocated textures (efficient staging).
    #[cfg(feature = "nvdec")]
    pub fn has_preallocated_textures(&self) -> bool {
        self.surface.is_some()
    }

    #[cfg(not(feature = "nvdec"))]
    pub fn has_preallocated_textures(&self) -> bool {
        false
    }
}

// ============================================================================
// Legacy types for backward compatibility during transition
// ============================================================================

/// GPU surface with automatic pool return (legacy).
#[allow(dead_code)]
pub struct GpuSurface {
    /// Unique surface ID
    pub id: u32,
    /// Width in pixels
    pub width: u32,
    /// Height in pixels
    pub height: u32,
    /// Y plane data (for CPU staging)
    pub y_data: Vec<u8>,
    /// UV plane data (interleaved, for CPU staging)
    pub uv_data: Vec<u8>,
    /// Y plane stride
    pub y_stride: usize,
    /// UV plane stride
    pub uv_stride: usize,
    /// Pool to return to on drop
    pool: Option<Weak<SurfacePoolHandle>>,
}

impl std::fmt::Debug for GpuSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSurface")
            .field("id", &self.id)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

impl Drop for GpuSurface {
    fn drop(&mut self) {
        if let Some(weak_pool) = &self.pool {
            if let Some(pool) = weak_pool.upgrade() {
                pool.release(self.id);
            }
        }
    }
}

/// Handle for returning surfaces to the pool.
#[allow(dead_code)]
pub struct SurfacePoolHandle {
    release_tx: crossbeam::channel::Sender<u32>,
}

#[allow(dead_code)]
impl SurfacePoolHandle {
    fn release(&self, surface_id: u32) {
        let _ = self.release_tx.send(surface_id);
    }
}

/// Internal surface data
#[allow(dead_code)]
struct SurfaceData {
    id: u32,
    y_data: Vec<u8>,
    uv_data: Vec<u8>,
}

/// Pool of GPU surfaces for hardware decoding (legacy CPU staging).
#[allow(dead_code)]
pub struct SurfacePool {
    /// Available surface IDs
    surfaces: Vec<SurfaceData>,
    /// Channel for receiving released surfaces
    release_rx: crossbeam::channel::Receiver<u32>,
    /// Handle for surfaces to release themselves
    handle: Arc<SurfacePoolHandle>,
    /// Pool dimensions
    width: u32,
    height: u32,
    /// Condition variable for blocking acquire
    available: std::sync::Condvar,
    /// Mutex protecting the free list
    free_list: std::sync::Mutex<Vec<u32>>,
}

#[allow(dead_code)]
impl SurfacePool {
    /// Create a new surface pool.
    pub fn new(width: u32, height: u32, count: usize) -> Self {
        log::info!(
            "Creating surface pool: {}x{}, {} surfaces",
            width,
            height,
            count
        );

        let (release_tx, release_rx) = crossbeam::channel::unbounded();
        let handle = Arc::new(SurfacePoolHandle { release_tx });

        // Pre-allocate surface data
        let y_size = (width * height) as usize;
        let uv_size = (width * height / 2) as usize;

        let mut surfaces = Vec::with_capacity(count);
        let mut free_list = Vec::with_capacity(count);

        for i in 0..count {
            let id = i as u32;
            surfaces.push(SurfaceData {
                id,
                y_data: vec![0u8; y_size],
                uv_data: vec![0u8; uv_size],
            });
            free_list.push(id);
        }

        Self {
            surfaces,
            release_rx,
            handle,
            width,
            height,
            available: std::sync::Condvar::new(),
            free_list: std::sync::Mutex::new(free_list),
        }
    }

    /// Acquire a surface from the pool. Blocks if none available.
    pub fn acquire(&self) -> u32 {
        // First, drain any released surfaces
        while let Ok(id) = self.release_rx.try_recv() {
            let mut free = self.free_list.lock().unwrap();
            if !free.contains(&id) {
                free.push(id);
            }
            self.available.notify_one();
        }

        let mut free = self.free_list.lock().unwrap();

        loop {
            if let Some(id) = free.pop() {
                return id;
            }

            free = self.available.wait(free).unwrap();

            while let Ok(id) = self.release_rx.try_recv() {
                if !free.contains(&id) {
                    free.push(id);
                }
            }
        }
    }

    /// Create a GpuSurface with custom data.
    pub fn create_surface_with_data(
        &self,
        surface_id: u32,
        y_data: Vec<u8>,
        uv_data: Vec<u8>,
        y_stride: usize,
        uv_stride: usize,
    ) -> Arc<GpuSurface> {
        Arc::new(GpuSurface {
            id: surface_id,
            width: self.width,
            height: self.height,
            y_data,
            uv_data,
            y_stride,
            uv_stride,
            pool: Some(Arc::downgrade(&self.handle)),
        })
    }

    /// Get pool dimensions.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Get the number of available surfaces.
    pub fn available_count(&self) -> usize {
        while let Ok(id) = self.release_rx.try_recv() {
            let mut free = self.free_list.lock().unwrap();
            if !free.contains(&id) {
                free.push(id);
            }
        }

        self.free_list.lock().unwrap().len()
    }

    /// Get the total number of surfaces.
    pub fn total_count(&self) -> usize {
        self.surfaces.len()
    }
}
