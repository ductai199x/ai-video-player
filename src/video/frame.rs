//! Video frame types for CPU and GPU backed frames.

use super::gpu_frame::GpuFrame;

/// Pixel format for video frames
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    /// Planar YUV 4:2:0 (Y, U, V separate planes)
    Yuv420p,
    /// Semi-planar NV12 (Y plane + interleaved UV plane) - 8-bit SDR
    #[allow(dead_code)] // Used with nvdec feature
    Nv12,
    /// Semi-planar P010 (Y plane R16 + interleaved UV plane RG16) - 10-bit HDR
    #[allow(dead_code)] // Used with nvdec feature
    P010,
}

/// A decoded video frame - can be CPU or GPU backed
#[derive(Debug)]
pub enum VideoFrame {
    /// Software-decoded frame in CPU memory
    Cpu(CpuFrame),
    /// Hardware-decoded frame (NVDEC), data staged for GPU upload
    #[allow(dead_code)] // Used with nvdec feature
    Gpu(GpuFrame),
}

impl VideoFrame {
    pub fn pts(&self) -> f64 {
        match self {
            VideoFrame::Cpu(f) => f.pts,
            VideoFrame::Gpu(f) => f.pts,
        }
    }

    #[allow(dead_code)]
    pub fn width(&self) -> u32 {
        match self {
            VideoFrame::Cpu(f) => f.width,
            VideoFrame::Gpu(f) => f.width,
        }
    }

    #[allow(dead_code)]
    pub fn height(&self) -> u32 {
        match self {
            VideoFrame::Cpu(f) => f.height,
            VideoFrame::Gpu(f) => f.height,
        }
    }

    #[allow(dead_code)]
    pub fn format(&self) -> PixelFormat {
        match self {
            VideoFrame::Cpu(f) => f.format,
            VideoFrame::Gpu(f) => f.format,
        }
    }

    /// Check if this is a GPU-backed frame
    #[allow(dead_code)] // Used with nvdec feature
    pub fn is_gpu(&self) -> bool {
        matches!(self, VideoFrame::Gpu(_))
    }
}

/// CPU-backed frame (software decode)
#[derive(Debug)]
pub struct CpuFrame {
    /// Y (luma) plane data
    pub y_data: Vec<u8>,
    /// U (chroma blue) plane data
    pub u_data: Vec<u8>,
    /// V (chroma red) plane data
    pub v_data: Vec<u8>,
    /// Y plane stride (bytes per row)
    pub y_stride: usize,
    /// U plane stride
    pub u_stride: usize,
    /// V plane stride
    pub v_stride: usize,
    /// Frame width in pixels
    pub width: u32,
    /// Frame height in pixels
    pub height: u32,
    /// Presentation timestamp in seconds
    pub pts: f64,
    /// Pixel format
    #[allow(dead_code)] // Available for format detection
    pub format: PixelFormat,
}

impl CpuFrame {
    /// Create a new CPU frame with the given dimensions
    #[allow(dead_code)]
    pub fn new(width: u32, height: u32, format: PixelFormat, pts: f64) -> Self {
        let y_size = (width * height) as usize;
        let uv_size = y_size / 4; // 4:2:0 subsampling

        Self {
            y_data: vec![0u8; y_size],
            u_data: vec![0u8; uv_size],
            v_data: vec![0u8; uv_size],
            y_stride: width as usize,
            u_stride: (width / 2) as usize,
            v_stride: (width / 2) as usize,
            width,
            height,
            pts,
            format,
        }
    }
}
