//! Video decoding and frame management.

pub mod buffer;
pub mod decoder;
pub mod frame;
pub mod gpu_frame;
#[cfg(feature = "nvdec")]
pub mod nvdec;

pub use buffer::FrameBuffer;
pub use decoder::{SoftwareDecoder, VideoDecoder, VideoInfo};
pub use frame::VideoFrame;
#[allow(unused_imports)]
pub use gpu_frame::{GpuFrame, GpuFrameData, SurfacePool};

#[cfg(feature = "nvdec")]
#[allow(unused_imports)]
pub use nvdec::{try_create_nvdec_decoder, NvdecDecoder};

use crate::render::GpuResources;

/// Create a video decoder with automatic hardware/software fallback.
///
/// Tries NVDEC first if available, falls back to software decode.
/// The `gpu_resources` parameter enables zero-copy hardware decoding when available.
pub fn create_decoder(
    stream: &ffmpeg_next::Stream,
    gpu_resources: Option<GpuResources>,
) -> anyhow::Result<Box<dyn VideoDecoder>> {
    // Try hardware decoder first
    #[cfg(feature = "nvdec")]
    {
        if let Some(decoder) = try_create_nvdec_decoder(stream, gpu_resources) {
            return Ok(decoder);
        }
    }

    #[cfg(not(feature = "nvdec"))]
    let _ = gpu_resources; // Suppress unused warning

    // Fallback to software decoder
    log::info!("Using software decoder");
    Ok(Box::new(SoftwareDecoder::new(stream)?))
}
