//! GPU rendering with wgpu.

pub mod context;
pub mod video;

pub use context::{GpuResources, RenderContext};
pub use video::VideoRenderer;
