//! CUDA support for hardware-accelerated video decoding.
//!
//! This module provides CUDA context management and CUDA-Vulkan interop
//! for zero-copy rendering of hardware-decoded video frames.
//!
//! # Architecture
//!
//! For true zero-copy rendering:
//! 1. `wgpu_interop` - Creates wgpu textures backed by CUDA memory
//! 2. `interop` - Low-level Vulkan-CUDA memory sharing
//! 3. `context` - CUDA device management

pub mod context;
pub mod interop;
pub mod wgpu_interop;

#[allow(unused_imports)]
pub use context::is_cuda_available;
#[allow(unused_imports)]
pub use context::CudaContext;
#[allow(unused_imports)]
pub use interop::{CudaSurface, CudaSurfacePool, InteropContext, SharedSurface, SharedSurfacePool};
#[allow(unused_imports)]
pub use wgpu_interop::{
    copy_frame_to_shared_surface, is_zero_copy_available,
    HwDecodeSurface, HwDecodeSurfacePool, ZeroCopySharedPool, ZeroCopySharedSurface,
    ZeroCopySurface, ZeroCopySurfacePool,
};
