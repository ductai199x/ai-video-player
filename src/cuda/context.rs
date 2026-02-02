//! CUDA context initialization and device management.

#![allow(dead_code)] // CUDA module is stub implementation for now

use anyhow::{anyhow, Result};
use cudarc::driver::CudaDevice;
use std::sync::Arc;

/// CUDA context wrapper with device matching for Vulkan interop.
pub struct CudaContext {
    device: Arc<CudaDevice>,
    device_ordinal: usize,
}

impl CudaContext {
    /// Initialize CUDA and create a context on the specified device (or device 0).
    ///
    /// For CUDA-Vulkan interop to work, both must use the same physical GPU.
    /// Pass `vulkan_device_uuid` to find the matching CUDA device.
    pub fn new(_vulkan_device_uuid: Option<[u8; 16]>) -> Result<Self> {
        // Get device count
        let device_count = CudaDevice::count()
            .map_err(|e| anyhow!("Failed to get CUDA device count: {:?}", e))?;

        if device_count == 0 {
            return Err(anyhow!("No CUDA devices found"));
        }

        log::info!("Found {} CUDA device(s)", device_count);

        // For now, just use device 0
        // TODO: Match device UUID with Vulkan for multi-GPU systems
        let device_ordinal = 0;

        let device = CudaDevice::new(device_ordinal)
            .map_err(|e| anyhow!("Failed to create CUDA device: {:?}", e))?;

        log::info!("Created CUDA context on device {}", device_ordinal);

        Ok(Self {
            device,
            device_ordinal,
        })
    }

    /// Get the CUDA device.
    pub fn device(&self) -> &Arc<CudaDevice> {
        &self.device
    }

    /// Get the device ordinal.
    pub fn device_ordinal(&self) -> usize {
        self.device_ordinal
    }

    /// Synchronize the device (wait for all operations to complete).
    pub fn synchronize(&self) -> Result<()> {
        self.device
            .synchronize()
            .map_err(|e| anyhow!("CUDA sync failed: {:?}", e))
    }

    /// Check if NVDEC is available on this device.
    pub fn has_nvdec(&self) -> bool {
        // NVDEC is available on most NVIDIA GPUs from Kepler onwards
        // We could check specific capabilities, but for now assume it's available
        // if CUDA works. The actual decoder creation will fail if not supported.
        true
    }
}

/// Check if CUDA is available without fully initializing.
pub fn is_cuda_available() -> bool {
    match CudaDevice::count() {
        Ok(count) => {
            log::debug!("CUDA device count: {}", count);
            count > 0
        }
        Err(e) => {
            log::debug!("CUDA not available: {:?}", e);
            false
        }
    }
}
