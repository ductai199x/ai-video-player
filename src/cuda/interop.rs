//! CUDA-Vulkan interop for zero-copy frame sharing.
//!
//! This module provides true zero-copy memory sharing between CUDA (NVDEC decoding)
//! and Vulkan (wgpu rendering). Decoded frames stay in GPU memory throughout.
//!
//! Platform-specific implementation:
//! - Linux: VK_KHR_external_memory_fd + CUDA opaque fd
//! - Windows: VK_KHR_external_memory_win32 + CUDA opaque win32 handle
//!
//! This eliminates the GPU→CPU→GPU copy that would otherwise be required.

use std::ffi::CStr;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use ash::vk;
use cudarc::driver::CudaDevice;

#[cfg(unix)]
use std::os::fd::{FromRawFd, IntoRawFd, OwnedFd};

#[cfg(windows)]
use std::os::windows::io::{OwnedHandle, FromRawHandle, IntoRawHandle};

// Raw CUDA types for external memory (not exposed by cudarc)
#[allow(dead_code)]
pub mod cuda_ffi {
    use std::ffi::c_void;

    pub type CUexternalMemory = *mut c_void;
    pub type CUdeviceptr = u64;
    pub type CUstream = *mut c_void;

    #[repr(u32)]
    #[allow(non_camel_case_types)]
    pub enum CUexternalMemoryHandleType {
        CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD = 1,
        CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32 = 2,
        CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT = 3,
    }

    #[repr(C)]
    #[allow(non_camel_case_types)]
    pub struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
        pub type_: CUexternalMemoryHandleType,
        pub handle: CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle,
        pub size: u64,
        pub flags: u32,
        pub reserved: [u32; 16],
    }

    impl Default for CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
        fn default() -> Self {
            Self {
                type_: CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
                handle: CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle { fd: 0 },
                size: 0,
                flags: 0,
                reserved: [0; 16],
            }
        }
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    #[allow(non_camel_case_types, non_snake_case)]
    pub union CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle {
        pub fd: i32,
        pub win32: CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle_win32,
        pub nvSciBufObject: *mut c_void,
    }

    #[repr(C)]
    #[derive(Copy, Clone)]
    #[allow(non_camel_case_types)]
    pub struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle_win32 {
        pub handle: *mut c_void,
        pub name: *const c_void,
    }

    impl Default for CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle_win32 {
        fn default() -> Self {
            Self {
                handle: std::ptr::null_mut(),
                name: std::ptr::null(),
            }
        }
    }

    #[repr(C)]
    #[allow(non_camel_case_types)]
    pub struct CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
        pub offset: u64,
        pub size: u64,
        pub flags: u32,
        pub reserved: [u32; 16],
    }

    impl Default for CUDA_EXTERNAL_MEMORY_BUFFER_DESC {
        fn default() -> Self {
            Self {
                offset: 0,
                size: 0,
                flags: 0,
                reserved: [0; 16],
            }
        }
    }

    /// CUDA mipmapped array handle
    pub type CUmipmappedArray = *mut c_void;

    /// CUDA array handle
    pub type CUarray = *mut c_void;

    /// Descriptor for mapping external memory to a mipmapped array.
    /// This is the preferred way to map Vulkan images for CUDA interop.
    #[repr(C)]
    #[allow(non_camel_case_types, non_snake_case)]
    pub struct CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC {
        /// Offset into the memory object
        pub offset: u64,
        /// Format descriptor
        pub arrayDesc: CUDA_ARRAY3D_DESCRIPTOR,
        /// Number of mipmap levels
        pub numLevels: u32,
        pub reserved: [u32; 16],
    }

    /// CUDA array format
    #[repr(u32)]
    #[allow(non_camel_case_types)]
    pub enum CUarray_format {
        CU_AD_FORMAT_UNSIGNED_INT8 = 0x01,
        CU_AD_FORMAT_UNSIGNED_INT16 = 0x02,
        CU_AD_FORMAT_UNSIGNED_INT32 = 0x03,
        CU_AD_FORMAT_SIGNED_INT8 = 0x08,
        CU_AD_FORMAT_SIGNED_INT16 = 0x09,
        CU_AD_FORMAT_SIGNED_INT32 = 0x0a,
        CU_AD_FORMAT_HALF = 0x10,
        CU_AD_FORMAT_FLOAT = 0x20,
    }

    /// 3D array descriptor for CUDA arrays
    #[repr(C)]
    #[allow(non_camel_case_types, non_snake_case)]
    pub struct CUDA_ARRAY3D_DESCRIPTOR {
        /// Width in elements
        pub Width: usize,
        /// Height in elements
        pub Height: usize,
        /// Depth (use 0 for 2D)
        pub Depth: usize,
        /// Array format
        pub Format: CUarray_format,
        /// Number of channels (1, 2, or 4)
        pub NumChannels: u32,
        /// Flags (e.g., CUDA_ARRAY3D_SURFACE_LDST)
        pub Flags: u32,
    }

    impl Default for CUDA_ARRAY3D_DESCRIPTOR {
        fn default() -> Self {
            Self {
                Width: 0,
                Height: 0,
                Depth: 0,
                Format: CUarray_format::CU_AD_FORMAT_UNSIGNED_INT8,
                NumChannels: 1,
                Flags: 0,
            }
        }
    }

    impl Default for CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC {
        fn default() -> Self {
            Self {
                offset: 0,
                arrayDesc: CUDA_ARRAY3D_DESCRIPTOR::default(),
                numLevels: 1,
                reserved: [0; 16],
            }
        }
    }

    /// Memory copy type for CUDA_MEMCPY2D
    #[repr(u32)]
    #[allow(non_camel_case_types)]
    #[derive(Copy, Clone, Debug)]
    pub enum CUmemorytype {
        CU_MEMORYTYPE_HOST = 1,
        CU_MEMORYTYPE_DEVICE = 2,
        CU_MEMORYTYPE_ARRAY = 3,
        CU_MEMORYTYPE_UNIFIED = 4,
    }

    /// 2D memory copy descriptor for GPU-to-GPU copies.
    #[repr(C)]
    #[allow(non_camel_case_types, non_snake_case)]
    #[derive(Copy, Clone)]
    pub struct CUDA_MEMCPY2D {
        /// Source X offset in bytes
        pub srcXInBytes: usize,
        /// Source Y offset (rows)
        pub srcY: usize,
        /// Source memory type
        pub srcMemoryType: CUmemorytype,
        /// Source host pointer (if srcMemoryType is HOST)
        pub srcHost: *const c_void,
        /// Source device pointer (if srcMemoryType is DEVICE)
        pub srcDevice: CUdeviceptr,
        /// Source CUDA array (if srcMemoryType is ARRAY)
        pub srcArray: *mut c_void,
        /// Source pitch (bytes between rows)
        pub srcPitch: usize,
        /// Destination X offset in bytes
        pub dstXInBytes: usize,
        /// Destination Y offset (rows)
        pub dstY: usize,
        /// Destination memory type
        pub dstMemoryType: CUmemorytype,
        /// Destination host pointer (if dstMemoryType is HOST)
        pub dstHost: *mut c_void,
        /// Destination device pointer (if dstMemoryType is DEVICE)
        pub dstDevice: CUdeviceptr,
        /// Destination CUDA array (if dstMemoryType is ARRAY)
        pub dstArray: *mut c_void,
        /// Destination pitch (bytes between rows)
        pub dstPitch: usize,
        /// Width of 2D transfer in bytes
        pub WidthInBytes: usize,
        /// Height of 2D transfer (rows)
        pub Height: usize,
    }

    impl Default for CUDA_MEMCPY2D {
        fn default() -> Self {
            Self {
                srcXInBytes: 0,
                srcY: 0,
                srcMemoryType: CUmemorytype::CU_MEMORYTYPE_DEVICE,
                srcHost: std::ptr::null(),
                srcDevice: 0,
                srcArray: std::ptr::null_mut(),
                srcPitch: 0,
                dstXInBytes: 0,
                dstY: 0,
                dstMemoryType: CUmemorytype::CU_MEMORYTYPE_DEVICE,
                dstHost: std::ptr::null_mut(),
                dstDevice: 0,
                dstArray: std::ptr::null_mut(),
                dstPitch: 0,
                WidthInBytes: 0,
                Height: 0,
            }
        }
    }

    /// CUDA context handle
    pub type CUcontext = *mut c_void;

    /// 3D peer memory copy descriptor for cross-context GPU-to-GPU copies.
    /// This is the key struct for efficient cross-context 2D copies.
    #[repr(C)]
    #[allow(non_camel_case_types, non_snake_case)]
    #[derive(Copy, Clone)]
    pub struct CUDA_MEMCPY3D_PEER {
        /// Source X offset in bytes
        pub srcXInBytes: usize,
        /// Source Y offset (rows)
        pub srcY: usize,
        /// Source Z offset (for 3D, use 0 for 2D)
        pub srcZ: usize,
        /// Source LOD (use 0)
        pub srcLOD: usize,
        /// Source memory type
        pub srcMemoryType: CUmemorytype,
        /// Source host pointer (if srcMemoryType is HOST)
        pub srcHost: *const c_void,
        /// Source device pointer (if srcMemoryType is DEVICE)
        pub srcDevice: CUdeviceptr,
        /// Source CUDA array (if srcMemoryType is ARRAY)
        pub srcArray: *mut c_void,
        /// Source context (REQUIRED for peer copy)
        pub srcContext: CUcontext,
        /// Source pitch (bytes between rows)
        pub srcPitch: usize,
        /// Source height (for 3D, use 0 for 2D)
        pub srcHeight: usize,

        /// Destination X offset in bytes
        pub dstXInBytes: usize,
        /// Destination Y offset (rows)
        pub dstY: usize,
        /// Destination Z offset (for 3D, use 0 for 2D)
        pub dstZ: usize,
        /// Destination LOD (use 0)
        pub dstLOD: usize,
        /// Destination memory type
        pub dstMemoryType: CUmemorytype,
        /// Destination host pointer (if dstMemoryType is HOST)
        pub dstHost: *mut c_void,
        /// Destination device pointer (if dstMemoryType is DEVICE)
        pub dstDevice: CUdeviceptr,
        /// Destination CUDA array (if dstMemoryType is ARRAY)
        pub dstArray: *mut c_void,
        /// Destination context (REQUIRED for peer copy)
        pub dstContext: CUcontext,
        /// Destination pitch (bytes between rows)
        pub dstPitch: usize,
        /// Destination height (for 3D, use 0 for 2D)
        pub dstHeight: usize,

        /// Width of transfer in bytes
        pub WidthInBytes: usize,
        /// Height of transfer (rows)
        pub Height: usize,
        /// Depth of transfer (for 3D, use 1 for 2D)
        pub Depth: usize,
    }

    impl Default for CUDA_MEMCPY3D_PEER {
        fn default() -> Self {
            Self {
                srcXInBytes: 0,
                srcY: 0,
                srcZ: 0,
                srcLOD: 0,
                srcMemoryType: CUmemorytype::CU_MEMORYTYPE_DEVICE,
                srcHost: std::ptr::null(),
                srcDevice: 0,
                srcArray: std::ptr::null_mut(),
                srcContext: std::ptr::null_mut(),
                srcPitch: 0,
                srcHeight: 0,
                dstXInBytes: 0,
                dstY: 0,
                dstZ: 0,
                dstLOD: 0,
                dstMemoryType: CUmemorytype::CU_MEMORYTYPE_DEVICE,
                dstHost: std::ptr::null_mut(),
                dstDevice: 0,
                dstArray: std::ptr::null_mut(),
                dstContext: std::ptr::null_mut(),
                dstPitch: 0,
                dstHeight: 0,
                WidthInBytes: 0,
                Height: 0,
                Depth: 1, // 2D copy
            }
        }
    }

    #[link(name = "cuda")]
    extern "C" {
        pub fn cuImportExternalMemory(
            extMem_out: *mut CUexternalMemory,
            memHandleDesc: *const CUDA_EXTERNAL_MEMORY_HANDLE_DESC,
        ) -> u32;

        pub fn cuExternalMemoryGetMappedBuffer(
            devPtr: *mut CUdeviceptr,
            extMem: CUexternalMemory,
            bufferDesc: *const CUDA_EXTERNAL_MEMORY_BUFFER_DESC,
        ) -> u32;

        /// Map external memory to a CUDA mipmapped array.
        /// This is the preferred method for Vulkan image interop.
        pub fn cuExternalMemoryGetMappedMipmappedArray(
            mipmap: *mut CUmipmappedArray,
            extMem: CUexternalMemory,
            mipmapDesc: *const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC,
        ) -> u32;

        /// Get a level of a mipmapped array as a CUDA array.
        pub fn cuMipmappedArrayGetLevel(
            pLevelArray: *mut CUarray,
            hMipmappedArray: CUmipmappedArray,
            level: u32,
        ) -> u32;

        /// Destroy a mipmapped array.
        pub fn cuMipmappedArrayDestroy(hMipmappedArray: CUmipmappedArray) -> u32;

        pub fn cuDestroyExternalMemory(extMem: CUexternalMemory) -> u32;

        /// Perform 2D memory copy asynchronously.
        pub fn cuMemcpy2DAsync(pCopy: *const CUDA_MEMCPY2D, hStream: CUstream) -> u32;

        /// Perform synchronous 2D memory copy.
        pub fn cuMemcpy2D(pCopy: *const CUDA_MEMCPY2D) -> u32;

        /// Simple device-to-device memory copy.
        pub fn cuMemcpyDtoD(dstDevice: CUdeviceptr, srcDevice: CUdeviceptr, ByteCount: usize) -> u32;

        /// Copy memory between different CUDA contexts (peer-to-peer, linear).
        /// This is needed when source and destination are in different contexts.
        pub fn cuMemcpyPeerAsync(
            dstDevice: CUdeviceptr,
            dstContext: CUcontext,
            srcDevice: CUdeviceptr,
            srcContext: CUcontext,
            ByteCount: usize,
            hStream: CUstream,
        ) -> u32;

        /// 3D peer memory copy - supports 2D copies with explicit contexts.
        /// This is the most efficient way to do cross-context 2D copies.
        pub fn cuMemcpy3DPeerAsync(
            pCopy: *const CUDA_MEMCPY3D_PEER,
            hStream: CUstream,
        ) -> u32;

        /// Get pointer attribute (e.g., which context owns a pointer).
        /// attribute: 1 = CU_POINTER_ATTRIBUTE_CONTEXT
        pub fn cuPointerGetAttribute(data: *mut c_void, attribute: u32, ptr: CUdeviceptr) -> u32;

        /// Synchronize the current context (wait for all operations to complete).
        pub fn cuCtxSynchronize() -> u32;

        /// Push a context onto the current thread's context stack.
        pub fn cuCtxPushCurrent(ctx: CUcontext) -> u32;

        /// Pop context from the current thread's context stack.
        pub fn cuCtxPopCurrent(pctx: *mut CUcontext) -> u32;

        /// Get the current context.
        pub fn cuCtxGetCurrent(pctx: *mut CUcontext) -> u32;

        /// Set the current context.
        pub fn cuCtxSetCurrent(ctx: CUcontext) -> u32;

        /// Get the context from a CUDA device (created by cudarc).
        pub fn cuDevicePrimaryCtxRetain(pctx: *mut CUcontext, dev: i32) -> u32;

        /// Release the primary context.
        pub fn cuDevicePrimaryCtxRelease(dev: i32) -> u32;

        /// Reset the primary context (destroys all allocations and resets state).
        pub fn cuDevicePrimaryCtxReset(dev: i32) -> u32;

        /// Allocate device memory.
        pub fn cuMemAlloc(dptr: *mut CUdeviceptr, bytesize: usize) -> u32;

        /// Free device memory.
        pub fn cuMemFree(dptr: CUdeviceptr) -> u32;

        /// Initialize the CUDA driver API.
        pub fn cuInit(flags: u32) -> u32;

        /// Copy from device to host memory (for debugging/verification).
        pub fn cuMemcpyDtoH(dstHost: *mut std::ffi::c_void, srcDevice: CUdeviceptr, ByteCount: usize) -> u32;

        /// Set 8-bit value on 2D memory region (for testing/debugging).
        /// dstDevice: destination device pointer
        /// dstPitch: pitch of destination memory (bytes per row including padding)
        /// uc: value to set (0-255)
        /// Width: width of 2D region in bytes
        /// Height: height of 2D region (rows)
        pub fn cuMemsetD2D8(
            dstDevice: CUdeviceptr,
            dstPitch: usize,
            uc: u8,
            Width: usize,
            Height: usize,
        ) -> u32;
    }
}

/// A surface shared between CUDA and Vulkan.
///
/// Memory is allocated by Vulkan with external memory capability,
/// then imported into CUDA. Both sides reference the same physical memory.
#[allow(dead_code)]
pub struct SharedSurface {
    /// Surface ID for pool management
    pub id: u32,
    /// Width in pixels
    pub width: u32,
    /// Height in pixels
    pub height: u32,
    /// CUDA device pointer for Y plane
    pub cuda_y_ptr: u64,
    /// CUDA device pointer for UV plane
    pub cuda_uv_ptr: u64,
    /// Y plane size in bytes
    pub y_size: usize,
    /// UV plane size in bytes
    pub uv_size: usize,
    /// Y plane stride (bytes per row)
    pub y_stride: usize,
    /// UV plane stride (bytes per row)
    pub uv_stride: usize,
    /// Vulkan Y image
    vk_y_image: vk::Image,
    /// Vulkan UV image
    vk_uv_image: vk::Image,
    /// Vulkan Y memory
    vk_y_memory: vk::DeviceMemory,
    /// Vulkan UV memory
    vk_uv_memory: vk::DeviceMemory,
    /// CUDA external memory handle for Y
    cuda_y_ext_mem: cuda_ffi::CUexternalMemory,
    /// CUDA external memory handle for UV
    cuda_uv_ext_mem: cuda_ffi::CUexternalMemory,
    /// Reference to Vulkan device for cleanup
    device: ash::Device,
}

impl Drop for SharedSurface {
    fn drop(&mut self) {
        unsafe {
            // Destroy CUDA external memory
            if !self.cuda_y_ext_mem.is_null() {
                cuda_ffi::cuDestroyExternalMemory(self.cuda_y_ext_mem);
            }
            if !self.cuda_uv_ext_mem.is_null() {
                cuda_ffi::cuDestroyExternalMemory(self.cuda_uv_ext_mem);
            }

            // Destroy Vulkan resources
            self.device.destroy_image(self.vk_y_image, None);
            self.device.destroy_image(self.vk_uv_image, None);
            self.device.free_memory(self.vk_y_memory, None);
            self.device.free_memory(self.vk_uv_memory, None);
        }
    }
}

unsafe impl Send for SharedSurface {}
unsafe impl Sync for SharedSurface {}

/// Platform-specific external memory handle type
#[cfg(unix)]
type ExternalMemoryHandle = OwnedFd;

#[cfg(windows)]
type ExternalMemoryHandle = OwnedHandle;

/// CUDA-Vulkan interop context.
///
/// Manages the Vulkan instance/device created via ash for interop,
/// coordinated with wgpu's Vulkan backend.
#[allow(dead_code)]
pub struct InteropContext {
    /// Vulkan instance
    instance: ash::Instance,
    /// Vulkan physical device (must match wgpu's device)
    physical_device: vk::PhysicalDevice,
    /// Vulkan logical device
    device: ash::Device,
    /// External memory extension functions (platform-specific)
    #[cfg(unix)]
    external_memory_ext: ash::khr::external_memory_fd::Device,
    #[cfg(windows)]
    external_memory_ext: ash::khr::external_memory_win32::Device,
    /// CUDA device
    cuda_device: Arc<CudaDevice>,
    /// Memory type index for external memory
    external_memory_type_index: u32,
    /// Keep entry alive
    _entry: ash::Entry,
}

#[allow(dead_code)]
impl InteropContext {
    /// Create a new interop context that matches wgpu's adapter.
    ///
    /// This creates a Vulkan device that can share memory with CUDA,
    /// matching the same physical device that wgpu is using.
    pub fn new_with_wgpu_adapter(
        cuda_device: Arc<CudaDevice>,
        wgpu_adapter: &wgpu::Adapter,
    ) -> Result<Self> {
        let wgpu_info = wgpu_adapter.get_info();
        log::info!(
            "Creating interop context matching wgpu adapter: {} (vendor: 0x{:x})",
            wgpu_info.name,
            wgpu_info.vendor
        );

        // Must be Vulkan backend
        if wgpu_info.backend != wgpu::Backend::Vulkan {
            return Err(anyhow!(
                "Zero-copy interop requires Vulkan backend, got {:?}",
                wgpu_info.backend
            ));
        }

        // Check for WSL2's Dozen layer (Vulkan-on-D3D12)
        if wgpu_info.name.contains("Direct3D12")
            || wgpu_info.driver.contains("Dozen")
            || wgpu_info.driver.contains("dzn")
        {
            return Err(anyhow!(
                "WSL2 Vulkan-on-D3D12 detected - true zero-copy not available"
            ));
        }

        // Must be NVIDIA (vendor 0x10de)
        if wgpu_info.vendor != 0x10de {
            return Err(anyhow!(
                "Zero-copy interop requires NVIDIA GPU, got vendor 0x{:x}",
                wgpu_info.vendor
            ));
        }

        unsafe {
            // Load Vulkan
            let entry = ash::Entry::load()
                .map_err(|e| anyhow!("Failed to load Vulkan: {:?}", e))?;

            // Create instance with external memory extensions
            let app_name = CStr::from_bytes_with_nul_unchecked(b"video-player\0");
            let engine_name = CStr::from_bytes_with_nul_unchecked(b"video-player\0");

            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .application_version(vk::make_api_version(0, 1, 0, 0))
                .engine_name(engine_name)
                .engine_version(vk::make_api_version(0, 1, 0, 0))
                .api_version(vk::make_api_version(0, 1, 1, 0));

            let instance_extensions = [
                ash::khr::external_memory_capabilities::NAME.as_ptr(),
                ash::khr::get_physical_device_properties2::NAME.as_ptr(),
            ];

            let create_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(&instance_extensions);

            let instance = entry
                .create_instance(&create_info, None)
                .map_err(|e| anyhow!("Failed to create Vulkan instance: {:?}", e))?;

            // Find the SAME physical device wgpu is using (match by name)
            let physical_devices = instance
                .enumerate_physical_devices()
                .map_err(|e| anyhow!("Failed to enumerate physical devices: {:?}", e))?;

            if physical_devices.is_empty() {
                instance.destroy_instance(None);
                return Err(anyhow!("No Vulkan physical devices found"));
            }

            let physical_device = physical_devices
                .iter()
                .find(|&&pd| {
                    let props = instance.get_physical_device_properties(pd);
                    let device_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
                    // Match by device name (wgpu's adapter name should match Vulkan device name)
                    device_name.contains(&wgpu_info.name) || wgpu_info.name.contains(device_name.as_ref())
                })
                .copied()
                .ok_or_else(|| {
                    instance.destroy_instance(None);
                    anyhow!(
                        "Could not find Vulkan device matching wgpu adapter '{}'",
                        wgpu_info.name
                    )
                })?;

            let props = instance.get_physical_device_properties(physical_device);
            let device_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            log::info!(
                "CUDA-Vulkan interop matched device: {} (wgpu: {})",
                device_name,
                wgpu_info.name
            );

            // Find queue family with graphics support
            let queue_families =
                instance.get_physical_device_queue_family_properties(physical_device);
            let queue_family_index = queue_families
                .iter()
                .position(|qf| qf.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or_else(|| anyhow!("No graphics queue family found"))? as u32;

            // Device extensions for external memory (platform-specific)
            #[cfg(unix)]
            let device_extensions = [
                ash::khr::external_memory::NAME.as_ptr(),
                ash::khr::external_memory_fd::NAME.as_ptr(),
            ];

            #[cfg(windows)]
            let device_extensions = [
                ash::khr::external_memory::NAME.as_ptr(),
                ash::khr::external_memory_win32::NAME.as_ptr(),
            ];

            let queue_priorities = [1.0f32];
            let queue_create_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&queue_priorities);

            let device_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_create_info))
                .enabled_extension_names(&device_extensions);

            let device = instance
                .create_device(physical_device, &device_create_info, None)
                .map_err(|e| anyhow!("Failed to create Vulkan device: {:?}", e))?;

            // Load external memory extension (platform-specific)
            #[cfg(unix)]
            let external_memory_ext =
                ash::khr::external_memory_fd::Device::new(&instance, &device);

            #[cfg(windows)]
            let external_memory_ext =
                ash::khr::external_memory_win32::Device::new(&instance, &device);

            // Find memory type that supports external memory
            let mem_props = instance.get_physical_device_memory_properties(physical_device);
            let external_memory_type_index = Self::find_external_memory_type(&mem_props)?;

            log::info!(
                "CUDA-Vulkan interop context created with wgpu adapter matching, memory type index: {}",
                external_memory_type_index
            );

            Ok(Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                external_memory_ext,
                cuda_device,
                external_memory_type_index,
            })
        }
    }

    /// Create a new interop context.
    ///
    /// This creates a Vulkan device that can share memory with CUDA.
    pub fn new(cuda_device: Arc<CudaDevice>) -> Result<Self> {
        unsafe {
            // Load Vulkan
            let entry = ash::Entry::load()
                .map_err(|e| anyhow!("Failed to load Vulkan: {:?}", e))?;

            // Create instance with external memory extensions
            let app_name = CStr::from_bytes_with_nul_unchecked(b"video-player\0");
            let engine_name = CStr::from_bytes_with_nul_unchecked(b"video-player\0");

            let app_info = vk::ApplicationInfo::default()
                .application_name(app_name)
                .application_version(vk::make_api_version(0, 1, 0, 0))
                .engine_name(engine_name)
                .engine_version(vk::make_api_version(0, 1, 0, 0))
                .api_version(vk::make_api_version(0, 1, 1, 0));

            let instance_extensions = [
                ash::khr::external_memory_capabilities::NAME.as_ptr(),
                ash::khr::get_physical_device_properties2::NAME.as_ptr(),
            ];

            let create_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(&instance_extensions);

            let instance = entry.create_instance(&create_info, None)
                .map_err(|e| anyhow!("Failed to create Vulkan instance: {:?}", e))?;

            // Find a physical device that supports external memory
            let physical_devices = instance.enumerate_physical_devices()
                .map_err(|e| anyhow!("Failed to enumerate physical devices: {:?}", e))?;

            if physical_devices.is_empty() {
                return Err(anyhow!("No Vulkan physical devices found"));
            }

            // Prefer discrete GPU (likely the NVIDIA card)
            let physical_device = physical_devices.iter()
                .find(|&&pd| {
                    let props = instance.get_physical_device_properties(pd);
                    props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU
                })
                .copied()
                .unwrap_or(physical_devices[0]);

            let props = instance.get_physical_device_properties(physical_device);
            let device_name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
            log::info!("CUDA-Vulkan interop using device: {}", device_name);

            // Find queue family with graphics support
            let queue_families = instance.get_physical_device_queue_family_properties(physical_device);
            let queue_family_index = queue_families.iter()
                .position(|qf| qf.queue_flags.contains(vk::QueueFlags::GRAPHICS))
                .ok_or_else(|| anyhow!("No graphics queue family found"))? as u32;

            // Device extensions for external memory (platform-specific)
            #[cfg(unix)]
            let device_extensions = [
                ash::khr::external_memory::NAME.as_ptr(),
                ash::khr::external_memory_fd::NAME.as_ptr(),
            ];

            #[cfg(windows)]
            let device_extensions = [
                ash::khr::external_memory::NAME.as_ptr(),
                ash::khr::external_memory_win32::NAME.as_ptr(),
            ];

            let queue_priorities = [1.0f32];
            let queue_create_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&queue_priorities);

            let device_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_create_info))
                .enabled_extension_names(&device_extensions);

            let device = instance.create_device(physical_device, &device_create_info, None)
                .map_err(|e| anyhow!("Failed to create Vulkan device: {:?}", e))?;

            // Load external memory extension (platform-specific)
            #[cfg(unix)]
            let external_memory_ext = ash::khr::external_memory_fd::Device::new(&instance, &device);

            #[cfg(windows)]
            let external_memory_ext = ash::khr::external_memory_win32::Device::new(&instance, &device);

            // Find memory type that supports external memory
            let mem_props = instance.get_physical_device_memory_properties(physical_device);
            let external_memory_type_index = Self::find_external_memory_type(&mem_props)?;

            log::info!("CUDA-Vulkan interop context created, memory type index: {}", external_memory_type_index);

            Ok(Self {
                _entry: entry,
                instance,
                physical_device,
                device,
                external_memory_ext,
                cuda_device,
                external_memory_type_index,
            })
        }
    }

    /// Find a memory type that supports external memory export.
    fn find_external_memory_type(mem_props: &vk::PhysicalDeviceMemoryProperties) -> Result<u32> {
        for i in 0..mem_props.memory_type_count {
            let mem_type = mem_props.memory_types[i as usize];
            // Need device local memory
            if mem_type.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                return Ok(i);
            }
        }
        Err(anyhow!("No suitable memory type for external memory"))
    }

    /// Create a shared surface for NV12 frames.
    ///
    /// The surface has two planes:
    /// - Y plane: width x height, R8 format
    /// - UV plane: width/2 x height/2, RG8 format (interleaved U/V)
    pub fn create_shared_surface(&self, id: u32, width: u32, height: u32) -> Result<SharedSurface> {
        unsafe {
            // Create Y plane image (R8, full resolution)
            let (vk_y_image, vk_y_memory, y_size, y_handle) = self.create_external_image(
                width,
                height,
                vk::Format::R8_UNORM,
            )?;

            // Create UV plane image (RG8, half resolution)
            let (vk_uv_image, vk_uv_memory, uv_size, uv_handle) = self.create_external_image(
                width / 2,
                height / 2,
                vk::Format::R8G8_UNORM,
            )?;

            // Import into CUDA
            let (cuda_y_ext_mem, cuda_y_ptr) = self.import_to_cuda(y_handle, y_size)?;
            let (cuda_uv_ext_mem, cuda_uv_ptr) = self.import_to_cuda(uv_handle, uv_size)?;

            log::debug!(
                "Created shared surface {}: {}x{}, Y ptr=0x{:x}, UV ptr=0x{:x}",
                id, width, height, cuda_y_ptr, cuda_uv_ptr
            );

            Ok(SharedSurface {
                id,
                width,
                height,
                cuda_y_ptr,
                cuda_uv_ptr,
                y_size,
                uv_size,
                y_stride: width as usize,      // R8 = 1 byte per pixel
                uv_stride: width as usize,     // RG8 = 2 bytes per pixel, but half width
                vk_y_image,
                vk_uv_image,
                vk_y_memory,
                vk_uv_memory,
                cuda_y_ext_mem,
                cuda_uv_ext_mem,
                device: self.device.clone(),
            })
        }
    }

    /// Create a Vulkan image with external memory and export handle.
    #[cfg(unix)]
    unsafe fn create_external_image(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<(vk::Image, vk::DeviceMemory, usize, ExternalMemoryHandle)> {
        // External memory image create info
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
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = self.device.create_image(&image_create_info, None)
            .map_err(|e| anyhow!("Failed to create image: {:?}", e))?;

        let mem_reqs = self.device.get_image_memory_requirements(image);

        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);

        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut export_info)
            .allocation_size(mem_reqs.size)
            .memory_type_index(self.external_memory_type_index);

        let memory = self.device.allocate_memory(&alloc_info, None)
            .map_err(|e| anyhow!("Failed to allocate memory: {:?}", e))?;

        self.device.bind_image_memory(image, memory, 0)
            .map_err(|e| anyhow!("Failed to bind image memory: {:?}", e))?;

        // Export as file descriptor
        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);

        let fd = self.external_memory_ext.get_memory_fd(&fd_info)
            .map_err(|e| anyhow!("Failed to export memory fd: {:?}", e))?;

        let handle = OwnedFd::from_raw_fd(fd);

        Ok((image, memory, mem_reqs.size as usize, handle))
    }

    /// Create a Vulkan image with external memory and export handle (Windows).
    #[cfg(windows)]
    unsafe fn create_external_image(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<(vk::Image, vk::DeviceMemory, usize, ExternalMemoryHandle)> {
        // External memory image create info
        let mut external_memory_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);

        let image_create_info = vk::ImageCreateInfo::default()
            .push_next(&mut external_memory_info)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);

        let image = self.device.create_image(&image_create_info, None)
            .map_err(|e| anyhow!("Failed to create image: {:?}", e))?;

        let mem_reqs = self.device.get_image_memory_requirements(image);

        let mut export_info = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);

        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut export_info)
            .allocation_size(mem_reqs.size)
            .memory_type_index(self.external_memory_type_index);

        let memory = self.device.allocate_memory(&alloc_info, None)
            .map_err(|e| anyhow!("Failed to allocate memory: {:?}", e))?;

        self.device.bind_image_memory(image, memory, 0)
            .map_err(|e| anyhow!("Failed to bind image memory: {:?}", e))?;

        // Export as Windows handle
        let handle_info = vk::MemoryGetWin32HandleInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);

        let raw_handle = self.external_memory_ext.get_memory_win32_handle(&handle_info)
            .map_err(|e| anyhow!("Failed to export memory handle: {:?}", e))?;

        let handle = OwnedHandle::from_raw_handle(raw_handle as *mut std::ffi::c_void);

        Ok((image, memory, mem_reqs.size as usize, handle))
    }

    /// Import a Vulkan handle into CUDA (Linux).
    #[cfg(unix)]
    unsafe fn import_to_cuda(
        &self,
        handle: ExternalMemoryHandle,
        size: usize,
    ) -> Result<(cuda_ffi::CUexternalMemory, u64)> {
        let ext_mem_handle_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
            type_: cuda_ffi::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
            handle: cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC_handle {
                fd: handle.into_raw_fd(),
            },
            size: size as u64,
            flags: 0,
            reserved: [0; 16],
        };

        let mut ext_mem: cuda_ffi::CUexternalMemory = std::ptr::null_mut();
        let result = cuda_ffi::cuImportExternalMemory(&mut ext_mem, &ext_mem_handle_desc);
        if result != 0 {
            return Err(anyhow!("Failed to import external memory into CUDA: error {}", result));
        }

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
            return Err(anyhow!("Failed to map external memory in CUDA: error {}", result));
        }

        Ok((ext_mem, dev_ptr))
    }

    /// Import a Vulkan handle into CUDA (Windows).
    #[cfg(windows)]
    unsafe fn import_to_cuda(
        &self,
        handle: ExternalMemoryHandle,
        size: usize,
    ) -> Result<(cuda_ffi::CUexternalMemory, u64)> {
        let ext_mem_handle_desc = cuda_ffi::CUDA_EXTERNAL_MEMORY_HANDLE_DESC {
            type_: cuda_ffi::CUexternalMemoryHandleType::CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32,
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
            return Err(anyhow!("Failed to import external memory into CUDA: error {}", result));
        }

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
            return Err(anyhow!("Failed to map external memory in CUDA: error {}", result));
        }

        Ok((ext_mem, dev_ptr))
    }

    /// Get the Vulkan device.
    pub fn vulkan_device(&self) -> &ash::Device {
        &self.device
    }

    /// Get the Vulkan physical device.
    pub fn vulkan_physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// Get the Vulkan instance.
    pub fn vulkan_instance(&self) -> &ash::Instance {
        &self.instance
    }
}

impl Drop for InteropContext {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Pool of shared CUDA-Vulkan surfaces.
#[allow(dead_code)]
pub struct SharedSurfacePool {
    /// Interop context
    context: Arc<InteropContext>,
    /// Allocated surfaces
    surfaces: Vec<SharedSurface>,
    /// Free surface IDs
    free_list: std::sync::Mutex<Vec<u32>>,
    /// Condition variable for blocking acquire
    available: std::sync::Condvar,
    /// Pool dimensions
    width: u32,
    height: u32,
}

#[allow(dead_code)]
impl SharedSurfacePool {
    /// Create a new pool of shared surfaces.
    pub fn new(
        context: Arc<InteropContext>,
        width: u32,
        height: u32,
        count: usize,
    ) -> Result<Self> {
        log::info!(
            "Creating shared surface pool: {}x{}, {} surfaces",
            width, height, count
        );

        let mut surfaces = Vec::with_capacity(count);
        let mut free_list = Vec::with_capacity(count);

        for i in 0..count {
            let surface = context.create_shared_surface(i as u32, width, height)?;
            surfaces.push(surface);
            free_list.push(i as u32);
        }

        log::info!("Created {} shared CUDA-Vulkan surfaces", count);

        Ok(Self {
            context,
            surfaces,
            free_list: std::sync::Mutex::new(free_list),
            available: std::sync::Condvar::new(),
            width,
            height,
        })
    }

    /// Acquire a surface. Blocks if none available.
    pub fn acquire(&self) -> u32 {
        let mut free = self.free_list.lock().unwrap();
        loop {
            if let Some(id) = free.pop() {
                return id;
            }
            free = self.available.wait(free).unwrap();
        }
    }

    /// Try to acquire without blocking.
    pub fn try_acquire(&self) -> Option<u32> {
        self.free_list.lock().unwrap().pop()
    }

    /// Release a surface back to the pool.
    pub fn release(&self, id: u32) {
        let mut free = self.free_list.lock().unwrap();
        if !free.contains(&id) {
            free.push(id);
        }
        self.available.notify_one();
    }

    /// Get a surface by ID.
    pub fn get_surface(&self, id: u32) -> Option<&SharedSurface> {
        self.surfaces.iter().find(|s| s.id == id)
    }

    /// Get pool dimensions.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Get the interop context.
    pub fn context(&self) -> &Arc<InteropContext> {
        &self.context
    }

    /// Get surface count.
    pub fn total_count(&self) -> usize {
        self.surfaces.len()
    }

    /// Get available surface count.
    pub fn available_count(&self) -> usize {
        self.free_list.lock().unwrap().len()
    }
}

// Keep the old stubs for backwards compatibility during transition
#[allow(dead_code)]
pub struct CudaSurface {
    pub id: u32,
    pub width: u32,
    pub height: u32,
    in_use: bool,
}

#[allow(dead_code)]
pub struct CudaSurfacePool;
