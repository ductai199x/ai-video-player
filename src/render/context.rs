//! wgpu rendering context setup.

use std::sync::Arc;

use anyhow::Result;
use winit::window::Window;

/// wgpu rendering context.
pub struct RenderContext {
    pub surface: wgpu::Surface<'static>,
    pub adapter: Arc<wgpu::Adapter>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub config: wgpu::SurfaceConfiguration,
    pub size: winit::dpi::PhysicalSize<u32>,
}

/// Shareable wgpu resources for hardware decoding.
#[derive(Clone)]
#[allow(dead_code)]
pub struct GpuResources {
    pub adapter: Arc<wgpu::Adapter>,
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
}

impl RenderContext {
    /// Create a new render context for the given window.
    pub async fn new(window: Arc<Window>) -> Result<Self> {
        let size = window.inner_size();

        // Create wgpu instance with support for non-compliant adapters (needed for WSL2 dzn)
        let mut flags = wgpu::InstanceFlags::from_build_config().with_env();
        flags.insert(wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags,
            ..Default::default()
        });

        // Create surface
        let surface = instance.create_surface(window)?;

        // Get adapter
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await?;

        log::info!("GPU adapter: {:?}", adapter.get_info());

        // Wrap adapter in Arc
        let adapter = Arc::new(adapter);

        // Request features needed for HDR10/P010 (10-bit) video and CUDA interop
        let mut required_features = wgpu::Features::empty();

        // Check if 16-bit texture formats are supported (needed for 10-bit video)
        let adapter_features = adapter.features();
        if adapter_features.contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) {
            required_features |= wgpu::Features::TEXTURE_FORMAT_16BIT_NORM;
            log::info!("16-bit texture formats enabled (HDR10/P010 support)");
        } else {
            log::warn!("16-bit texture formats not available - HDR10/P010 video will fall back to 8-bit");
        }

        // Request Vulkan external memory extension for CUDA-Vulkan zero-copy interop
        //
        // Platform differences:
        // - Windows: Requires explicit feature request (VULKAN_EXTERNAL_MEMORY_WIN32)
        // - Linux: wgpu-hal automatically enables VK_KHR_external_memory_fd if adapter supports it
        #[cfg(windows)]
        {
            if adapter_features.contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32) {
                required_features |= wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32;
                log::info!("Vulkan external memory (Win32) enabled for CUDA zero-copy");
            } else {
                log::info!("Vulkan external memory (Win32) not available - CUDA zero-copy will use staging");
            }
        }

        #[cfg(unix)]
        {
            // On Linux/Unix, wgpu-hal automatically enables VK_KHR_external_memory_fd
            // if the adapter supports it. No feature flag needed - just log for debugging.
            log::info!("Linux: VK_KHR_external_memory_fd will be auto-enabled if adapter supports it");
        }

        // Create device and queue
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Video Player Device"),
                required_features,
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::default(),
                ..Default::default()
            })
            .await?;

        // Wrap in Arc for sharing
        let device = Arc::new(device);
        let queue = Arc::new(queue);

        // Configure surface
        // IMPORTANT: Use non-sRGB format for video playback.
        // Video YUV→RGB conversion produces gamma-encoded values.
        // Using sRGB format would apply gamma AGAIN, causing washed out colors.
        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| !f.is_srgb())  // Prefer non-sRGB for video
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        log::info!("Surface format: {:?}", surface_format);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        Ok(Self {
            surface,
            adapter,
            device,
            queue,
            config,
            size,
        })
    }

    /// Get shareable GPU resources for hardware decoding.
    pub fn gpu_resources(&self) -> GpuResources {
        GpuResources {
            adapter: self.adapter.clone(),
            device: self.device.clone(),
            queue: self.queue.clone(),
        }
    }

    /// Resize the render context.
    pub fn resize(&mut self, new_size: winit::dpi::PhysicalSize<u32>) {
        if new_size.width > 0 && new_size.height > 0 {
            self.size = new_size;
            self.config.width = new_size.width;
            self.config.height = new_size.height;
            self.surface.configure(&self.device, &self.config);
        }
    }

    /// Get the surface texture format.
    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }
}
