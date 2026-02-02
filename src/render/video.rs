//! Video renderer - uploads CPU/GPU frames and renders YUV/NV12 to RGB.

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::video::VideoFrame;

#[cfg(feature = "nvdec")]
use std::sync::Arc;

/// Uniform buffer for video rendering
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct VideoUniforms {
    /// Transform: scale_x, scale_y, offset_x, offset_y
    transform: [f32; 4],
}

/// Active rendering mode
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RenderMode {
    /// YUV420P planar (3 textures: Y, U, V)
    Yuv420p,
    /// NV12 semi-planar (2 textures: Y, UV interleaved) - 8-bit SDR
    Nv12,
    /// P010/HDR10 semi-planar (2 textures: Y R16, UV RG16) - 10-bit HDR
    Hdr10,
}

/// Video renderer handles YUV/NV12 to RGB conversion on the GPU.
pub struct VideoRenderer {
    // YUV420P pipeline and resources
    yuv_pipeline: wgpu::RenderPipeline,
    yuv_bind_group_layout: wgpu::BindGroupLayout,

    // NV12 pipeline and resources (8-bit SDR)
    nv12_pipeline: wgpu::RenderPipeline,
    nv12_bind_group_layout: wgpu::BindGroupLayout,

    // HDR10/P010 pipeline and resources (10-bit HDR)
    hdr10_pipeline: wgpu::RenderPipeline,
    hdr10_bind_group_layout: wgpu::BindGroupLayout,

    // Shared resources
    #[allow(dead_code)] // Kept for potential future use
    uniform_bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,

    // YUV420P textures (recreated when video dimensions change)
    y_texture: Option<wgpu::Texture>,
    u_texture: Option<wgpu::Texture>,
    v_texture: Option<wgpu::Texture>,
    yuv_bind_group: Option<wgpu::BindGroup>,

    // NV12 textures (8-bit SDR)
    nv12_y_texture: Option<wgpu::Texture>,
    nv12_uv_texture: Option<wgpu::Texture>,
    nv12_bind_group: Option<wgpu::BindGroup>,

    // HDR10/P010 textures (10-bit HDR) - uses same texture slots as NV12
    // but bind group uses hdr10_bind_group_layout for proper shader
    hdr10_bind_group: Option<wgpu::BindGroup>,

    // Uniform buffer
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,

    // Current video dimensions
    video_width: u32,
    video_height: u32,

    // Current render mode
    render_mode: RenderMode,

    // Has a valid frame been uploaded?
    has_frame: bool,

    // Keep zero-copy surfaces alive while rendering to prevent recycling.
    // GPU command buffers are asynchronous - when we submit frame N's commands,
    // frames N-1, N-2, etc. might still be executing on the GPU.
    // We keep 8 slots to ensure surfaces aren't recycled while GPU reads them.
    // See docs/BLINKING_INVESTIGATION.md for details.
    #[cfg(feature = "nvdec")]
    zero_copy_surfaces: [Option<Arc<crate::cuda::ZeroCopySharedSurface>>; 8],

    // Keep pre-allocated surfaces alive while rendering (same logic)
    #[cfg(feature = "nvdec")]
    hw_surfaces: [Option<Arc<crate::cuda::HwDecodeSurface>>; 8],
}

impl VideoRenderer {
    /// Create a new video renderer.
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Result<Self> {
        // Create sampler (shared between pipelines)
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Video Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // Uniform bind group layout (shared)
        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Video Uniform Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        // Create YUV420P pipeline
        let (yuv_pipeline, yuv_bind_group_layout) =
            Self::create_yuv_pipeline(device, surface_format, &uniform_bind_group_layout)?;

        // Create NV12 pipeline (8-bit SDR)
        let (nv12_pipeline, nv12_bind_group_layout) =
            Self::create_nv12_pipeline(device, surface_format, &uniform_bind_group_layout)?;

        // Create HDR10/P010 pipeline (10-bit HDR with tone mapping)
        let (hdr10_pipeline, hdr10_bind_group_layout) =
            Self::create_hdr10_pipeline(device, surface_format, &uniform_bind_group_layout)?;

        // Create uniform buffer with default values (no scaling)
        let uniforms = VideoUniforms {
            transform: [1.0, 1.0, 0.0, 0.0],
        };

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Video Uniform Buffer"),
            contents: bytemuck::cast_slice(&[uniforms]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Video Uniform Bind Group"),
            layout: &uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        Ok(Self {
            yuv_pipeline,
            yuv_bind_group_layout,
            nv12_pipeline,
            nv12_bind_group_layout,
            hdr10_pipeline,
            hdr10_bind_group_layout,
            uniform_bind_group_layout,
            sampler,
            y_texture: None,
            u_texture: None,
            v_texture: None,
            yuv_bind_group: None,
            nv12_y_texture: None,
            nv12_uv_texture: None,
            nv12_bind_group: None,
            hdr10_bind_group: None,
            uniform_buffer,
            uniform_bind_group,
            video_width: 0,
            video_height: 0,
            render_mode: RenderMode::Yuv420p,
            has_frame: false,
            #[cfg(feature = "nvdec")]
            zero_copy_surfaces: [None, None, None, None, None, None, None, None],
            #[cfg(feature = "nvdec")]
            hw_surfaces: [None, None, None, None, None, None, None, None],
        })
    }

    /// Create the YUV420P render pipeline.
    fn create_yuv_pipeline(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        uniform_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Result<(wgpu::RenderPipeline, wgpu::BindGroupLayout)> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("YUV Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/yuv.wgsl").into()),
        });

        // Bind group layout for YUV textures (Y, U, V, sampler)
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("YUV Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("YUV Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout, uniform_bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("YUV Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Ok((pipeline, bind_group_layout))
    }

    /// Create the NV12 render pipeline.
    fn create_nv12_pipeline(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        uniform_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Result<(wgpu::RenderPipeline, wgpu::BindGroupLayout)> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("NV12 Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/nv12.wgsl").into()),
        });

        // Bind group layout for NV12 textures (Y, UV, sampler)
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("NV12 Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("NV12 Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout, uniform_bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("NV12 Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Ok((pipeline, bind_group_layout))
    }

    /// Create the HDR10/P010 render pipeline (10-bit with tone mapping).
    fn create_hdr10_pipeline(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        uniform_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Result<(wgpu::RenderPipeline, wgpu::BindGroupLayout)> {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HDR10/P010 Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/p010.wgsl").into()),
        });

        // Bind group layout for P010 textures (Y R16, UV RG16, sampler)
        // Same structure as NV12 but shader handles 10-bit and HDR conversion
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HDR10 Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HDR10 Pipeline Layout"),
            bind_group_layouts: &[&bind_group_layout, uniform_bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("HDR10 Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Ok((pipeline, bind_group_layout))
    }

    /// Create YUV420P textures for the given video dimensions.
    fn create_yuv_textures(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        log::debug!("Creating YUV420P textures for {}x{} video", width, height);

        // Y texture (full resolution)
        let y_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Y Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // U and V textures (half resolution for 4:2:0)
        let uv_width = width / 2;
        let uv_height = height / 2;

        let u_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("U Texture"),
            size: wgpu::Extent3d {
                width: uv_width,
                height: uv_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let v_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("V Texture"),
            size: wgpu::Extent3d {
                width: uv_width,
                height: uv_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("YUV Bind Group"),
            layout: &self.yuv_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &y_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &u_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(
                        &v_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        self.y_texture = Some(y_texture);
        self.u_texture = Some(u_texture);
        self.v_texture = Some(v_texture);
        self.yuv_bind_group = Some(bind_group);
    }

    /// Create NV12 textures for the given video dimensions.
    fn create_nv12_textures(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        log::debug!("Creating NV12 textures for {}x{} video", width, height);

        // Y texture (full resolution, R8)
        let y_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("NV12 Y Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // UV texture (half resolution, RG8 for interleaved UV)
        let uv_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("NV12 UV Texture"),
            size: wgpu::Extent3d {
                width: width / 2,
                height: height / 2,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rg8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        // Create bind group
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("NV12 Bind Group"),
            layout: &self.nv12_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &y_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &uv_texture.create_view(&wgpu::TextureViewDescriptor::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        self.nv12_y_texture = Some(y_texture);
        self.nv12_uv_texture = Some(uv_texture);
        self.nv12_bind_group = Some(bind_group);
    }

    /// Upload a video frame to the GPU.
    pub fn upload_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &VideoFrame) {
        match frame {
            VideoFrame::Cpu(cpu_frame) => {
                self.upload_cpu_frame(device, queue, cpu_frame);
            }
            VideoFrame::Gpu(gpu_frame) => {
                self.upload_gpu_frame(device, queue, gpu_frame);
            }
        }
    }

    /// Upload a CPU frame (YUV420P).
    fn upload_cpu_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cpu_frame: &crate::video::frame::CpuFrame,
    ) {
        // Create textures if needed or if dimensions changed
        if self.video_width != cpu_frame.width
            || self.video_height != cpu_frame.height
            || self.render_mode != RenderMode::Yuv420p
        {
            self.create_yuv_textures(device, cpu_frame.width, cpu_frame.height);
            self.video_width = cpu_frame.width;
            self.video_height = cpu_frame.height;
            self.render_mode = RenderMode::Yuv420p;
        }

        let y_texture = self.y_texture.as_ref().unwrap();
        let u_texture = self.u_texture.as_ref().unwrap();
        let v_texture = self.v_texture.as_ref().unwrap();

        // Upload Y plane
        Self::upload_plane(
            queue,
            y_texture,
            &cpu_frame.y_data,
            cpu_frame.y_stride,
            cpu_frame.width,
            cpu_frame.height,
        );

        // Upload U plane
        Self::upload_plane(
            queue,
            u_texture,
            &cpu_frame.u_data,
            cpu_frame.u_stride,
            cpu_frame.width / 2,
            cpu_frame.height / 2,
        );

        // Upload V plane
        Self::upload_plane(
            queue,
            v_texture,
            &cpu_frame.v_data,
            cpu_frame.v_stride,
            cpu_frame.width / 2,
            cpu_frame.height / 2,
        );

        self.has_frame = true;
    }

    /// Upload a GPU frame (NV12 from hardware decoder).
    fn upload_gpu_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        gpu_frame: &crate::video::gpu_frame::GpuFrame,
    ) {
        let width = gpu_frame.width;
        let height = gpu_frame.height;

        // Check for zero-copy pool (new display texture approach - fixes blinking)
        #[cfg(feature = "nvdec")]
        if let Some(pool) = &gpu_frame.zero_copy_pool {
            // New approach: Data was copied to pool's display textures via vkCmdCopyImage.
            // Bind the pool's display texture views - always the same textures, no switching!
            self.bind_zero_copy_pool_display(device, pool);
            self.has_frame = true;
            return;
        }

        // Check for true zero-copy surface (CUDA-Vulkan interop) - DEPRECATED
        #[cfg(feature = "nvdec")]
        if let Some(surface) = &gpu_frame.zero_copy_surface {
            // DEPRECATED: This path causes blinking due to HAL texture switching.
            // Data was written via cuMemcpy3DPeerAsync, bind surface texture views.
            self.bind_zero_copy_surface(device, surface);
            self.has_frame = true;
            return;
        }

        // Check if frame has pre-allocated textures (efficient staging path)
        #[cfg(feature = "nvdec")]
        if let Some(surface) = &gpu_frame.surface {
            // Efficient staging: bind the surface's textures directly
            self.bind_preallocated_textures(device, surface);
            self.has_frame = true;
            return;
        }

        // Fallback: upload from CPU staging data
        if let Some(cpu_data) = &gpu_frame.cpu_data {
            // Create textures if needed or if dimensions changed
            if self.video_width != width
                || self.video_height != height
                || self.render_mode != RenderMode::Nv12
            {
                self.create_nv12_textures(device, width, height);
                self.video_width = width;
                self.video_height = height;
                self.render_mode = RenderMode::Nv12;
            }

            let y_texture = self.nv12_y_texture.as_ref().unwrap();
            let uv_texture = self.nv12_uv_texture.as_ref().unwrap();

            // Upload Y plane
            Self::upload_plane(
                queue,
                y_texture,
                &cpu_data.y_data,
                cpu_data.y_stride,
                width,
                height,
            );

            // Upload UV plane (interleaved, RG8 format)
            Self::upload_plane_rg(
                queue,
                uv_texture,
                &cpu_data.uv_data,
                cpu_data.uv_stride,
                width / 2,
                height / 2,
            );

            self.has_frame = true;
        }
    }

    /// Bind pre-allocated textures from hardware decode surface (efficient staging).
    #[cfg(feature = "nvdec")]
    fn bind_preallocated_textures(
        &mut self,
        device: &wgpu::Device,
        surface: &std::sync::Arc<crate::cuda::HwDecodeSurface>,
    ) {
        let width = surface.width;
        let height = surface.height;

        // Update dimensions
        if self.video_width != width || self.video_height != height {
            self.video_width = width;
            self.video_height = height;
        }
        self.render_mode = RenderMode::Nv12;

        // Create bind group for the surface's textures
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("NV12 Preallocated Bind Group"),
            layout: &self.nv12_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&surface.y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&surface.uv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        self.nv12_bind_group = Some(bind_group);

        // Ensure GPU is done reading from surfaces we're about to drop
        if self.hw_surfaces[7].is_some() {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }

        // Rotate through 8 slots: [7] <- [6] <- ... <- [0] <- new
        self.hw_surfaces[7] = self.hw_surfaces[6].take();
        self.hw_surfaces[6] = self.hw_surfaces[5].take();
        self.hw_surfaces[5] = self.hw_surfaces[4].take();
        self.hw_surfaces[4] = self.hw_surfaces[3].take();
        self.hw_surfaces[3] = self.hw_surfaces[2].take();
        self.hw_surfaces[2] = self.hw_surfaces[1].take();
        self.hw_surfaces[1] = self.hw_surfaces[0].take();
        self.hw_surfaces[0] = Some(surface.clone());
        // Clear zero-copy slots since we're using hw surfaces
        self.zero_copy_surfaces = [None, None, None, None, None, None, None, None];
    }

    /// Bind textures from a true zero-copy shared surface (CUDA-Vulkan interop).
    ///
    /// The surface contains VkImages with external memory that CUDA has already written to
    /// via cuMemcpy3DPeerAsync. We just bind the surface's texture views directly - the data
    /// is already there in GPU memory.
    ///
    /// This is the most efficient path: no CPU copy, no additional GPU copy.
    #[cfg(feature = "nvdec")]
    fn bind_zero_copy_surface(
        &mut self,
        device: &wgpu::Device,
        surface: &std::sync::Arc<crate::cuda::ZeroCopySharedSurface>,
    ) {
        let width = surface.width;
        let height = surface.height;

        // Update dimensions
        if self.video_width != width || self.video_height != height {
            self.video_width = width;
            self.video_height = height;
        }
        self.render_mode = RenderMode::Nv12;

        // Create bind group for this surface's texture views
        // Each surface has its own textures wrapped via wgpu HAL API
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("NV12 Zero-Copy Bind Group"),
            layout: &self.nv12_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&surface.y_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&surface.uv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        self.nv12_bind_group = Some(bind_group);

        // Ensure GPU is done reading from surfaces we're about to drop
        // This is critical: GPU render commands are asynchronous. When we're about to
        // render frame N, frame N-7 might still be in the GPU pipeline.
        if self.zero_copy_surfaces[7].is_some() {
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
        }

        // Rotate through 8 slots to keep surfaces alive while GPU may be reading
        self.zero_copy_surfaces[7] = self.zero_copy_surfaces[6].take();
        self.zero_copy_surfaces[6] = self.zero_copy_surfaces[5].take();
        self.zero_copy_surfaces[5] = self.zero_copy_surfaces[4].take();
        self.zero_copy_surfaces[4] = self.zero_copy_surfaces[3].take();
        self.zero_copy_surfaces[3] = self.zero_copy_surfaces[2].take();
        self.zero_copy_surfaces[2] = self.zero_copy_surfaces[1].take();
        self.zero_copy_surfaces[1] = self.zero_copy_surfaces[0].take();
        self.zero_copy_surfaces[0] = Some(surface.clone());
        // Clear hw surfaces since we're using zero-copy
        self.hw_surfaces = [None, None, None, None, None, None, None, None];
    }

    /// Bind textures from the pool's display textures (new approach that fixes blinking).
    ///
    /// The pool has wgpu-managed display textures that receive data via vkCmdCopyImage.
    /// We always bind the SAME textures, avoiding the HAL texture switching issue.
    ///
    /// This is the fixed zero-copy path: CUDA → shared surface → vkCmdCopyImage → display texture.
    #[cfg(feature = "nvdec")]
    fn bind_zero_copy_pool_display(
        &mut self,
        device: &wgpu::Device,
        pool: &std::sync::Arc<crate::cuda::ZeroCopySharedPool>,
    ) {
        let width = pool.width;
        let height = pool.height;
        let is_10bit = pool.is_10bit;

        // Update dimensions
        if self.video_width != width || self.video_height != height {
            self.video_width = width;
            self.video_height = height;
        }

        // Select render mode and bind group layout based on content type
        if is_10bit {
            // HDR10/P010: 10-bit content with BT.2020 and PQ tone mapping
            self.render_mode = RenderMode::Hdr10;

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("HDR10 Zero-Copy Display Bind Group"),
                layout: &self.hdr10_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&pool.display_y_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&pool.display_uv_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });

            self.hdr10_bind_group = Some(bind_group);
        } else {
            // NV12: 8-bit SDR content with BT.709
            self.render_mode = RenderMode::Nv12;

            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("NV12 Zero-Copy Display Bind Group"),
                layout: &self.nv12_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&pool.display_y_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&pool.display_uv_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });

            self.nv12_bind_group = Some(bind_group);
        }

        // Track pool changes for logging
        static LAST_POOL_ADDR: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static FRAME_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

        let pool_addr = std::sync::Arc::as_ptr(pool) as usize;
        let last_pool = LAST_POOL_ADDR.load(std::sync::atomic::Ordering::Relaxed);
        if pool_addr != last_pool {
            LAST_POOL_ADDR.store(pool_addr, std::sync::atomic::Ordering::Relaxed);
            FRAME_COUNT.store(0, std::sync::atomic::Ordering::Relaxed);
            let format = if is_10bit { "HDR10 (10-bit)" } else { "SDR (8-bit)" };
            log::info!("Zero-copy rendering: {}x{} {}", width, height, format);
        }

        // Periodic progress logging at debug level
        let frame_num = FRAME_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if frame_num > 0 && frame_num % 1000 == 0 {
            log::debug!("Zero-copy: {} frames rendered", frame_num);
        }

        // No need to track surfaces - the display textures are always the same!
        // Clear old surface references since we're using display texture mode.
        self.zero_copy_surfaces = [None, None, None, None, None, None, None, None];
        self.hw_surfaces = [None, None, None, None, None, None, None, None];
    }

    /// Upload a single R8 plane to a texture, handling stride.
    fn upload_plane(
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
                data,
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
    fn upload_plane_rg(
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
                data,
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

    /// Update the letterbox/pillarbox transform for the current window size.
    pub fn update_transform(&mut self, queue: &wgpu::Queue, window_width: u32, window_height: u32) {
        if self.video_width == 0 || self.video_height == 0 {
            return;
        }

        let video_aspect = self.video_width as f32 / self.video_height as f32;
        let window_aspect = window_width as f32 / window_height as f32;

        let (scale_x, scale_y, offset_x, offset_y) = if video_aspect > window_aspect {
            // Video is wider than window - pillarbox (black bars on top/bottom)
            let scale = window_aspect / video_aspect;
            let offset = (1.0 - scale) / 2.0;
            (1.0, 1.0 / scale, 0.0, -offset / scale)
        } else {
            // Video is taller than window - letterbox (black bars on sides)
            let scale = video_aspect / window_aspect;
            let offset = (1.0 - scale) / 2.0;
            (1.0 / scale, 1.0, -offset / scale, 0.0)
        };

        let uniforms = VideoUniforms {
            transform: [scale_x, scale_y, offset_x, offset_y],
        };

        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));
    }

    /// Render the current video frame.
    pub fn render(&self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) {
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Video Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if self.has_frame {
            match self.render_mode {
                RenderMode::Yuv420p => {
                    if let Some(bind_group) = &self.yuv_bind_group {
                        render_pass.set_pipeline(&self.yuv_pipeline);
                        render_pass.set_bind_group(0, bind_group, &[]);
                        render_pass.set_bind_group(1, &self.uniform_bind_group, &[]);
                        render_pass.draw(0..4, 0..1);
                    }
                }
                RenderMode::Nv12 => {
                    if let Some(bind_group) = &self.nv12_bind_group {
                        render_pass.set_pipeline(&self.nv12_pipeline);
                        render_pass.set_bind_group(0, bind_group, &[]);
                        render_pass.set_bind_group(1, &self.uniform_bind_group, &[]);
                        render_pass.draw(0..4, 0..1);
                    }
                }
                RenderMode::Hdr10 => {
                    if let Some(bind_group) = &self.hdr10_bind_group {
                        render_pass.set_pipeline(&self.hdr10_pipeline);
                        render_pass.set_bind_group(0, bind_group, &[]);
                        render_pass.set_bind_group(1, &self.uniform_bind_group, &[]);
                        render_pass.draw(0..4, 0..1);
                    }
                }
            }
        }
        // No frame yet - just show black (normal at startup)
    }

    /// Check if a frame has been uploaded.
    #[allow(dead_code)]
    pub fn has_frame(&self) -> bool {
        self.has_frame
    }

    /// Clear the current frame (e.g., when stopping playback).
    pub fn clear_frame(&mut self) {
        self.has_frame = false;
        // Release all surface references so they can be recycled
        #[cfg(feature = "nvdec")]
        {
            self.zero_copy_surfaces = [None, None, None, None, None, None, None, None];
            self.hw_surfaces = [None, None, None, None, None, None, None, None];
        }
    }
}
