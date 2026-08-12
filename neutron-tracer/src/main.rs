mod camera;
mod physics;

use bytemuck::{Pod, Zeroable};
use camera::{Viewport, update_camera};
use physics::{UserInput, solve_eos};
use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    window::{Window, WindowId},
};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct StarPhysics {
    pub m: f32,
    pub j: f32,
    pub q: f32,
    pub r_eq: f32,
    pub omega: f32,
    pub _padding: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraData {
    pub inv_view_proj: [f32; 16],
    pub camera_pos: [f32; 3],
    pub r_bound: f32,
    pub res_x: u32,
    pub res_y: u32,
    pub _padding: [u32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct RayState {
    pub x: [f32; 4],
    pub p: [f32; 4],
    pub radiance_transmittance: [f32; 4], // xyz = accumulated color, w = transmittance
    pub active_flag: f32,
    pub doppler: f32,
    pub extra: [f32; 2], // [L.y, L.z]
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ShadingData {
    pub omega_spin: f32,
    pub omega_prec: f32,
    pub sim_time: f32,
    pub mag_inclination: f32,
    pub prec_angle: f32,
    pub t_base: f32,
    pub t_pole: f32,
    pub has_pulsar: f32,    // 1.0 = true, 0.0 = false
    pub has_accretion: f32, // 1.0 = true, 0.0 = false
    pub res_x: u32,
    pub res_y: u32,
    pub _padding: [u32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TonemapParams {
    pub exposure: f32,
    pub tonemap_mode: u32,
    pub _padding: [u32; 2],
}

#[allow(dead_code)]
struct ResDependentData {
    ray_buffer: wgpu::Buffer,
    hdr_texture: wgpu::Texture,
    sdr_texture: wgpu::Texture,
    camera_bind_group: wgpu::BindGroup,
    compute_bind_group: wgpu::BindGroup,
    hdr_bind_group: wgpu::BindGroup,
    tonemap_bind_group: wgpu::BindGroup,
    blit_bind_group: wgpu::BindGroup,
}

struct GpuState {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    star_buffer: wgpu::Buffer,
    camera_buffer: wgpu::Buffer,
    shading_buffer: wgpu::Buffer,
    tonemap_buffer: wgpu::Buffer,

    camera_init_pipeline: wgpu::ComputePipeline,
    compute_kernel_pipeline: wgpu::ComputePipeline,
    hdr_pipeline: wgpu::ComputePipeline,
    tonemap_pipeline: wgpu::ComputePipeline,
    blit_pipeline: wgpu::RenderPipeline,

    camera_bg_layout: wgpu::BindGroupLayout,
    compute_bg_layout: wgpu::BindGroupLayout,
    hdr_bg_layout: wgpu::BindGroupLayout,
    tonemap_bg_layout: wgpu::BindGroupLayout,
    blit_bg_layout: wgpu::BindGroupLayout,

    sun_view: wgpu::TextureView,
    skybox_view: wgpu::TextureView,
    sampler: wgpu::Sampler,

    res_data: Option<ResDependentData>,
}

impl GpuState {
    async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window.clone()).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .unwrap();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
                ..Default::default()
            })
            .await
            .unwrap();

        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .unwrap();

        config.present_mode = wgpu::PresentMode::Fifo;

        surface.configure(&device, &config);

        let star_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Star Physics UBO"),
            size: std::mem::size_of::<StarPhysics>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera Data UBO"),
            size: std::mem::size_of::<CameraData>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let shading_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Shading Data UBO"),
            size: std::mem::size_of::<ShadingData>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let tonemap_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tonemap Params UBO"),
            size: std::mem::size_of::<TonemapParams>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let load_shader = |name: &str, spv: &[u8]| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::util::make_spirv(spv),
            })
        };

        let camera_init_mod = load_shader(
            "Camera Shader",
            include_bytes!(concat!(env!("OUT_DIR"), "/camera_init.spv")),
        );
        let compute_kernel_mod = load_shader(
            "Compute Shader",
            include_bytes!(concat!(env!("OUT_DIR"), "/compute_kernel.spv")),
        );
        let hdr_mod = load_shader(
            "HDR Shader",
            include_bytes!(concat!(env!("OUT_DIR"), "/hdr_lighting.spv")),
        );
        let tonemap_mod = load_shader(
            "Tonemap Shader",
            include_bytes!(concat!(env!("OUT_DIR"), "/tonemap.spv")),
        );

        let camera_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Camera BG Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let compute_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Compute BG Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let hdr_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HDR BG Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });

        let tonemap_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Tonemap BG Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::ReadOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let create_pipeline = |label, layout, module| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let camera_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&camera_bg_layout)],
            immediate_size: 0,
        });
        let compute_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&compute_bg_layout)],
            immediate_size: 0,
        });
        let hdr_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&hdr_bg_layout)],
            immediate_size: 0,
        });
        let tonemap_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&tonemap_bg_layout)],
            immediate_size: 0,
        });

        let camera_init_pipeline = create_pipeline("Camera Init", &camera_layout, &camera_init_mod);
        let compute_kernel_pipeline =
            create_pipeline("Compute Kernel", &compute_layout, &compute_kernel_mod);
        let hdr_pipeline = create_pipeline("HDR Shader", &hdr_layout, &hdr_mod);
        let tonemap_pipeline = create_pipeline("Tonemap Shader", &tonemap_layout, &tonemap_mod);

        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Blit Shader"),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Borrowed("
                    @vertex
                    fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
                        var pos = array<vec2<f32>, 3>(vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
                        return vec4<f32>(pos[vi], 0.0, 1.0);
                    }
                    @group(0) @binding(0) var tex: texture_2d<f32>;
                    @fragment
                    fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
                        return textureLoad(tex, vec2<i32>(pos.xy), 0);
                    }
                ")),
            });

        let blit_bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Blit BG Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&blit_bg_layout)],
            immediate_size: 0,
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Blit Pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            cache: None,
            multiview_mask: None,
        });

        let sun_view = load_texture("assets/sun.png", &device, &queue);
        let skybox_view = load_texture("assets/skybox.png", &device, &queue);

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Texture Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let mut state = Self {
            surface,
            device,
            queue,
            config,
            star_buffer,
            camera_buffer,
            shading_buffer,
            tonemap_buffer,
            camera_init_pipeline,
            compute_kernel_pipeline,
            hdr_pipeline,
            tonemap_pipeline,
            camera_bg_layout,
            compute_bg_layout,
            hdr_bg_layout,
            tonemap_bg_layout,
            res_data: None,
            blit_pipeline,
            blit_bg_layout,
            sun_view,
            skybox_view,
            sampler,
        };

        state.resize_resources();
        state
    }

    fn resize_resources(&mut self) {
        let width = self.config.width;
        let height = self.config.height;

        let ray_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Ray State SSBO"),
            size: (width * height) as u64 * std::mem::size_of::<RayState>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let hdr_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HDR Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let sdr_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("SDR Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let sdr_view = sdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let create_bg =
            |label, layout: &wgpu::BindGroupLayout, entries: &[wgpu::BindGroupEntry]| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout,
                    entries,
                })
            };

        let camera_bind_group = create_bg(
            "Camera BG",
            &self.camera_bg_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_buffer.as_entire_binding(),
                },
            ],
        );

        let compute_bind_group = create_bg(
            "Compute BG",
            &self.compute_bg_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.star_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.shading_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.sun_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.skybox_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        );

        let hdr_bind_group = create_bg(
            "HDR BG",
            &self.hdr_bg_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.shading_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
            ],
        );

        let tonemap_bind_group = create_bg(
            "Tonemap BG",
            &self.tonemap_bg_layout,
            &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&sdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.tonemap_buffer.as_entire_binding(),
                },
            ],
        );

        let blit_bind_group = create_bg(
            "Blit BG",
            &self.blit_bg_layout,
            &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&sdr_view),
            }],
        );

        self.res_data = Some(ResDependentData {
            ray_buffer,
            hdr_texture,
            sdr_texture,
            camera_bind_group,
            compute_bind_group,
            hdr_bind_group,
            tonemap_bind_group,
            blit_bind_group,
        });
    }

    fn render(&mut self, time: f32) {
        let user_input = UserInput {
            rest_mass_solar: 1.4,
            spin_hz: 716.0,
        };
        let viewport = Viewport {
            width: self.config.width,
            height: self.config.height,
        };

        let physics_data = solve_eos(&user_input);

        let camera_data = update_camera(&viewport, time, 100.0, physics_data.m);

        let shading_data = ShadingData {
            // Faster visual spin matching the 1.36 second period
            omega_spin: 2.0 * std::f32::consts::PI * 716.0,
            // As a young neutron star, it might have slightly more pronounced
            // free precession left over from its violent birth
            omega_prec: 0.1,
            sim_time: time,
            // Still a magnetar, so let's keep a strong magnetic inclination
            mag_inclination: 0.785,
            prec_angle: 0.15, // Slightly larger wobble
            t_base: 5.0e6,    // ~5 million Kelvin (hot, young surface)
            // ~12.8 million K (1.1 keV) for the persistent outburst hotspot.
            // You could crank this up to 9.7e7 (97 million K) to simulate its peak burst!
            t_pole: 1.28e7,
            has_pulsar: 1.0,
            has_accretion: 0.0,
            res_x: self.config.width,
            res_y: self.config.height,
            _padding: [0; 3],
        };

        let tonemap_params = TonemapParams {
            exposure: 100.0,
            tonemap_mode: 2,
            _padding: [0; 2],
        };

        self.queue
            .write_buffer(&self.star_buffer, 0, bytemuck::bytes_of(&physics_data));
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&camera_data));
        self.queue
            .write_buffer(&self.shading_buffer, 0, bytemuck::bytes_of(&shading_data));
        self.queue
            .write_buffer(&self.tonemap_buffer, 0, bytemuck::bytes_of(&tonemap_params));

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                self.resize_resources();
                return;
            }
            _ => return,
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        if let Some(res) = &self.res_data {
            // Camera Init Pass
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Camera Init Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.camera_init_pipeline);
                cpass.set_bind_group(0, &res.camera_bind_group, &[]);
                cpass.dispatch_workgroups(
                    (self.config.width + 7) / 8,
                    (self.config.height + 7) / 8,
                    1,
                );
            }

            // Compute Kernel Pass
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Compute Kernel Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.compute_kernel_pipeline);
                cpass.set_bind_group(0, &res.compute_bind_group, &[]);
                cpass.dispatch_workgroups(
                    (self.config.width + 7) / 8,
                    (self.config.height + 7) / 8,
                    1,
                );
            }

            // HDR Lighting Pass
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("HDR Lighting Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.hdr_pipeline);
                cpass.set_bind_group(0, &res.hdr_bind_group, &[]);
                cpass.dispatch_workgroups(
                    (self.config.width + 15) / 16,
                    (self.config.height + 15) / 16,
                    1,
                );
            }

            // Tonemap Pass
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Tonemap Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.tonemap_pipeline);
                cpass.set_bind_group(0, &res.tonemap_bind_group, &[]);
                cpass.dispatch_workgroups(
                    (self.config.width + 15) / 16,
                    (self.config.height + 15) / 16,
                    1,
                );
            }
        }

        // Render Pass to Blit the SDR texture to the screen
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Blit Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.blit_pipeline);
            rpass.set_bind_group(0, &self.res_data.as_ref().unwrap().blit_bind_group, &[]);
            rpass.draw(0..3, 0..1);
        }

        self.queue.submit(std::iter::once(encoder.finish()));

        self.queue.present(output);
    }
}

#[derive(Default)]
struct App {
    window: Option<Arc<Window>>,
    gpu: Option<GpuState>,
    start_time: Option<std::time::Instant>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let window_attr = Window::default_attributes().with_title("Neutron Star Tracer");
            let window = Arc::new(event_loop.create_window(window_attr).unwrap());

            self.window = Some(window.clone());
            self.start_time = Some(std::time::Instant::now());
            self.gpu = Some(pollster::block_on(GpuState::new(window)));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(window) = &self.window else { return };
        let Some(gpu) = &mut self.gpu else { return };

        if window.id() != id {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(physical_size) => {
                gpu.config.width = physical_size.width.max(1);
                gpu.config.height = physical_size.height.max(1);
                gpu.surface.configure(&gpu.device, &gpu.config);
                gpu.resize_resources();
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let elapsed = self.start_time.unwrap().elapsed().as_secs_f32();
                gpu.render(elapsed);
                window.request_redraw();
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).unwrap();
}

fn load_texture(path: &str, device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    let img = image::open(path)
        .expect("Failed to load image")
        .into_rgba8();
    let (width, height) = img.dimensions();

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(path),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &img,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    texture.create_view(&wgpu::TextureViewDescriptor::default())
}
