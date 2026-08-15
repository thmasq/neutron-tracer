#![allow(clippy::too_many_lines)]

use crate::camera::{Viewport, update_camera};
use crate::controls::CameraController;
use crate::physics::{self, UserInput};
use crate::types::{CameraData, RayState, ShadingData, StarPhysics, TonemapParams};
use std::sync::Arc;
use wgpu::{MemoryHints, PipelineCompilationOptions};
use winit::event::{DeviceEvent, DeviceId};
use winit::keyboard::KeyCode;
use winit::window::CursorGrabMode;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::ActiveEventLoop,
    window::{Window, WindowId},
};

#[allow(dead_code)]
pub struct ResDependentData {
    ray_buffer: wgpu::Buffer,
    hdr_texture: wgpu::Texture,
    sdr_texture: wgpu::Texture,
    camera_bind_group: wgpu::BindGroup,
    compute_bind_group: wgpu::BindGroup,
    hdr_bind_group: wgpu::BindGroup,
    tonemap_bind_group: wgpu::BindGroup,
    blit_bind_group: wgpu::BindGroup,
}

#[derive(Clone, Debug, Default)]
pub struct SimulationConfig {
    pub target_mass_solar: f32,
    pub spin_hz: f32,
    pub omega_prec: f32,
    pub mag_inclination: f32,
    pub prec_angle: f32,

    pub t_base: f32,
    pub t_pole: f32,
    pub hotspot_size_mult: f32,

    pub max_steps: u32,
    pub r_escape_mult: f32,
    pub volumetric_emission_mult: f32,
    pub surface_emission_mult: f32,
    pub sky_emission_mult: f32,
    pub absorption_coeff: f32,
    pub pulsar_density_mult: f32,
    pub accretion_density_mult: f32,
    pub pulsar_gamma: f32,
    pub accretion_gamma_max: f32,

    pub has_pulsar: f32,
    pub has_accretion: f32,
    pub exposure: f32,
    pub target_nits: f32,
}

pub struct GpuState {
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,

    star_buffer: wgpu::Buffer,
    camera_buffer: wgpu::Buffer,
    shading_buffer: wgpu::Buffer,
    tonemap_buffer: wgpu::Buffer,

    camera_init_pipeline: wgpu::ComputePipeline,
    compute_kernel_pipeline: wgpu::ComputePipeline,
    hdr_pipeline: wgpu::ComputePipeline,
    tonemap_pipeline: wgpu::ComputePipeline,
    blit_pipeline: wgpu::RenderPipeline,

    sun_view: wgpu::TextureView,
    skybox_view: wgpu::TextureView,
    sampler: wgpu::Sampler,

    star_physics: StarPhysics,
    pub res_data: Option<ResDependentData>,
    pub sim_config: SimulationConfig,
    pub color_space_flag: u32, // <--- 0 = SDR, 1 = HDR10, 2 = scRGB
}

impl GpuState {
    pub async fn new(window: Arc<Window>, sim_config: SimulationConfig) -> Self {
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
                required_limits: adapter.limits(),
                memory_hints: MemoryHints::default(),
                ..Default::default()
            })
            .await
            .unwrap();

        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .unwrap();

        let capabilities = surface.get_capabilities(&adapter);

        let mut chosen_format = config.format;
        let mut color_space_flag = 0;

        if sim_config.target_nits > 0.0 {
            if capabilities
                .formats
                .contains(&wgpu::TextureFormat::Rgba16Float)
            {
                chosen_format = wgpu::TextureFormat::Rgba16Float;
                color_space_flag = 2;
                println!("Using HDR: scRGB (ExtendedSrgb)");
            } else if let Some(&fmt) = capabilities
                .formats
                .iter()
                .find(|&&f| f == wgpu::TextureFormat::Rgb10a2Unorm)
            {
                chosen_format = fmt;
                color_space_flag = 1;
                println!("Using HDR: HDR10 (PQ)");
            } else {
                println!(
                    "Warning: HDR requested but no HDR capabilities found on adapter. Falling back to SDR."
                );
            }
        }

        config.format = chosen_format;
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&device, &config);

        let create_uniform_buffer = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let star_buffer =
            create_uniform_buffer("Star Physics UBO", std::mem::size_of::<StarPhysics>());
        let camera_buffer =
            create_uniform_buffer("Camera Data UBO", std::mem::size_of::<CameraData>());
        let shading_buffer =
            create_uniform_buffer("Shading Data UBO", std::mem::size_of::<ShadingData>());
        let tonemap_buffer =
            create_uniform_buffer("Tonemap Params UBO", std::mem::size_of::<TonemapParams>());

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

        let camera_init_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Camera Init"),
                layout: None,
                module: &camera_init_mod,
                entry_point: Some("main"),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            });

        let compute_kernel_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Compute Kernel"),
                layout: None,
                module: &compute_kernel_mod,
                entry_point: Some("main"),
                compilation_options: PipelineCompilationOptions::default(),
                cache: None,
            });

        let hdr_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("HDR Shader"),
            layout: None,
            module: &hdr_mod,
            entry_point: Some("main"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });

        let tonemap_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Tonemap Shader"),
            layout: None,
            module: &tonemap_mod,
            entry_point: Some("main"),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });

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

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Blit Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                compilation_options: PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                compilation_options: PipelineCompilationOptions::default(),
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

        let star_physics = physics::solve_eos(&UserInput {
            target_mass_solar: sim_config.target_mass_solar,
            spin_hz: sim_config.spin_hz,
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
            blit_pipeline,
            sun_view,
            skybox_view,
            sampler,
            star_physics,
            res_data: None,
            sim_config,
            color_space_flag,
        };

        state.resize_resources();
        state
    }

    pub fn resize_resources(&mut self) {
        let width = self.config.width;
        let height = self.config.height;

        let ray_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Ray State SSBO"),
            size: u64::from(width * height) * std::mem::size_of::<RayState>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let create_tex = |label, format| {
            self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };

        let hdr_texture = create_tex("HDR Texture", wgpu::TextureFormat::Rgba16Float);
        let sdr_texture = create_tex("SDR Texture", wgpu::TextureFormat::Rgba16Float);

        let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sdr_view = sdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let camera_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera BG"),
            layout: &self.camera_init_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_buffer.as_entire_binding(),
                },
            ],
        });

        let compute_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Compute BG"),
            layout: &self.compute_kernel_pipeline.get_bind_group_layout(0),
            entries: &[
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
        });

        let hdr_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HDR BG"),
            layout: &self.hdr_pipeline.get_bind_group_layout(0),
            entries: &[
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
        });

        let tonemap_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tonemap BG"),
            layout: &self.tonemap_pipeline.get_bind_group_layout(0),
            entries: &[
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
        });

        let blit_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Blit BG"),
            layout: &self.blit_pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&sdr_view),
            }],
        });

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

    pub fn render(&mut self, time: f32, controller: &CameraController) {
        let viewport = Viewport {
            width: self.config.width,
            height: self.config.height,
        };
        let physics_data = self.star_physics;
        let camera_data = update_camera(&viewport, controller, physics_data.m);

        let shading_data = ShadingData {
            omega_spin: 2.0 * std::f32::consts::PI * self.sim_config.spin_hz,
            omega_prec: self.sim_config.omega_prec,
            sim_time: time,
            mag_inclination: self.sim_config.mag_inclination,
            prec_angle: self.sim_config.prec_angle,
            t_base: self.sim_config.t_base,
            t_pole: self.sim_config.t_pole,
            hotspot_size_mult: self.sim_config.hotspot_size_mult,

            max_steps: self.sim_config.max_steps,
            r_escape_mult: self.sim_config.r_escape_mult,
            volumetric_emission_mult: self.sim_config.volumetric_emission_mult,
            surface_emission_mult: self.sim_config.surface_emission_mult,
            sky_emission_mult: self.sim_config.sky_emission_mult,
            absorption_coeff: self.sim_config.absorption_coeff,
            pulsar_density_mult: self.sim_config.pulsar_density_mult,
            accretion_density_mult: self.sim_config.accretion_density_mult,
            pulsar_gamma: self.sim_config.pulsar_gamma,
            accretion_gamma_max: self.sim_config.accretion_gamma_max,

            has_pulsar: self.sim_config.has_pulsar,
            has_accretion: self.sim_config.has_accretion,
            res_x: self.config.width,
            res_y: self.config.height,
            _padding: [0; 3],
        };

        let tonemap_params = TonemapParams {
            exposure: self.sim_config.exposure,
            target_nits: self.sim_config.target_nits,
            color_space: self.color_space_flag,
            _padding: 0,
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
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Camera Init Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.camera_init_pipeline);
                cpass.set_bind_group(0, &res.camera_bind_group, &[]);
                cpass.dispatch_workgroups(
                    self.config.width.div_ceil(8),
                    self.config.height.div_ceil(8),
                    1,
                );
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Compute Kernel Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.compute_kernel_pipeline);
                cpass.set_bind_group(0, &res.compute_bind_group, &[]);
                cpass.dispatch_workgroups(
                    self.config.width.div_ceil(8),
                    self.config.height.div_ceil(8),
                    1,
                );
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("HDR Lighting Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.hdr_pipeline);
                cpass.set_bind_group(0, &res.hdr_bind_group, &[]);
                cpass.dispatch_workgroups(
                    self.config.width.div_ceil(16),
                    self.config.height.div_ceil(16),
                    1,
                );
            }
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Tonemap Pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.tonemap_pipeline);
                cpass.set_bind_group(0, &res.tonemap_bind_group, &[]);
                cpass.dispatch_workgroups(
                    self.config.width.div_ceil(16),
                    self.config.height.div_ceil(16),
                    1,
                );
            }
        }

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
pub struct App {
    window: Option<Arc<Window>>,
    gpu: Option<GpuState>,
    start_time: Option<std::time::Instant>,
    last_frame_time: Option<std::time::Instant>,
    config: SimulationConfig,
    controller: CameraController,
}

impl App {
    pub fn new(config: SimulationConfig) -> Self {
        Self {
            window: None,
            gpu: None,
            start_time: None,
            last_frame_time: None,
            config,
            controller: CameraController::default(),
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let window_attr = Window::default_attributes().with_title("Neutron Star Tracer");
            let window = Arc::new(event_loop.create_window(window_attr).unwrap());

            let _ = window
                .set_cursor_grab(CursorGrabMode::Confined)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Locked));
            window.set_cursor_visible(false);

            self.window = Some(window.clone());
            self.start_time = Some(std::time::Instant::now());
            self.gpu = Some(pollster::block_on(GpuState::new(
                window,
                self.config.clone(),
            )));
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
            WindowEvent::KeyboardInput {
                event: key_event, ..
            } => {
                if let winit::keyboard::PhysicalKey::Code(KeyCode::Escape) = key_event.physical_key
                {
                    event_loop.exit();
                }
                self.controller.process_keyboard(&key_event);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.controller.process_scroll(&delta);
            }
            WindowEvent::Resized(physical_size) => {
                gpu.config.width = physical_size.width.max(1);
                gpu.config.height = physical_size.height.max(1);
                gpu.surface.configure(&gpu.device, &gpu.config);
                gpu.resize_resources();
                window.request_redraw();
            }
            WindowEvent::RedrawRequested => {
                let now = std::time::Instant::now();

                let last = self.last_frame_time.unwrap_or(now);
                let dt = now.duration_since(last).as_secs_f32();
                self.last_frame_time = Some(now);

                let elapsed = self.start_time.unwrap_or(now).elapsed().as_secs_f32();

                self.controller.update(dt, elapsed);
                gpu.render(elapsed, &self.controller);

                window.request_redraw();
            }

            _ => {}
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta } = event {
            self.controller.process_mouse_motion(delta);
        }
    }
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
