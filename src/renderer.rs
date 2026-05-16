//! wgpu GPU state and render loop for vscope-rs.
//!
//! [`State`] owns all wgpu resources (device, queue, pipelines, buffers,
//! textures, bind groups) and the simulation state for all six dynamic effects.
//! [`State::new`] initialises everything; [`State::render`] is called every frame.
//!
//! Effect render order each frame:
//! 1. Warp render-to-texture pre-pass (offscreen ping-pong)
//! 2. Sky (skybox or hemisphere dome)
//! 3. Scene geometry (floor, walls, ceiling) with per-pixel lighting
//! 4. Perlin-noise cloud overlay
//! 5. Water pool
//! 6. Waving flag
//! 7. Fire panel
//! 8. Billboard particle fountain
//! 9. Warp display (fullscreen quad)
//! 10. 2-D HUD (compass ring, compass arrow, logo)

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use wgpu::util::DeviceExt;
use winit::keyboard::KeyCode;
use winit::window::Window;

use crate::camera::{self, Camera};
use crate::{fire, particles, perlin, scene, shaders, water};

/// Build identifier injected at compile time by the `BUILD_NUMBER` environment variable.
pub const BUILD: &str = env!("BUILD_NUMBER");

/// GPU uniform for a single point light - matched by binding 1 in the scene shader.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct LightUniform {
    /// World-space position of the light.
    position: [f32; 3],
    /// Attenuation radius in world units.
    range: f32,
    /// Diffuse (direct) light color and intensity.
    diffuse: [f32; 4],
    /// Ambient (indirect) light color and intensity.
    ambient: [f32; 4],
}

/// GPU uniform for the waving flag effect.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct FlagUniform {
    /// Combined view-projection matrix (column-major).
    view_proj: [[f32; 4]; 4],
    /// Elapsed seconds since app start; drives the wave animation.
    time: f32,
    /// Padding to satisfy `std140` 16-byte alignment.
    _pad: [f32; 3],
}

/// Screen-space vertex for 2-D HUD and fullscreen-quad effects.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex2d {
    /// NDC position `[x, y]` in `[-1, 1]`.
    pos: [f32; 2],
    /// Texture coordinate `[u, v]`.
    uv: [f32; 2],
}

impl Vertex2d {
    /// Returns the wgpu vertex buffer layout descriptor for [`Vertex2d`].
    fn layout() -> wgpu::VertexBufferLayout<'static> {
        use std::mem::size_of;
        wgpu::VertexBufferLayout {
            array_stride: size_of::<Self>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 8,
                    shader_location: 1,
                },
            ],
        }
    }
}

/// Grid resolution for the texture-warp effect (WARP_G x WARP_G vertices).
const WARP_G: usize = 50;
/// Total vertex count for the warp grid mesh: `(WARP_G-1)^2 * 6`.
const WARP_VERT_COUNT: usize = (WARP_G - 1) * (WARP_G - 1) * 6;

/// All GPU state and per-frame simulation data.
///
/// Constructed once by [`State::new`] and driven frame-by-frame by
/// [`State::render`]. Fields prefixed with `_` are kept alive for their
/// GPU allocation lifetime (dropped fields would release GPU memory).
pub struct State {
    /// Shared window handle (also stored so the render loop can call `request_redraw`).
    pub window: Arc<Window>,
    /// wgpu surface bound to the window.
    surface: wgpu::Surface<'static>,
    /// Logical GPU device.
    device: wgpu::Device,
    /// GPU command queue.
    queue: wgpu::Queue,
    /// Surface configuration (size, format, present mode).
    config: wgpu::SurfaceConfiguration,
    /// Depth buffer texture (`Depth32Float`).
    depth_texture: wgpu::Texture,
    /// View into [`depth_texture`](State::depth_texture).
    depth_view: wgpu::TextureView,
    /// Main scene render pipeline (lighting + texturing).
    pipeline: wgpu::RenderPipeline,
    /// Static scene geometry vertex buffer (906 vertices from [`scene::generate_scene`]).
    vertex_buffer: wgpu::Buffer,
    /// Camera uniform buffer (view-projection matrix + eye position).
    camera_buffer: wgpu::Buffer,
    /// Point-light uniform buffer.
    light_buffer: wgpu::Buffer,
    /// Bind group for `camera_buffer` (binding 0) and `light_buffer` (binding 1).
    camera_bind_group: wgpu::BindGroup,
    /// Toon-shading ramp texture (kept alive; used by `toon_bg`).
    #[cfg(feature = "toon")]
    _toon_ramp: wgpu::Texture,
    /// Bind group containing the toon ramp texture and sampler.
    #[cfg(feature = "toon")]
    toon_bg: wgpu::BindGroup,
    /// Floor texture (kept alive; used by `floor_bg`).
    _floor_tex: wgpu::Texture,
    /// Wall texture (kept alive; used by `wall_bg`).
    _wall_tex: wgpu::Texture,
    /// Ceiling texture (kept alive; used by `ceil_bg`).
    _ceil_tex: wgpu::Texture,
    /// Bind group containing the floor texture and sampler.
    floor_bg: wgpu::BindGroup,
    /// Bind group containing the wall texture and sampler.
    wall_bg: wgpu::BindGroup,
    /// Bind group containing the ceiling texture and sampler.
    ceil_bg: wgpu::BindGroup,
    /// First-person camera position and orientation.
    pub camera: Camera,
    /// DOOM-style fire simulation state.
    fire: fire::Fire,
    /// GPU texture uploaded from [`fire::Fire::rgba`] each frame (`Rgba8Unorm`).
    fire_tex: wgpu::Texture,
    /// Bind group containing the fire texture and sampler.
    fire_bg: wgpu::BindGroup,
    /// Bind group for the fire effect's camera uniform.
    fire_cam_bg: wgpu::BindGroup,
    /// Vertex buffer for the fire quad (two triangles).
    fire_vb: wgpu::Buffer,
    /// Fire effect render pipeline.
    fire_pipeline: wgpu::RenderPipeline,
    /// Skybox geometry vertex buffer (6 faces x 6 vertices).
    sky_vb: wgpu::Buffer,
    /// Skybox face textures (kept alive; used by `skybox_face_bgs`).
    _skybox_textures: Vec<wgpu::Texture>,
    /// Per-face bind groups for the skybox textures.
    skybox_face_bgs: Vec<wgpu::BindGroup>,
    /// Sky hemisphere dome vertex buffer.
    sky_dome_vb: wgpu::Buffer,
    /// Number of vertices in the sky dome mesh.
    sky_dome_vertex_count: u32,
    /// Sky hemisphere dome render pipeline.
    sky_dome_pipeline: wgpu::RenderPipeline,
    /// When `true` renders the skybox; when `false` renders the hemisphere dome.
    sky_use_box: bool,
    /// Sky camera uniform buffer (rotation-only view matrix, no translation).
    sky_cam_buffer: wgpu::Buffer,
    /// Bind group for the sky camera uniform.
    sky_cam_bg: wgpu::BindGroup,
    /// Skybox (6-face) render pipeline.
    sky_pipeline: wgpu::RenderPipeline,
    /// Compass ring texture (kept alive; used by `comp_ring_bg`).
    _comp_ring_tex: wgpu::Texture,
    /// Compass arrow texture (kept alive; used by `comp_arrow_bg`).
    _comp_arrow_tex: wgpu::Texture,
    /// Bind group containing the compass ring texture and sampler.
    comp_ring_bg: wgpu::BindGroup,
    /// Bind group containing the compass arrow texture and sampler.
    comp_arrow_bg: wgpu::BindGroup,
    /// Vertex buffer for both compass quads.
    compass_vb: wgpu::Buffer,
    /// Compass HUD render pipeline.
    compass_pipeline: wgpu::RenderPipeline,
    /// Logo texture (kept alive; used by `logo_bg`).
    _logo_tex: wgpu::Texture,
    /// Bind group containing the logo texture and sampler.
    logo_bg: wgpu::BindGroup,
    /// Vertex buffer for the logo quad.
    logo_vb: wgpu::Buffer,
    /// Logo HUD render pipeline.
    logo_pipeline: wgpu::RenderPipeline,
    /// Flag uniform buffer: view-projection matrix and elapsed time.
    flag_uniform_buffer: wgpu::Buffer,
    /// Bind group for the flag uniform.
    flag_bg: wgpu::BindGroup,
    /// Flag texture (kept alive; used by `flag_tex_bg`).
    _flag_tex: wgpu::Texture,
    /// Bind group containing the flag texture and sampler.
    flag_tex_bg: wgpu::BindGroup,
    /// Flag geometry vertex buffer.
    flag_vb: wgpu::Buffer,
    /// Flag render pipeline.
    flag_pipeline: wgpu::RenderPipeline,
    /// App start time; elapsed seconds drive the flag wave animation.
    start_time: Instant,
    /// Discrete wave-equation water simulation state.
    water: water::Water,
    /// GPU texture uploaded from [`water::Water::pixels`] each frame.
    water_tex: wgpu::Texture,
    /// Bind group for the water effect's camera uniform.
    water_cam_bg: wgpu::BindGroup,
    /// Bind group containing the water height texture and sampler.
    water_height_bg: wgpu::BindGroup,
    /// Bind group containing the water floor texture and sampler.
    water_floor_bg: wgpu::BindGroup,
    /// Vertex buffer for the water quad.
    water_vb: wgpu::Buffer,
    /// Water effect render pipeline.
    water_pipeline: wgpu::RenderPipeline,
    /// Fractal Perlin-noise cloud simulation state.
    perlin: perlin::PerlinNoise,
    /// GPU texture uploaded from [`perlin::PerlinNoise::pixels`] each frame.
    perlin_tex: wgpu::Texture,
    /// Bind group for the Perlin-noise effect's camera uniform.
    perlin_cam_bg: wgpu::BindGroup,
    /// Bind group containing the Perlin-noise texture and sampler.
    perlin_tex_bg: wgpu::BindGroup,
    /// Vertex buffer for the Perlin-noise quad.
    perlin_vb: wgpu::Buffer,
    /// Perlin-noise cloud render pipeline.
    perlin_pipeline: wgpu::RenderPipeline,
    /// Billboard particle fountain simulation state.
    particles: particles::Particles,
    /// Procedurally generated Gaussian-blob particle sprite (kept alive).
    _particle_tex: wgpu::Texture,
    /// Bind group for the particle effect's camera uniform.
    particle_cam_bg: wgpu::BindGroup,
    /// Bind group containing the particle sprite texture and sampler.
    particle_tex_bg: wgpu::BindGroup,
    /// Vertex buffer for billboard particle quads (re-uploaded each frame).
    particle_vb: wgpu::Buffer,
    /// Particle render pipeline.
    particle_pipeline: wgpu::RenderPipeline,
    /// CPU-side scratch buffer filled by [`particles::Particles::fill_vertices`].
    particle_scratch: Vec<particles::Vertex>,
    /// Ping-pong textures for the texture-warp effect (kept alive).
    _warp_textures: [wgpu::Texture; 2],
    /// Views into the two warp ping-pong textures.
    warp_views: [wgpu::TextureView; 2],
    /// Index into `_warp_textures` of the texture currently being read (0 or 1).
    warp_active: usize,
    /// Bind groups for sampling each of the two warp textures.
    warp_tex_bgs: [wgpu::BindGroup; 2],
    /// Warp grid vertex buffer (randomised distortion mesh).
    warp_vb: wgpu::Buffer,
    /// Warp render pipeline (distort previous warp frame).
    warp_pipeline: wgpu::RenderPipeline,
    /// Vertex buffer for the fullscreen quad that displays the warp result.
    warp_display_vb: wgpu::Buffer,
    /// Xorshift32 RNG state for warp grid randomisation.
    warp_rng: u32,
    /// Timestamp of the previous frame, used to compute `dt`.
    last_update: Instant,
    /// Timestamp of the last FPS counter update.
    last_fps_tick: Instant,
    /// Frame count since [`last_fps_tick`](State::last_fps_tick).
    frame_count: u32,
}

impl State {
    /// Initialises all GPU resources, simulation state, and render pipelines.
    ///
    /// Performs async wgpu initialisation: creates the surface, adapter, device,
    /// queue, and surface configuration, then builds every pipeline, texture,
    /// buffer, and bind group needed for the scene and its six dynamic effects.
    ///
    /// # Panics
    ///
    /// Panics if wgpu cannot find a suitable GPU adapter or if any DDS texture
    /// asset cannot be loaded from disk.
    pub async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();

        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(Arc::clone(&window)).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .unwrap();

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::TEXTURE_COMPRESSION_BC,
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .unwrap();

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);

        let (depth_texture, depth_view) = make_depth_texture(&device, config.width, config.height);

        // Camera uniform
        let camera = Camera::new();
        let cam_uniform = camera.build_uniform(config.width as f32 / config.height as f32);
        let camera_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("camera"),
            contents: bytemuck::bytes_of(&cam_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let light_uniform = LightUniform {
            position: camera.position.to_array(),
            range: 10.0,
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [0.125, 0.125, 0.125, 1.0],
        };
        let light_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("light"),
            contents: bytemuck::bytes_of(&light_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let uniform_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scene bgl"),
            entries: &[uniform_entry(0), uniform_entry(1)],
        });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scene bg"),
            layout: &camera_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: light_buffer.as_entire_binding(),
                },
            ],
        });

        // Texture bind group layout + sampler
        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("tex sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let (floor_tex, floor_view) = load_dds(
            &device,
            &queue,
            "reference/Testanwendung/textures/new-floor.dds",
        );
        let (wall_tex, wall_view) = load_dds(
            &device,
            &queue,
            "reference/Testanwendung/textures/new-wall.dds",
        );
        let (ceil_tex, ceil_view) = load_dds(
            &device,
            &queue,
            "reference/Testanwendung/textures/new-ceiling.dds",
        );

        let make_tex_bg = |view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("tex bg"),
                layout: &tex_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&sampler),
                    },
                ],
            })
        };
        let floor_bg = make_tex_bg(&floor_view);
        let wall_bg = make_tex_bg(&wall_view);
        let ceil_bg = make_tex_bg(&ceil_view);

        // Toon ramp: 256x1, 3 hard bands (dark / mid / bright)
        #[cfg(feature = "toon")]
        let ramp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ramp bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                    count: None,
                },
            ],
        });

        #[cfg(feature = "toon")]
        let (toon_ramp, toon_ramp_view) = make_toon_ramp(&device, &queue);
        #[cfg(feature = "toon")]
        let ramp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ramp sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        #[cfg(feature = "toon")]
        let toon_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ramp bg"),
            layout: &ramp_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&toon_ramp_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&ramp_sampler),
                },
            ],
        });

        // Scene vertex buffer
        let vertices = scene::generate_scene();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("scene vb"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // Pipeline
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::SHADER.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pipeline layout"),
            #[cfg(not(feature = "toon"))]
            bind_group_layouts: &[Some(&camera_bgl), Some(&tex_bgl)],
            #[cfg(feature = "toon")]
            bind_group_layouts: &[Some(&camera_bgl), Some(&tex_bgl), Some(&ramp_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[scene::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Skybox: 6-face textured box, camera-centred, no depth write
        let sky_verts = generate_skybox(30.0);
        let sky_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky vb"),
            contents: bytemuck::cast_slice(&sky_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sky_cam_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky cam"),
            contents: bytemuck::bytes_of(&cam_uniform),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let sky_cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky cam bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let sky_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky cam bg"),
            layout: &sky_cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: sky_cam_buffer.as_entire_binding(),
            }],
        });
        let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::SKY_SHADER.into()),
        });
        let sky_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky pl layout"),
            bind_group_layouts: &[Some(&sky_cam_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });
        let (skybox_textures, skybox_face_bgs): (Vec<_>, Vec<_>) = (0..6)
            .map(|face| {
                let (tex, view) = make_sky_face(&device, &queue, face);
                let bg = make_tex_bg(&view);
                (tex, bg)
            })
            .unzip();
        let sky_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky pipeline"),
            layout: Some(&sky_pl_layout),
            vertex: wgpu::VertexState {
                module: &sky_shader,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[scene::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Sky dome (gradient, no texture - alternative to skybox)
        let dome_verts = generate_sky_sphere(32, 16, 30.0);
        let sky_dome_vertex_count = dome_verts.len() as u32;
        let sky_dome_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky dome vb"),
            contents: bytemuck::cast_slice(&dome_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let sky_dome_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sky dome shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::SKY_DOME_SHADER.into()),
        });
        let sky_dome_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky dome pl layout"),
            bind_group_layouts: &[Some(&sky_cam_bgl)],
            immediate_size: 0,
        });
        let sky_dome_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky dome pipeline"),
            layout: Some(&sky_dome_pl_layout),
            vertex: wgpu::VertexState {
                module: &sky_dome_shader,
                entry_point: Some("vs_dome"),
                compilation_options: Default::default(),
                buffers: &[scene::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &sky_dome_shader,
                entry_point: Some("fs_dome"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        println!("[1] toggle sky  (skybox)");

        // Fire effect
        let fire = fire::Fire::new();
        let fire_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fire"),
            size: wgpu::Extent3d {
                width: fire::W as u32,
                height: fire::H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let fire_view = fire_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Fire quad: x=1.5..5.5, y=0..2.5, z=-7.9, facing +Z (toward camera)
        let fn_ = [0.0f32, 0.0, 1.0];
        let fc = [1.0f32, 1.0, 1.0, 1.0];
        let fire_verts = [
            scene::Vertex {
                position: [1.5, 2.5, -7.9],
                normal: fn_,
                color: fc,
                uv: [0.0, 0.0],
            },
            scene::Vertex {
                position: [1.5, 0.0, -7.9],
                normal: fn_,
                color: fc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [5.5, 2.5, -7.9],
                normal: fn_,
                color: fc,
                uv: [1.0, 0.0],
            },
            scene::Vertex {
                position: [1.5, 0.0, -7.9],
                normal: fn_,
                color: fc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [5.5, 0.0, -7.9],
                normal: fn_,
                color: fc,
                uv: [1.0, 1.0],
            },
            scene::Vertex {
                position: [5.5, 2.5, -7.9],
                normal: fn_,
                color: fc,
                uv: [1.0, 0.0],
            },
        ];
        let fire_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fire vb"),
            contents: bytemuck::cast_slice(&fire_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // Fire pipeline: unlit, alpha blend, camera+tex only
        let fire_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fire shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::FIRE_SHADER.into()),
        });
        let fire_cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fire cam bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let fire_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fire tex bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let fire_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fire cam bg"),
            layout: &fire_cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let fire_bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fire tex bg"),
            layout: &fire_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&fire_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        let fire_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fire pl layout"),
            bind_group_layouts: &[Some(&fire_cam_bgl), Some(&fire_tex_bgl)],
            immediate_size: 0,
        });
        let fire_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fire pipeline"),
            layout: Some(&fire_pl_layout),
            vertex: wgpu::VertexState {
                module: &fire_shader,
                entry_point: Some("vs_fire"),
                compilation_options: Default::default(),
                buffers: &[scene::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &fire_shader,
                entry_point: Some("fs_fire"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let fire_bg = fire_bg2;

        // Compass HUD: ring (static) + arrow (rotates with -yaw)
        let (comp_ring_tex, comp_ring_view) =
            load_dds(&device, &queue, "reference-2/Test/textures/comp_rng.dds");
        let (comp_arrow_tex, comp_arrow_view) =
            load_dds(&device, &queue, "reference-2/Test/textures/comp_arr.dds");
        let comp_ring_bg = make_tex_bg(&comp_ring_view);
        let comp_arrow_bg = make_tex_bg(&comp_arrow_view);

        // Dynamic vertex buffer: 12 vertices (6 ring + 6 arrow), updated each frame
        let compass_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("compass vb"),
            size: (12 * std::mem::size_of::<Vertex2d>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let compass_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("compass shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::COMPASS_SHADER.into()),
        });
        let compass_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("compass pl layout"),
            bind_group_layouts: &[Some(&tex_bgl)],
            immediate_size: 0,
        });
        let compass_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("compass pipeline"),
            layout: Some(&compass_pl_layout),
            vertex: wgpu::VertexState {
                module: &compass_shader,
                entry_point: Some("vs_compass"),
                compilation_options: Default::default(),
                buffers: &[Vertex2d::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &compass_shader,
                entry_point: Some("fs_compass"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let logo_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("logo pipeline"),
            layout: Some(&compass_pl_layout),
            vertex: wgpu::VertexState {
                module: &compass_shader,
                entry_point: Some("vs_compass"),
                compilation_options: Default::default(),
                buffers: &[Vertex2d::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &compass_shader,
                entry_point: Some("fs_logo"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Engine logo: bottom-right corner, 184x65 px, alpha-blended
        let (logo_tex, logo_view) = load_dds(&device, &queue, "reference-2/ftb/logobig.dds");
        let logo_bg = make_tex_bg(&logo_view);
        let logo_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("logo vb"),
            size: (6 * std::mem::size_of::<Vertex2d>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Water effect: pool covering most of Room 1 floor
        let water = water::Water::new();
        let water_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("water height"),
            size: wgpu::Extent3d {
                width: water::W as u32,
                height: water::H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let water_tex_view = water_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let water_height_smp = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("water height smp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let water_cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water cam bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let water_height_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("water height bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let water_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water cam bg"),
            layout: &water_cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let water_height_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("water height bg"),
            layout: &water_height_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&water_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&water_height_smp),
                },
            ],
        });
        let water_floor_bg = make_tex_bg(&floor_view);
        // Water quad: flat pool at y=0.01 covering most of Room 1 (x=0.5..6.5, z=-1.5..-7.5)
        let wn = [0.0f32, 1.0, 0.0];
        let wc = [1.0f32; 4];
        let water_verts = [
            scene::Vertex {
                position: [0.5, 0.01, -1.5],
                normal: wn,
                color: wc,
                uv: [0.0, 0.0],
            },
            scene::Vertex {
                position: [6.5, 0.01, -1.5],
                normal: wn,
                color: wc,
                uv: [1.0, 0.0],
            },
            scene::Vertex {
                position: [0.5, 0.01, -7.5],
                normal: wn,
                color: wc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [6.5, 0.01, -1.5],
                normal: wn,
                color: wc,
                uv: [1.0, 0.0],
            },
            scene::Vertex {
                position: [6.5, 0.01, -7.5],
                normal: wn,
                color: wc,
                uv: [1.0, 1.0],
            },
            scene::Vertex {
                position: [0.5, 0.01, -7.5],
                normal: wn,
                color: wc,
                uv: [0.0, 1.0],
            },
        ];
        let water_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("water vb"),
            contents: bytemuck::cast_slice(&water_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("water shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::WATER_SHADER.into()),
        });
        let water_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("water pl layout"),
            bind_group_layouts: &[
                Some(&water_cam_bgl),
                Some(&water_height_bgl),
                Some(&tex_bgl),
            ],
            immediate_size: 0,
        });
        let water_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("water pipeline"),
            layout: Some(&water_pl_layout),
            vertex: wgpu::VertexState {
                module: &water_shader,
                entry_point: Some("vs_water"),
                compilation_options: Default::default(),
                buffers: &[scene::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &water_shader,
                entry_point: Some("fs_water"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Flag effect: logo texture warped by sin waves on west wall of Room 1
        let (flag_tex, flag_tex_view) = load_dds(&device, &queue, "reference-2/ftb/logobig.dds");
        let flag_tex_bg = make_tex_bg(&flag_tex_view);
        let flag_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("flag bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let flag_initial = FlagUniform {
            view_proj: cam_uniform.view_proj,
            time: 0.0,
            _pad: [0.0; 3],
        };
        let flag_uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flag uniform"),
            contents: bytemuck::bytes_of(&flag_initial),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let flag_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("flag bg"),
            layout: &flag_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: flag_uniform_buffer.as_entire_binding(),
            }],
        });
        // Flag quad: east wall (x=0), facing +X into room, y=0.3..2.7, z=-1.5..-5.5
        // When viewer faces this wall (looking -X), right = -Z, so z=-1.5 is left (u=0),
        // z=-5.5 is right (u=1). CCW winding: tl, bl, tr | bl, br, tr.
        let fn_ = [1.0f32, 0.0, 0.0];
        let fc = [1.0f32, 1.0, 1.0, 1.0];
        let flag_verts = [
            scene::Vertex {
                position: [0.05, 2.7, -1.5],
                normal: fn_,
                color: fc,
                uv: [0.0, 0.0],
            },
            scene::Vertex {
                position: [0.05, 0.3, -1.5],
                normal: fn_,
                color: fc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [0.05, 2.7, -5.5],
                normal: fn_,
                color: fc,
                uv: [1.0, 0.0],
            },
            scene::Vertex {
                position: [0.05, 0.3, -1.5],
                normal: fn_,
                color: fc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [0.05, 0.3, -5.5],
                normal: fn_,
                color: fc,
                uv: [1.0, 1.0],
            },
            scene::Vertex {
                position: [0.05, 2.7, -5.5],
                normal: fn_,
                color: fc,
                uv: [1.0, 0.0],
            },
        ];
        let flag_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("flag vb"),
            contents: bytemuck::cast_slice(&flag_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let flag_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("flag shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::FLAG_SHADER.into()),
        });
        let flag_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("flag pl layout"),
            bind_group_layouts: &[Some(&flag_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });
        let flag_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("flag pipeline"),
            layout: Some(&flag_pl_layout),
            vertex: wgpu::VertexState {
                module: &flag_shader,
                entry_point: Some("vs_flag"),
                compilation_options: Default::default(),
                buffers: &[scene::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &flag_shader,
                entry_point: Some("fs_flag"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Perlin noise effect: animated cloud texture on Room 1 ceiling
        let perlin = perlin::PerlinNoise::new();
        let perlin_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("perlin"),
            size: wgpu::Extent3d {
                width: perlin::W as u32,
                height: perlin::H as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let perlin_tex_view = perlin_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let perlin_cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("perlin cam bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let perlin_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("perlin cam bg"),
            layout: &perlin_cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let perlin_tex_bg = make_tex_bg(&perlin_tex_view);
        // Ceiling quad at y=2.99, x=0.5..6.5, z=-1.5..-7.5. Normal -Y (CCW from below).
        let pn = [0.0f32, -1.0, 0.0];
        let pc = [1.0f32; 4];
        let perlin_verts = [
            scene::Vertex {
                position: [0.5, 2.99, -1.5],
                normal: pn,
                color: pc,
                uv: [0.0, 0.0],
            },
            scene::Vertex {
                position: [0.5, 2.99, -7.5],
                normal: pn,
                color: pc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [6.5, 2.99, -1.5],
                normal: pn,
                color: pc,
                uv: [1.0, 0.0],
            },
            scene::Vertex {
                position: [0.5, 2.99, -7.5],
                normal: pn,
                color: pc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [6.5, 2.99, -7.5],
                normal: pn,
                color: pc,
                uv: [1.0, 1.0],
            },
            scene::Vertex {
                position: [6.5, 2.99, -1.5],
                normal: pn,
                color: pc,
                uv: [1.0, 0.0],
            },
        ];
        let perlin_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("perlin vb"),
            contents: bytemuck::cast_slice(&perlin_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let perlin_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("perlin shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::PERLIN_SHADER.into()),
        });
        let perlin_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("perlin pl layout"),
            bind_group_layouts: &[Some(&perlin_cam_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });
        let perlin_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("perlin pipeline"),
            layout: Some(&perlin_pl_layout),
            vertex: wgpu::VertexState {
                module: &perlin_shader,
                entry_point: Some("vs_perlin"),
                compilation_options: Default::default(),
                buffers: &[scene::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &perlin_shader,
                entry_point: Some("fs_perlin"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Particle system: sparks above the fire
        let particles = particles::Particles::new([3.5, 2.0, -7.5]);
        let (particle_tex, particle_tex_view) = make_particle_sprite(&device, &queue);
        let particle_cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle cam bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let particle_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("particle tex bgl"),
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let particle_cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle cam bg"),
            layout: &particle_cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buffer.as_entire_binding(),
            }],
        });
        let particle_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("particle smp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let particle_tex_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("particle tex bg"),
            layout: &particle_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&particle_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&particle_sampler),
                },
            ],
        });
        let particle_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle vb"),
            size: (particles::MAX * 6 * std::mem::size_of::<particles::Vertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let particle_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("particle shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::PARTICLE_SHADER.into()),
        });
        let particle_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("particle pl layout"),
            bind_group_layouts: &[Some(&particle_cam_bgl), Some(&particle_tex_bgl)],
            immediate_size: 0,
        });
        let particle_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("particle pipeline"),
            layout: Some(&particle_pl_layout),
            vertex: wgpu::VertexState {
                module: &particle_shader,
                entry_point: Some("vs_particle"),
                compilation_options: Default::default(),
                buffers: &[particles::Vertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &particle_shader,
                entry_point: Some("fs_particle"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // Texture warp effect: ping-pong render-to-texture with CPU jitter grid
        const WARP_SIZE: u32 = 256;
        let warp_textures: [wgpu::Texture; 2] = std::array::from_fn(|_| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("warp tex"),
                size: wgpu::Extent3d {
                    width: WARP_SIZE,
                    height: WARP_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        });
        let warp_init: Vec<u8> = (0..(WARP_SIZE * WARP_SIZE) as usize)
            .flat_map(|i| {
                let x = (i % WARP_SIZE as usize) as u32;
                let y = (i / WARP_SIZE as usize) as u32;
                [
                    (x * 255 / (WARP_SIZE - 1)) as u8,
                    (y * 255 / (WARP_SIZE - 1)) as u8,
                    178u8,
                    255u8,
                ]
            })
            .collect();
        for tex in &warp_textures {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &warp_init,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(WARP_SIZE * 4),
                    rows_per_image: Some(WARP_SIZE),
                },
                wgpu::Extent3d {
                    width: WARP_SIZE,
                    height: WARP_SIZE,
                    depth_or_array_layers: 1,
                },
            );
        }
        let warp_views: [wgpu::TextureView; 2] = std::array::from_fn(|i| {
            warp_textures[i].create_view(&wgpu::TextureViewDescriptor::default())
        });
        let warp_tex_bgs: [wgpu::BindGroup; 2] =
            std::array::from_fn(|i| make_tex_bg(&warp_views[i]));
        let warp_vb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("warp vb"),
            size: (WARP_VERT_COUNT * std::mem::size_of::<Vertex2d>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let warp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("warp shader"),
            source: wgpu::ShaderSource::Wgsl(shaders::WARP_SHADER.into()),
        });
        let warp_pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp pl layout"),
            bind_group_layouts: &[Some(&tex_bgl)],
            immediate_size: 0,
        });
        let warp_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("warp pipeline"),
            layout: Some(&warp_pl_layout),
            vertex: wgpu::VertexState {
                module: &warp_shader,
                entry_point: Some("vs_warp"),
                compilation_options: Default::default(),
                buffers: &[Vertex2d::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &warp_shader,
                entry_point: Some("fs_warp"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        // Display quad: south wall (z=-1), slightly inside room, facing -Z into room.
        // Camera looks +Z to see this wall -> camera_right=-X -> winding is TL,TR,BL (not TL,BL,TR).
        let wn = [0.0f32, 0.0, -1.0];
        let wc = [1.0f32; 4];
        let warp_display_verts = [
            scene::Vertex {
                position: [2.0, 2.5, -1.1],
                normal: wn,
                color: wc,
                uv: [0.0, 0.0],
            },
            scene::Vertex {
                position: [5.0, 2.5, -1.1],
                normal: wn,
                color: wc,
                uv: [1.0, 0.0],
            },
            scene::Vertex {
                position: [2.0, 0.5, -1.1],
                normal: wn,
                color: wc,
                uv: [0.0, 1.0],
            },
            scene::Vertex {
                position: [5.0, 2.5, -1.1],
                normal: wn,
                color: wc,
                uv: [1.0, 0.0],
            },
            scene::Vertex {
                position: [5.0, 0.5, -1.1],
                normal: wn,
                color: wc,
                uv: [1.0, 1.0],
            },
            scene::Vertex {
                position: [2.0, 0.5, -1.1],
                normal: wn,
                color: wc,
                uv: [0.0, 1.0],
            },
        ];
        let warp_display_vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("warp display vb"),
            contents: bytemuck::cast_slice(&warp_display_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });

        Self {
            window,
            surface,
            device,
            queue,
            config,
            depth_texture,
            depth_view,
            pipeline,
            vertex_buffer,
            camera_buffer,
            light_buffer,
            camera_bind_group,
            #[cfg(feature = "toon")]
            _toon_ramp: toon_ramp,
            #[cfg(feature = "toon")]
            toon_bg,
            _floor_tex: floor_tex,
            _wall_tex: wall_tex,
            _ceil_tex: ceil_tex,
            floor_bg,
            wall_bg,
            ceil_bg,
            camera,
            fire,
            fire_tex,
            fire_bg,
            fire_cam_bg,
            fire_vb,
            fire_pipeline,
            sky_vb,
            _skybox_textures: skybox_textures,
            skybox_face_bgs,
            sky_dome_vb,
            sky_dome_vertex_count,
            sky_dome_pipeline,
            sky_use_box: true,
            sky_cam_buffer,
            sky_cam_bg,
            sky_pipeline,
            _comp_ring_tex: comp_ring_tex,
            _comp_arrow_tex: comp_arrow_tex,
            comp_ring_bg,
            comp_arrow_bg,
            compass_vb,
            compass_pipeline,
            _logo_tex: logo_tex,
            logo_bg,
            logo_vb,
            logo_pipeline,
            flag_uniform_buffer,
            flag_bg,
            _flag_tex: flag_tex,
            flag_tex_bg,
            flag_vb,
            flag_pipeline,
            start_time: Instant::now(),
            perlin,
            perlin_tex,
            perlin_cam_bg,
            perlin_tex_bg,
            perlin_vb,
            perlin_pipeline,
            water,
            water_tex,
            water_cam_bg,
            water_height_bg,
            water_floor_bg,
            water_vb,
            water_pipeline,
            particles,
            _particle_tex: particle_tex,
            particle_cam_bg,
            particle_tex_bg,
            particle_vb,
            particle_pipeline,
            particle_scratch: Vec::with_capacity(particles::MAX * 6),
            _warp_textures: warp_textures,
            warp_views,
            warp_active: 0,
            warp_tex_bgs,
            warp_vb,
            warp_pipeline,
            warp_display_vb,
            warp_rng: 0x1234_5678,
            last_update: Instant::now(),
            last_fps_tick: Instant::now(),
            frame_count: 0,
        }
    }

    /// Handles window resize: reconfigures the surface and recreates the depth texture.
    ///
    /// No-ops if either dimension is zero (minimised window).
    pub fn resize(&mut self, size: winit::dpi::PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        (self.depth_texture, self.depth_view) =
            make_depth_texture(&self.device, size.width, size.height);
    }

    /// Toggles between the hemisphere sky dome and the 6-face skybox.
    ///
    /// Prints the new mode to stdout.
    pub fn toggle_sky(&mut self) {
        self.sky_use_box = !self.sky_use_box;
        println!(
            "[1] sky: {}",
            if self.sky_use_box { "skybox" } else { "dome" }
        );
    }

    /// Advances all simulations and renders a full frame.
    ///
    /// Per-frame steps:
    /// 1. Compute `dt` from [`last_update`](State::last_update).
    /// 2. Update the camera via keyboard input.
    /// 3. Upload camera, light, and flag uniforms.
    /// 4. Tick simulations and upload textures/vertices: [`water::Water`],
    ///    [`perlin::PerlinNoise`], [`particles::Particles`], [`fire::Fire`].
    /// 5. Build a wgpu command encoder and record all render passes in order.
    /// 6. Submit the command encoder; present the swapchain frame.
    /// 7. Emit FPS to stdout once per 50 frames.
    pub fn render(&mut self, keys: &HashSet<KeyCode>) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_update).as_secs_f32().min(0.1);
        self.last_update = now;

        camera::update_camera(&mut self.camera, keys, dt);

        let aspect = self.config.width as f32 / self.config.height as f32;
        let cam_uniform = self.camera.build_uniform(aspect);
        self.queue
            .write_buffer(&self.camera_buffer, 0, bytemuck::bytes_of(&cam_uniform));

        let flag_uniform = FlagUniform {
            view_proj: cam_uniform.view_proj,
            time: self.start_time.elapsed().as_secs_f32(),
            _pad: [0.0; 3],
        };
        self.queue.write_buffer(
            &self.flag_uniform_buffer,
            0,
            bytemuck::bytes_of(&flag_uniform),
        );

        let sky_uniform = self.camera.build_sky_uniform(aspect);
        self.queue
            .write_buffer(&self.sky_cam_buffer, 0, bytemuck::bytes_of(&sky_uniform));

        let light_uniform = LightUniform {
            position: self.camera.position.to_array(),
            range: 10.0,
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [0.125, 0.125, 0.125, 1.0],
        };
        self.queue
            .write_buffer(&self.light_buffer, 0, bytemuck::bytes_of(&light_uniform));

        self.water.update(dt);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.water_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.water.pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(water::W as u32),
                rows_per_image: Some(water::H as u32),
            },
            wgpu::Extent3d {
                width: water::W as u32,
                height: water::H as u32,
                depth_or_array_layers: 1,
            },
        );

        self.perlin.update(dt);
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.perlin_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.perlin.pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(perlin::W as u32 * 4),
                rows_per_image: Some(perlin::H as u32),
            },
            wgpu::Extent3d {
                width: perlin::W as u32,
                height: perlin::H as u32,
                depth_or_array_layers: 1,
            },
        );

        let cam_right = self.camera.right().to_array();
        let cam_up = [0.0f32, 1.0, 0.0];
        self.particles.update(dt);
        self.particles
            .fill_vertices(cam_right, cam_up, &mut self.particle_scratch);
        if !self.particle_scratch.is_empty() {
            self.queue.write_buffer(
                &self.particle_vb,
                0,
                bytemuck::cast_slice(&self.particle_scratch),
            );
        }

        self.fire.update();
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.fire_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &self.fire.rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(fire::W as u32 * 4),
                rows_per_image: Some(fire::H as u32),
            },
            wgpu::Extent3d {
                width: fire::W as u32,
                height: fire::H as u32,
                depth_or_array_layers: 1,
            },
        );

        let output = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) => t,
            wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                self.surface.configure(&self.device, &self.config);
                t
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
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
                label: Some("frame"),
            });

        // Warp render-to-texture pass
        {
            let warp_grid = make_warp_grid(&mut self.warp_rng);
            self.queue
                .write_buffer(&self.warp_vb, 0, bytemuck::cast_slice(&warp_grid));
            let dst = 1 - self.warp_active;
            let mut warp_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("warp pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.warp_views[dst],
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            warp_pass.set_pipeline(&self.warp_pipeline);
            warp_pass.set_bind_group(0, &self.warp_tex_bgs[self.warp_active], &[]);
            warp_pass.set_vertex_buffer(0, self.warp_vb.slice(..));
            warp_pass.draw(0..WARP_VERT_COUNT as u32, 0..1);
            self.warp_active = dst;
        }

        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.604,
                            g: 0.604,
                            b: 0.604,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            pass.set_bind_group(0, &self.sky_cam_bg, &[]);
            if self.sky_use_box {
                pass.set_pipeline(&self.sky_pipeline);
                pass.set_vertex_buffer(0, self.sky_vb.slice(..));
                for (i, bg) in self.skybox_face_bgs.iter().enumerate() {
                    pass.set_bind_group(1, bg, &[]);
                    let base = (i * 6) as u32;
                    pass.draw(base..base + 6, 0..1);
                }
            } else {
                pass.set_pipeline(&self.sky_dome_pipeline);
                pass.set_vertex_buffer(0, self.sky_dome_vb.slice(..));
                pass.draw(0..self.sky_dome_vertex_count, 0..1);
            }

            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.camera_bind_group, &[]);
            #[cfg(feature = "toon")]
            pass.set_bind_group(2, &self.toon_bg, &[]);
            pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));

            pass.set_bind_group(1, &self.floor_bg, &[]);
            pass.draw(scene::FLOOR_RANGE, 0..1);

            pass.set_bind_group(1, &self.wall_bg, &[]);
            pass.draw(scene::WALL_RANGE, 0..1);

            pass.set_bind_group(1, &self.ceil_bg, &[]);
            pass.draw(scene::CEILING_RANGE, 0..1);

            pass.set_pipeline(&self.perlin_pipeline);
            pass.set_bind_group(0, &self.perlin_cam_bg, &[]);
            pass.set_bind_group(1, &self.perlin_tex_bg, &[]);
            pass.set_vertex_buffer(0, self.perlin_vb.slice(..));
            pass.draw(0..6, 0..1);

            pass.set_pipeline(&self.water_pipeline);
            pass.set_bind_group(0, &self.water_cam_bg, &[]);
            pass.set_bind_group(1, &self.water_height_bg, &[]);
            pass.set_bind_group(2, &self.water_floor_bg, &[]);
            pass.set_vertex_buffer(0, self.water_vb.slice(..));
            pass.draw(0..6, 0..1);

            pass.set_pipeline(&self.flag_pipeline);
            pass.set_bind_group(0, &self.flag_bg, &[]);
            pass.set_bind_group(1, &self.flag_tex_bg, &[]);
            pass.set_vertex_buffer(0, self.flag_vb.slice(..));
            pass.draw(0..6, 0..1);

            pass.set_pipeline(&self.fire_pipeline);
            pass.set_bind_group(0, &self.fire_cam_bg, &[]);
            pass.set_bind_group(1, &self.fire_bg, &[]);
            pass.set_vertex_buffer(0, self.fire_vb.slice(..));
            pass.draw(0..6, 0..1);

            if !self.particle_scratch.is_empty() {
                let count = self.particle_scratch.len() as u32;
                pass.set_pipeline(&self.particle_pipeline);
                pass.set_bind_group(0, &self.particle_cam_bg, &[]);
                pass.set_bind_group(1, &self.particle_tex_bg, &[]);
                pass.set_vertex_buffer(0, self.particle_vb.slice(..));
                pass.draw(0..count, 0..1);
            }

            pass.set_pipeline(&self.perlin_pipeline);
            pass.set_bind_group(0, &self.perlin_cam_bg, &[]);
            pass.set_bind_group(1, &self.warp_tex_bgs[self.warp_active], &[]);
            pass.set_vertex_buffer(0, self.warp_display_vb.slice(..));
            pass.draw(0..6, 0..1);

            let w = self.config.width as f32;
            let h = self.config.height as f32;
            let cx = w - 74.0;
            let cy = 74.0;
            let ring = compass_quad(cx, cy, 64.0, 0.0, w, h);
            let arrow = compass_quad(cx, cy, 64.0, -self.camera.yaw, w, h);
            let mut verts = [Vertex2d {
                pos: [0.0; 2],
                uv: [0.0; 2],
            }; 12];
            verts[..6].copy_from_slice(&ring);
            verts[6..].copy_from_slice(&arrow);
            self.queue
                .write_buffer(&self.compass_vb, 0, bytemuck::cast_slice(&verts));

            pass.set_pipeline(&self.compass_pipeline);
            pass.set_vertex_buffer(0, self.compass_vb.slice(..));
            pass.set_bind_group(0, &self.comp_ring_bg, &[]);
            pass.draw(0..6, 0..1);
            pass.set_bind_group(0, &self.comp_arrow_bg, &[]);
            pass.draw(6..12, 0..1);

            // Logo: 184x65 px, bottom-right corner with 20 px margin, 75% opacity
            let logo = rect_quad(w - 112.0, h - 52.5, 92.0, 32.5, w, h);
            self.queue
                .write_buffer(&self.logo_vb, 0, bytemuck::cast_slice(&logo));
            pass.set_pipeline(&self.logo_pipeline);
            pass.set_bind_group(0, &self.logo_bg, &[]);
            pass.set_vertex_buffer(0, self.logo_vb.slice(..));
            pass.draw(0..6, 0..1);
        }

        self.queue.submit([encoder.finish()]);
        output.present();

        // Update title every 50 frames - mirrors original behaviour.
        self.frame_count += 1;
        if self.frame_count == 50 {
            let fps = 50.0 / self.last_fps_tick.elapsed().as_secs_f32();
            let pos = self.camera.position;
            self.window.set_title(&format!(
                "vscope-rs (build {BUILD}) - {fps:.1} FPS  ({:.1}, {:.1}, {:.1})",
                pos.x, pos.y, pos.z,
            ));
            self.frame_count = 0;
            self.last_fps_tick = Instant::now();
        }
    }
}

/// Generates a procedural 16x16 Gaussian-blob sprite for billboard particles.
///
/// Each pixel alpha = `exp(-3 * (dx^2 + dy^2)) * 255`, where dx/dy are
/// normalised distances from the centre in `[-1, 1]`. RGB is always white.
/// Uploaded to a `Rgba8Unorm` GPU texture.
fn make_particle_sprite(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    const S: u32 = 16;
    let mut pixels = [0u8; S as usize * S as usize * 4];
    for y in 0..S as usize {
        for x in 0..S as usize {
            let dx = (x as f32 - (S as f32 - 1.0) * 0.5) / ((S as f32 - 1.0) * 0.5);
            let dy = (y as f32 - (S as f32 - 1.0) * 0.5) / ((S as f32 - 1.0) * 0.5);
            let a = ((-3.0 * (dx * dx + dy * dy)).exp() * 255.0) as u8;
            let i = (y * S as usize + x) * 4;
            pixels[i] = 255;
            pixels[i + 1] = 255;
            pixels[i + 2] = 255;
            pixels[i + 3] = a;
        }
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("particle sprite"),
        size: wgpu::Extent3d {
            width: S,
            height: S,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(S * 4),
            rows_per_image: Some(S),
        },
        wgpu::Extent3d {
            width: S,
            height: S,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Creates a `Depth32Float` texture and view at the given dimensions.
fn make_depth_texture(device: &wgpu::Device, w: u32, h: u32) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Creates a 256-pixel wide toon-shading ramp texture.
///
/// Three flat bands: `[0, 0.25)` -> 30, `[0.25, 0.6)` -> 140, `[0.6, 1.0]` -> 255.
#[cfg(feature = "toon")]
fn make_toon_ramp(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (wgpu::Texture, wgpu::TextureView) {
    const W: u32 = 256;
    let mut pixels = [0u8; W as usize * 4];
    for i in 0..W as usize {
        let t = i as f32 / 255.0;
        let v: u8 = if t < 0.25 {
            30
        } else if t < 0.6 {
            140
        } else {
            255
        };
        pixels[i * 4] = v;
        pixels[i * 4 + 1] = v;
        pixels[i * 4 + 2] = v;
        pixels[i * 4 + 3] = 255;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("toon ramp"),
        size: wgpu::Extent3d {
            width: W,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(W * 4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: W,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Loads a DDS texture from `path` into a wgpu GPU texture.
///
/// Supports DXT1 (`Bc1RgbaUnormSrgb`), DXT2/DXT3 (`Bc2RgbaUnorm`), and
/// DXT4/DXT5 (`Bc3RgbaUnorm`). Reads only mip level 0.
///
/// # Panics
///
/// Panics if the file cannot be read, is not a valid DDS file, or uses an
/// unsupported FourCC format.
fn load_dds(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let data = std::fs::read(path).unwrap_or_else(|e| panic!("cannot open {path}: {e}"));
    assert!(data.starts_with(b"DDS "), "not a DDS file: {path}");
    // DDS header: offset 12=height, 16=width, 84..88=fourcc, 128=pixel data
    let height = u32::from_le_bytes(data[12..16].try_into().unwrap());
    let width = u32::from_le_bytes(data[16..20].try_into().unwrap());
    let fourcc = &data[84..88];
    let pixel_data = &data[128..];

    let (format, bytes_per_block) = match fourcc {
        b"DXT1" => (wgpu::TextureFormat::Bc1RgbaUnormSrgb, 8u32),
        b"DXT2" | b"DXT3" => (wgpu::TextureFormat::Bc2RgbaUnorm, 16u32),
        b"DXT4" | b"DXT5" => (wgpu::TextureFormat::Bc3RgbaUnorm, 16u32),
        _ => panic!(
            "unsupported DDS fourcc {:?} in {path}",
            std::str::from_utf8(fourcc)
        ),
    };
    let blocks_wide = width.div_ceil(4);
    let blocks_high = height.div_ceil(4);
    let bytes_per_row = blocks_wide * bytes_per_block;
    let mip0_bytes = (bytes_per_row * blocks_high) as usize;

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(path),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixel_data[..mip0_bytes],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(blocks_high),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Generates a UV sphere mesh for the sky hemisphere with `edges` longitude
/// slices and `rows` latitude bands above and below the equator.
///
/// Returns `rows*2 * edges * 6` vertices. Used by the sky dome render pass.
fn generate_sky_sphere(edges: usize, rows: usize, radius: f32) -> Vec<scene::Vertex> {
    use std::f32::consts::PI;
    let total = rows * 2;
    let sh = 2.0 * PI / edges as f32;
    let sv = (PI / 2.0) / rows as f32;
    let cols = edges + 1;
    let mut p = vec![[0.0f32; 3]; (total + 1) * cols];
    for row in 1..total {
        let av = sv * row as f32 - sv * rows as f32;
        for e in 0..=edges {
            let ah = sh * e as f32;
            p[row * cols + e] = [ah.cos() * av.cos(), av.sin(), ah.sin() * av.cos()];
        }
    }
    for v in p.iter_mut().take(edges + 1) {
        *v = [0.0, -1.0, 0.0];
    }
    for v in p[total * cols..].iter_mut().take(edges + 1) {
        *v = [0.0, 1.0, 0.0];
    }
    let v = |q: [f32; 3]| scene::Vertex {
        position: [q[0] * radius, q[1] * radius, q[2] * radius],
        normal: [0.0; 3],
        color: [1.0; 4],
        uv: [0.0; 2],
    };
    let mut verts = Vec::with_capacity(total * edges * 6);
    for row in 0..total {
        for e in 0..edges {
            let (bl, br) = (p[row * cols + e], p[row * cols + e + 1]);
            let (tl, tr) = (p[(row + 1) * cols + e], p[(row + 1) * cols + e + 1]);
            verts.extend_from_slice(&[v(tl), v(bl), v(br), v(tl), v(br), v(tr)]);
        }
    }
    verts
}

/// Generates a cube (skybox) mesh with half-extent `s`.
///
/// Returns 36 vertices (6 faces x 6). Face order: +Z, +X, -Z, -X, +Y, -Y.
fn generate_skybox(s: f32) -> Vec<scene::Vertex> {
    let mut verts = Vec::with_capacity(36);
    let face = |pts: [[f32; 5]; 4], vs: &mut Vec<scene::Vertex>| {
        let v = |p: [f32; 5]| scene::Vertex {
            position: [p[0], p[1], p[2]],
            normal: [0.0; 3],
            color: [1.0; 4],
            uv: [p[3], p[4]],
        };
        let [v0, v1, v2, v3] = [v(pts[0]), v(pts[1]), v(pts[2]), v(pts[3])];
        vs.extend_from_slice(&[v0, v1, v2, v2, v1, v3]);
    };
    face(
        [
            [-s, -s, s, 0.0, 1.0],
            [-s, s, s, 0.0, 0.0],
            [s, -s, s, 1.0, 1.0],
            [s, s, s, 1.0, 0.0],
        ],
        &mut verts,
    ); // Front +Z
    face(
        [
            [s, -s, s, 0.0, 1.0],
            [s, s, s, 0.0, 0.0],
            [s, -s, -s, 1.0, 1.0],
            [s, s, -s, 1.0, 0.0],
        ],
        &mut verts,
    ); // Right +X
    face(
        [
            [s, -s, -s, 0.0, 1.0],
            [s, s, -s, 0.0, 0.0],
            [-s, -s, -s, 1.0, 1.0],
            [-s, s, -s, 1.0, 0.0],
        ],
        &mut verts,
    ); // Back  -Z
    face(
        [
            [-s, -s, -s, 0.0, 1.0],
            [-s, s, -s, 0.0, 0.0],
            [-s, -s, s, 1.0, 1.0],
            [-s, s, s, 1.0, 0.0],
        ],
        &mut verts,
    ); // Left  -X
    face(
        [
            [-s, s, s, 0.0, 1.0],
            [-s, s, -s, 0.0, 0.0],
            [s, s, s, 1.0, 1.0],
            [s, s, -s, 1.0, 0.0],
        ],
        &mut verts,
    ); // Top   +Y
    face(
        [
            [-s, -s, -s, 0.0, 1.0],
            [-s, -s, s, 0.0, 0.0],
            [s, -s, -s, 1.0, 1.0],
            [s, -s, s, 1.0, 0.0],
        ],
        &mut verts,
    ); // Bot   -Y
    verts
}

/// Generates a 64x64 procedural sky face texture for face index `face`.
///
/// Face 4 (top) is solid blue; face 5 (bottom) is near-black; all others
/// are a vertical gradient from horizon blue to zenith light-blue.
fn make_sky_face(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    face: usize,
) -> (wgpu::Texture, wgpu::TextureView) {
    const S: u32 = 64;
    let mut pixels = vec![0u8; S as usize * S as usize * 4];
    for y in 0..S as usize {
        for x in 0..S as usize {
            let t = y as f32 / (S as f32 - 1.0);
            let (r, g, b) = match face {
                4 => (38u8, 89, 204),
                5 => (25u8, 25, 30),
                _ => (
                    (76.0 + (191.0 - 76.0) * t) as u8,
                    (140.0 + (216.0 - 140.0) * t) as u8,
                    (229.0 + (242.0 - 229.0) * t) as u8,
                ),
            };
            let i = (y * S as usize + x) * 4;
            pixels[i] = r;
            pixels[i + 1] = g;
            pixels[i + 2] = b;
            pixels[i + 3] = 255;
        }
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sky face"),
        size: wgpu::Extent3d {
            width: S,
            height: S,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(S * 4),
            rows_per_image: Some(S),
        },
        wgpu::Extent3d {
            width: S,
            height: S,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// Builds a 2-D axis-aligned quad centred at `(cx, cy)` with half-extents
/// `(hw, hh)` in pixel space, converted to NDC for a `w x h` viewport.
///
/// Returns 6 vertices (two CCW triangles).
fn rect_quad(cx: f32, cy: f32, hw: f32, hh: f32, w: f32, h: f32) -> [Vertex2d; 6] {
    let ndc = |x: f32, y: f32| -> [f32; 2] { [(cx + x) / w * 2.0 - 1.0, 1.0 - (cy + y) / h * 2.0] };
    let tl = Vertex2d {
        pos: ndc(-hw, -hh),
        uv: [0.0, 0.0],
    };
    let tr = Vertex2d {
        pos: ndc(hw, -hh),
        uv: [1.0, 0.0],
    };
    let br = Vertex2d {
        pos: ndc(hw, hh),
        uv: [1.0, 1.0],
    };
    let bl = Vertex2d {
        pos: ndc(-hw, hh),
        uv: [0.0, 1.0],
    };
    [tl, bl, tr, bl, br, tr]
}

/// Builds a 2-D square quad centred at `(cx, cy)` with half-extent `half`,
/// rotated by `angle` radians, for a `w x h` viewport.
///
/// Used for the compass arrow (rotates to face north).
fn compass_quad(cx: f32, cy: f32, half: f32, angle: f32, w: f32, h: f32) -> [Vertex2d; 6] {
    let (ca, sa) = (angle.cos(), angle.sin());
    let rot = |x: f32, y: f32| -> (f32, f32) { (x * ca - y * sa, x * sa + y * ca) };
    let ndc = |x: f32, y: f32| -> [f32; 2] { [(cx + x) / w * 2.0 - 1.0, 1.0 - (cy + y) / h * 2.0] };
    let (x0, y0) = rot(-half, -half);
    let tl = Vertex2d {
        pos: ndc(x0, y0),
        uv: [0.0, 0.0],
    };
    let (x1, y1) = rot(half, -half);
    let tr = Vertex2d {
        pos: ndc(x1, y1),
        uv: [1.0, 0.0],
    };
    let (x2, y2) = rot(half, half);
    let br = Vertex2d {
        pos: ndc(x2, y2),
        uv: [1.0, 1.0],
    };
    let (x3, y3) = rot(-half, half);
    let bl = Vertex2d {
        pos: ndc(x3, y3),
        uv: [0.0, 1.0],
    };
    [tl, bl, tr, bl, br, tr]
}

/// Xorshift32 RNG that returns a value in `[lo, hi]`.
///
/// Uses the `(13, 17, 5)` maximal-period triplet. Used for warp grid
/// jitter offsets.
fn xwrand(rng: &mut u32, lo: i32, hi: i32) -> i32 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 17;
    *rng ^= *rng << 5;
    let range = (hi - lo + 1) as u32;
    lo + (*rng % range) as i32
}

/// Generates a randomised `WARP_G x WARP_G` distortion mesh for the warp effect.
///
/// Each vertex has a screen-space NDC position on the regular grid plus a
/// slightly jittered UV coordinate. The per-cell quads form a mesh that
/// samples the previous warp frame at a slightly different location, creating
/// a persistent shimmering warp effect.
fn make_warp_grid(rng: &mut u32) -> Vec<Vertex2d> {
    const G: usize = WARP_G;
    let mut grid = vec![[0.0f32; 4]; G * G];
    for y in 0..G {
        for x in 0..G {
            let px = (x as f32 / (G - 1) as f32) * 2.0 - 1.0;
            let py = ((G - 1 - y) as f32 / (G - 1) as f32) * 2.0 - 1.0;
            let tu =
                x as f32 / (G - 1) as f32 + xwrand(rng, -75, 11) as f32 / 50.0 / G as f32 * 2.0;
            let tv =
                y as f32 / (G - 1) as f32 + xwrand(rng, -75, 11) as f32 / 50.0 / G as f32 * 2.0;
            grid[y * G + x] = [px, py, tu, tv];
        }
    }
    let mut verts = Vec::with_capacity(WARP_VERT_COUNT);
    for y in 0..G - 1 {
        for x in 0..G - 1 {
            let [p00, p10, p01, p11] = [
                grid[y * G + x],
                grid[y * G + x + 1],
                grid[(y + 1) * G + x],
                grid[(y + 1) * G + x + 1],
            ];
            let v = |p: [f32; 4]| Vertex2d {
                pos: [p[0], p[1]],
                uv: [p[2], p[3]],
            };
            verts.extend_from_slice(&[v(p00), v(p01), v(p10), v(p01), v(p11), v(p10)]);
        }
    }
    verts
}
