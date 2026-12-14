//! Throwaway prototype of Harold's floating orb.
//!
//! A Wayland layer-shell surface (overlay layer, transparent, click-through) drawn by one
//! wgpu fragment shader. State is faked: it cycles idle → listening → thinking → speaking,
//! or you drive it by typing into the terminal:
//!
//!   i / l / t / s   idle, listening (you talk), thinking, speaking (Harold talks)
//!   a               back to the automatic cycle
//!   0..4            number of running background tasks
//!   q               quit
//!
//! Styles: `--style orb` (default, bottom-right) or `--style waves` (glowing wavy lines,
//! bottom centre).

use std::{
    io::BufRead,
    ptr::NonNull,
    sync::{Arc, Mutex},
    time::Instant,
};

use raw_window_handle::{RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, Region},
    delegate_compositor, delegate_layer, delegate_output, delegate_registry,
    output::{OutputHandler, OutputState},
    reexports::client::{
        globals::registry_queue_init,
        protocol::{wl_output, wl_surface},
        Connection, Proxy, QueueHandle,
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    shell::{
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface,
            LayerSurfaceConfigure,
        },
        WaylandSurface,
    },
};

const MARGIN: i32 = 24;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Style {
    Orb,
    Waves,
}

impl Style {
    /// logical size in px
    fn size(self) -> (u32, u32) {
        match self {
            Style::Orb => (260, 260),
            Style::Waves => (480, 128),
        }
    }
    fn namespace(self) -> &'static str {
        match self {
            Style::Orb => "harold-orb",
            Style::Waves => "harold-waves",
        }
    }
    fn shader(self) -> &'static str {
        match self {
            Style::Orb => include_str!("orb.wgsl"),
            Style::Waves => include_str!("waves.wgsl"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Idle,
    Listening,
    Thinking,
    Speaking,
}

struct Control {
    mode: Mode,
    auto: bool,
    tasks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    time: f32,
    mic: f32,
    voice: f32,
    tasks: f32,
    mode: [f32; 4],
    res: [f32; 2],
    phase: f32,
    _pad: f32,
}

struct Gpu {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    pipeline: wgpu::RenderPipeline,
    ubuf: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

struct Anim {
    start: Instant,
    last: Instant,
    weights: [f32; 4],
    mic: f32,
    voice: f32,
    tasks: f32,
    phase: f32,
    shown_mode: Option<Mode>,
}

struct App {
    // gpu must drop before the layer surface it draws into
    gpu: Option<Gpu>,
    instance: wgpu::Instance,
    conn: Connection,
    registry: RegistryState,
    outputs: OutputState,
    layer: LayerSurface,
    style: Style,
    scale: i32,
    control: Arc<Mutex<Control>>,
    anim: Anim,
    exit: bool,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let style = match args.iter().position(|a| a == "--style").and_then(|i| args.get(i + 1)).map(String::as_str) {
        None | Some("orb") => Style::Orb,
        Some("waves") => Style::Waves,
        Some(other) => {
            eprintln!("unknown style {other:?}; use orb or waves");
            std::process::exit(2);
        }
    };
    let (width, height) = style.size();

    let conn = Connection::connect_to_env().expect("no Wayland compositor");
    let (globals, mut queue) = registry_queue_init(&conn).unwrap();
    let qh = queue.handle();

    let compositor = CompositorState::bind(&globals, &qh).expect("wl_compositor missing");
    let layer_shell = LayerShell::bind(&globals, &qh).expect("compositor has no wlr layer-shell");

    let surface = compositor.create_surface(&qh);
    let layer = layer_shell.create_layer_surface(&qh, surface, Layer::Overlay, Some(style.namespace()), None);
    match style {
        Style::Orb => {
            layer.set_anchor(Anchor::BOTTOM | Anchor::RIGHT);
            layer.set_margin(0, MARGIN, MARGIN, 0);
        }
        // anchored to the bottom edge only: centred horizontally
        Style::Waves => {
            layer.set_anchor(Anchor::BOTTOM);
            layer.set_margin(0, 0, MARGIN, 0);
        }
    }
    layer.set_size(width, height);
    layer.set_keyboard_interactivity(KeyboardInteractivity::None);
    // empty input region: clicks go through to whatever is underneath
    let region = Region::new(&compositor).unwrap();
    layer.set_input_region(Some(region.wl_region()));
    layer.commit();

    let control = Arc::new(Mutex::new(Control { mode: Mode::Idle, auto: true, tasks: 0 }));
    spawn_stdin(control.clone());
    eprintln!("orb: i/l/t/s = idle/listening/thinking/speaking, a = auto cycle, 0-4 = tasks, q = quit (Enter after each)");

    let now = Instant::now();
    let mut app = App {
        gpu: None,
        instance: wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        }),
        conn,
        registry: RegistryState::new(&globals),
        outputs: OutputState::new(&globals, &qh),
        layer,
        style,
        scale: 1,
        control,
        anim: Anim {
            start: now,
            last: now,
            weights: [1.0, 0.0, 0.0, 0.0],
            mic: 0.0,
            voice: 0.0,
            tasks: 0.0,
            phase: 0.0,
            shown_mode: None,
        },
        exit: false,
    };

    while !app.exit {
        queue.blocking_dispatch(&mut app).unwrap();
    }
}

fn spawn_stdin(control: Arc<Mutex<Control>>) {
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            let mut c = control.lock().unwrap();
            match line.trim() {
                "i" => (c.mode, c.auto) = (Mode::Idle, false),
                "l" => (c.mode, c.auto) = (Mode::Listening, false),
                "t" => (c.mode, c.auto) = (Mode::Thinking, false),
                "s" => (c.mode, c.auto) = (Mode::Speaking, false),
                "a" => c.auto = true,
                "q" => std::process::exit(0),
                s => match s.parse::<u32>() {
                    Ok(n) => c.tasks = n.min(4),
                    Err(_) => eprintln!("?"),
                },
            }
        }
    });
}

/// Speech-like loudness envelope: syllables at ~4–5 Hz, gated into phrases with pauses.
fn fake_speech(t: f32) -> f32 {
    let syll = (t * std::f32::consts::TAU * 4.3 + 0.8 * (t * 1.7).sin()).sin().max(0.0);
    let phrase = (t * 0.9).sin() + 0.4 * (t * 2.3).sin();
    let gate = ((phrase + 0.3) / 0.6).clamp(0.0, 1.0);
    let gate = gate * gate * (3.0 - 2.0 * gate);
    let jitter = 0.7 + 0.3 * (t * 11.0).sin() * (t * 3.1).cos();
    ((0.25 + 0.75 * syll.powf(0.6)) * gate * jitter).clamp(0.0, 1.0)
}

/// Exponential approach with separate rise and fall rates (fast attack, slower release).
fn follow(x: f32, target: f32, dt: f32, rise: f32, fall: f32) -> f32 {
    let k = if target > x { rise } else { fall };
    x + (target - x) * (1.0 - (-dt * k).exp())
}

impl App {
    fn init_gpu(&mut self, width: u32, height: u32) {
        let display = NonNull::new(self.conn.backend().display_ptr() as *mut _).unwrap();
        let wl_surface = NonNull::new(self.layer.wl_surface().id().as_ptr() as *mut _).unwrap();
        let surface = unsafe {
            self.instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display)),
                    raw_window_handle: RawWindowHandle::Wayland(WaylandWindowHandle::new(wl_surface)),
                })
                .expect("create wgpu surface")
        };
        let adapter = pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .expect("no GPU adapter");
        let info = adapter.get_info();
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).expect("device");

        let caps = surface.get_capabilities(&adapter);
        // non-sRGB so shader colours are taken as display values
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let alpha_mode = [wgpu::CompositeAlphaMode::PreMultiplied, wgpu::CompositeAlphaMode::Inherit]
            .into_iter()
            .find(|m| caps.alpha_modes.contains(m))
            .unwrap_or_else(|| {
                eprintln!("orb: WARNING no premultiplied alpha, got {:?}; background won't be transparent", caps.alpha_modes);
                caps.alpha_modes[0]
            });
        eprintln!("orb: {} ({:?}), format {:?}, alpha {:?}", info.name, info.backend, format, alpha_mode);

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("orb"),
            source: wgpu::ShaderSource::Wgsl(self.style.shader().into()),
        });
        let ubuf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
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
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() }],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("orb"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });

        self.gpu = Some(Gpu { surface, device, queue, config, pipeline, ubuf, bind });
    }

    fn pixel_size(&self) -> (u32, u32) {
        let (w, h) = self.style.size();
        (w * self.scale as u32, h * self.scale as u32)
    }

    fn resize(&mut self) {
        let (w, h) = self.pixel_size();
        if let Some(gpu) = &mut self.gpu {
            gpu.config.width = w;
            gpu.config.height = h;
            gpu.surface.configure(&gpu.device, &gpu.config);
        }
    }

    fn update(&mut self) -> Uniforms {
        let (w, h) = self.pixel_size();
        let now = Instant::now();
        let a = &mut self.anim;
        let dt = (now - a.last).as_secs_f32().min(0.1);
        a.last = now;
        let t = (now - a.start).as_secs_f32();

        let (mode, tasks) = {
            let c = self.control.lock().unwrap();
            let mode = if c.auto {
                match t % 14.0 {
                    x if x < 3.0 => Mode::Idle,
                    x if x < 7.0 => Mode::Listening,
                    x if x < 9.5 => Mode::Thinking,
                    _ => Mode::Speaking,
                }
            } else {
                c.mode
            };
            (mode, c.tasks)
        };
        if a.shown_mode != Some(mode) {
            eprintln!("orb: {mode:?}");
            a.shown_mode = Some(mode);
        }

        let target = match mode {
            Mode::Idle => [1.0, 0.0, 0.0, 0.0],
            Mode::Listening => [0.0, 1.0, 0.0, 0.0],
            Mode::Thinking => [0.0, 0.0, 1.0, 0.0],
            Mode::Speaking => [0.0, 0.0, 0.0, 1.0],
        };
        for (w, tw) in a.weights.iter_mut().zip(target) {
            *w = follow(*w, tw, dt, 4.0, 4.0);
        }
        let mic_t = if mode == Mode::Listening { fake_speech(t) } else { 0.0 };
        let voice_t = if mode == Mode::Speaking { fake_speech(t * 1.1 + 3.7) } else { 0.0 };
        a.mic = follow(a.mic, mic_t, dt, 30.0, 9.0);
        a.voice = follow(a.voice, voice_t, dt, 30.0, 9.0);
        a.tasks = follow(a.tasks, tasks as f32, dt, 5.0, 5.0);

        let level = (a.mic * a.weights[1]).max(a.voice * a.weights[3]);
        a.phase += dt * (0.25 + 0.6 * a.weights[2] + 0.9 * level);

        Uniforms {
            time: t,
            mic: a.mic,
            voice: a.voice,
            tasks: a.tasks,
            mode: a.weights,
            res: [w as f32, h as f32],
            phase: a.phase,
            _pad: 0.0,
        }
    }

    fn draw(&mut self, qh: &QueueHandle<Self>) {
        if self.gpu.is_none() {
            return;
        }
        let u = self.update();
        let gpu = self.gpu.as_mut().unwrap();
        gpu.queue.write_buffer(&gpu.ubuf, 0, bytemuck::bytes_of(&u));

        let frame = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(e) => {
                eprintln!("orb: surface error {e:?}, reconfiguring");
                gpu.surface.configure(&gpu.device, &gpu.config);
                self.layer.wl_surface().frame(qh, self.layer.wl_surface().clone());
                self.layer.commit();
                return;
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&gpu.pipeline);
            pass.set_bind_group(0, &gpu.bind, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        // ask for the next frame callback before present() commits the surface
        self.layer.wl_surface().frame(qh, self.layer.wl_surface().clone());
        frame.present();
    }
}

impl CompositorHandler for App {
    fn scale_factor_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, surface: &wl_surface::WlSurface, new_factor: i32) {
        if new_factor != self.scale {
            self.scale = new_factor;
            surface.set_buffer_scale(new_factor);
            self.resize();
        }
    }
    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}
    fn frame(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {
        self.draw(qh);
    }
    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        self.exit = true;
    }
    fn configure(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &LayerSurface, configure: LayerSurfaceConfigure, _: u32) {
        // we always ask for a fixed size, so configure.new_size is what we asked for
        let _ = configure;
        if self.gpu.is_none() {
            let (w, h) = self.pixel_size();
            self.init_gpu(w, h);
            self.draw(qh);
        }
    }
}

impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
    registry_handlers![OutputState];
}

delegate_compositor!(App);
delegate_output!(App);
delegate_layer!(App);
delegate_registry!(App);
