//! The floating animation: a Wayland layer-shell surface (overlay layer, transparent,
//! click-through) drawn by one wgpu fragment shader, driven by `UiState`.
//! Runs on its own thread; if there's no Wayland compositor with layer-shell, Harold runs without it.
//! While hidden (`UiState::visible` false) the surface is destroyed and the thread sleeps; showing
//! and hiding fade in and out.

use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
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
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface, LayerSurfaceConfigure,
        },
        WaylandSurface,
    },
};

use crate::ui::{Mode, UiState};

const MARGIN: i32 = 24;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Style {
    Waves,
    Orb,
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

/// Start the overlay thread. Failures are logged, never fatal.
pub fn spawn(style: Style, ui: Arc<UiState>) {
    let res = std::thread::Builder::new().name("overlay".into()).spawn(move || {
        if let Err(e) = run(style, ui) {
            log::warn!("no overlay: {e:#}");
        }
    });
    if let Err(e) = res {
        log::warn!("no overlay: {e}");
    }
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
    fade: f32, // overall opacity, for showing and hiding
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
    fade: f32,
}

struct App {
    // gpu must drop before the layer surface it draws into
    gpu: Option<Gpu>,
    instance: wgpu::Instance,
    conn: Connection,
    registry: RegistryState,
    outputs: OutputState,
    compositor: CompositorState,
    layer_shell: LayerShell,
    layer: Option<LayerSurface>, // None while hidden
    style: Style,
    scale: i32,
    ui: Arc<UiState>,
    anim: Anim,
    error: Option<anyhow::Error>,
    exit: bool,
}

fn run(style: Style, ui: Arc<UiState>) -> Result<()> {
    let conn = Connection::connect_to_env().context("no Wayland compositor")?;
    let (globals, mut queue) = registry_queue_init(&conn)?;
    let qh = queue.handle();
    let compositor = CompositorState::bind(&globals, &qh).context("wl_compositor missing")?;
    let layer_shell = LayerShell::bind(&globals, &qh).context("the compositor has no wlr layer-shell")?;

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
        compositor,
        layer_shell,
        layer: None,
        style,
        scale: 1,
        ui,
        anim: Anim { start: now, last: now, weights: [1.0, 0.0, 0.0, 0.0], mic: 0.0, voice: 0.0, tasks: 0.0, phase: 0.0, fade: 0.0 },
        error: None,
        exit: false,
    };
    loop {
        app.ui.wait_visible();
        app.show(&qh)?;
        while app.layer.is_some() && !app.exit {
            queue.blocking_dispatch(&mut app)?;
            if let Some(e) = app.error.take() {
                return Err(e);
            }
        }
        if app.exit {
            return Ok(());
        }
    }
}

/// Exponential approach with separate rise and fall rates (fast attack, slower release).
fn follow(x: f32, target: f32, dt: f32, rise: f32, fall: f32) -> f32 {
    let k = if target > x { rise } else { fall };
    x + (target - x) * (1.0 - (-dt * k).exp())
}

impl App {
    fn show(&mut self, qh: &QueueHandle<Self>) -> Result<()> {
        let (width, height) = self.style.size();
        let surface = self.compositor.create_surface(qh);
        let layer = self.layer_shell.create_layer_surface(qh, surface, Layer::Overlay, Some(self.style.namespace()), None);
        match self.style {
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
        let region = Region::new(&self.compositor)?;
        layer.set_input_region(Some(region.wl_region()));
        layer.commit();
        self.layer = Some(layer);
        self.anim.last = Instant::now();
        Ok(())
    }

    fn hide(&mut self) {
        self.gpu = None; // before the surface it draws into
        self.layer = None; // dropping it destroys the surface
        let _ = self.conn.flush();
    }

    fn pixel_size(&self) -> (u32, u32) {
        let (w, h) = self.style.size();
        (w * self.scale as u32, h * self.scale as u32)
    }

    fn init_gpu(&mut self) -> Result<()> {
        let (width, height) = self.pixel_size();
        let display = NonNull::new(self.conn.backend().display_ptr() as *mut _).ok_or_else(|| anyhow!("null display"))?;
        let layer = self.layer.as_ref().ok_or_else(|| anyhow!("no surface"))?;
        let wl_surface = NonNull::new(layer.wl_surface().id().as_ptr() as *mut _).ok_or_else(|| anyhow!("null surface"))?;
        // SAFETY: the display and surface outlive `surface` (Gpu drops before them, see App)
        let surface = unsafe {
            self.instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle: RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display)),
                raw_window_handle: RawWindowHandle::Wayland(WaylandWindowHandle::new(wl_surface)),
            })?
        };
        let adapter = pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))?;

        let caps = surface.get_capabilities(&adapter);
        // non-sRGB so shader colours are taken as display values
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).or(caps.formats.first().copied())
            .ok_or_else(|| anyhow!("surface has no formats"))?;
        let alpha_mode = [wgpu::CompositeAlphaMode::PreMultiplied, wgpu::CompositeAlphaMode::Inherit]
            .into_iter()
            .find(|m| caps.alpha_modes.contains(m))
            .ok_or_else(|| anyhow!("no premultiplied alpha (got {:?}), the overlay can't be transparent", caps.alpha_modes))?;
        log::debug!("overlay: {} ({:?}), {format:?}, {alpha_mode:?}", adapter.get_info().name, adapter.get_info().backend);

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
            label: Some("overlay"),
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
            label: Some("overlay"),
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
                targets: &[Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        self.gpu = Some(Gpu { surface, device, queue, config, pipeline, ubuf, bind });
        Ok(())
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

        let mode = self.ui.mode();
        let target = match mode {
            Mode::Idle => [1.0, 0.0, 0.0, 0.0],
            Mode::Listening => [0.0, 1.0, 0.0, 0.0],
            Mode::Thinking => [0.0, 0.0, 1.0, 0.0],
            Mode::Speaking => [0.0, 0.0, 0.0, 1.0],
        };
        for (w, tw) in a.weights.iter_mut().zip(target) {
            *w = follow(*w, tw, dt, 4.0, 4.0);
        }
        let mic_t = if mode == Mode::Listening { self.ui.mic() } else { 0.0 };
        let voice_t = if mode == Mode::Speaking { self.ui.voice() } else { 0.0 };
        a.mic = follow(a.mic, mic_t, dt, 30.0, 9.0);
        a.voice = follow(a.voice, voice_t, dt, 30.0, 9.0);
        a.tasks = follow(a.tasks, self.ui.tasks().min(4) as f32, dt, 5.0, 5.0);

        let level = (a.mic * a.weights[1]).max(a.voice * a.weights[3]);
        a.phase += dt * (0.25 + 0.6 * a.weights[2] + 0.9 * level);
        let fade_t = if self.ui.visible() { 1.0 } else { 0.0 };
        a.fade = follow(a.fade, fade_t, dt, 6.0, 8.0);

        Uniforms {
            time: t,
            mic: a.mic,
            voice: a.voice,
            tasks: a.tasks,
            mode: a.weights,
            res: [w as f32, h as f32],
            phase: a.phase,
            fade: a.fade,
        }
    }

    fn draw(&mut self, qh: &QueueHandle<Self>) {
        if self.gpu.is_none() {
            return;
        }
        let u = self.update();
        if !self.ui.visible() && u.fade < 0.01 {
            self.hide(); // faded out: stop drawing until shown again
            return;
        }
        let layer = self.layer.as_ref().unwrap();
        let gpu = self.gpu.as_mut().unwrap();
        gpu.queue.write_buffer(&gpu.ubuf, 0, bytemuck::bytes_of(&u));

        let frame = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(e) => {
                log::debug!("overlay: surface error {e:?}, reconfiguring");
                gpu.surface.configure(&gpu.device, &gpu.config);
                layer.wl_surface().frame(qh, layer.wl_surface().clone());
                layer.commit();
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
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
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
        layer.wl_surface().frame(qh, layer.wl_surface().clone());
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
        // the compositor closed it (e.g. its output went away): show again on the next toggle
        self.hide();
    }
    fn configure(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &LayerSurface, _: LayerSurfaceConfigure, _: u32) {
        // we always ask for a fixed size, so the configured size is the one we asked for
        if self.gpu.is_none() {
            match self.init_gpu() {
                Ok(()) => self.draw(qh),
                Err(e) => {
                    self.error = Some(e);
                    self.exit = true;
                }
            }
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
