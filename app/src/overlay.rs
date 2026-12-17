//! The floating animation: a Wayland layer-shell surface (overlay layer, transparent,
//! click-through) drawn by one wgpu shader, driven by `UiState`.
//!
//! The orb can be dragged. Its layer surface is an invisible sheet over the whole usable screen, so
//! pointer positions don't shift as the orb moves, and only a circle around the orb takes clicks.
//! The orb is drawn on a subsurface just large enough for what it is doing (see `App::frame_for`),
//! which moves and resizes in step with what is drawn on it.
//!
//! Runs on its own thread; if there's no Wayland compositor with layer-shell, Harold runs without it.
//! While hidden (`UiState::visible` false) the surface is destroyed and the thread sleeps; showing
//! and hiding animate in and out.

use std::collections::HashMap;
use std::path::PathBuf;
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle};
use smithay_client_toolkit::{
    compositor::{CompositorHandler, CompositorState, Region},
    delegate_compositor, delegate_layer, delegate_output, delegate_pointer, delegate_registry, delegate_seat,
    delegate_shm, delegate_subcompositor, delegate_xdg_popup, delegate_xdg_shell, delegate_xdg_window,
    output::{OutputHandler, OutputState},
    reexports::client::{
        globals::registry_queue_init,
        protocol::{wl_output, wl_pointer::WlPointer, wl_seat::WlSeat, wl_shm, wl_subsurface::WlSubsurface, wl_surface},
        Connection, Dispatch, Proxy, QueueHandle,
    },
    reexports::protocols::{
        wp::{
            cursor_shape::v1::client::wp_cursor_shape_device_v1::{Shape, WpCursorShapeDeviceV1},
            viewporter::client::{wp_viewport::{self, WpViewport}, wp_viewporter::{self, WpViewporter}},
        },
        xdg::shell::client::xdg_positioner::{self, ConstraintAdjustment, Gravity},
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{
        pointer::{cursor_shape::CursorShapeManager, PointerEvent, PointerEventKind, PointerHandler, BTN_LEFT},
        Capability, SeatHandler, SeatState,
    },
    shell::{
        wlr_layer::{
            Anchor, KeyboardInteractivity, Layer, LayerShell, LayerShellHandler, LayerSurface, LayerSurfaceConfigure,
        },
        xdg::{
            popup::{Popup, PopupConfigure, PopupHandler},
            window::{Window, WindowConfigure, WindowHandler},
            XdgPositioner, XdgShell,
        },
        WaylandSurface,
    },
    shm::{slot::{Buffer, SlotPool}, Shm, ShmHandler},
    subcompositor::SubcompositorState,
};

use crate::ui::{Mode, UiState};

const MARGIN: i32 = 24;
/// Seconds the orb takes to fly in and to leave.
const ORB_IN: f32 = 1.3;
const ORB_OUT: f32 = 0.9;

/// The longest the orb waits to learn its edge, the first time on a screen.
const SETTLE_MAX: Duration = Duration::from_millis(500);
/// Further than any screen reaches, in px.
const FAR: i32 = 20_000;
/// Logical px in one unit of the orb's own space (see orb.wgsl).
const ORB_UNIT: f32 = 130.0;

/// How far the orb's centre stays from the edges of the usable screen, in px: just over its radius.
const ORB_REACH: f32 = 110.0;
/// `anim.show` when the orb sets off: until then every particle is still beyond the screen's edge.
const SHOW_FROM: f32 = 0.12;
/// Points in the trail, and the furthest it reaches behind the orb, in orb units.
const TRAIL: usize = 8;
const TRAIL_MAX: f32 = 2.2;
/// The pointer has to move this far, in px, to drag the orb. Less is a click.
const DRAG_MIN: f64 = 5.0;

/// How far a point is from the right, top, left and bottom edge of the screen, in orb units.
fn edge_distances(pos: [f32; 2], screen: Frame) -> [f32; 4] {
    let (left, top) = (pos[0] - screen.x as f32, pos[1] - screen.y as f32);
    [screen.w as f32 - left, top, left, screen.h as f32 - top].map(|px| px / ORB_UNIT)
}

/// The trail as the shader wants it: from the orb's centre, in orb units, y up. A fast drag would
/// leave a long one, so it is scaled down to TRAIL_MAX.
fn trail_offsets(pos: [f32; 2], trail: &[[f32; 2]; TRAIL]) -> [[f32; 2]; TRAIL] {
    let t = trail.map(|p| [(p[0] - pos[0]) / ORB_UNIT, (pos[1] - p[1]) / ORB_UNIT]);
    let longest = t.iter().map(|p| p[0].hypot(p[1])).fold(0.0, f32::max);
    let k = (TRAIL_MAX / longest.max(TRAIL_MAX)).min(1.0);
    t.map(|p| p.map(|x| x * k))
}

/// What panels take up on the right and bottom, from where the compositor put the probe. Hyprland
/// keeps popups 5 px inside the screen, and may still be growing our window by a few more, so a
/// side without a panel reads below 0: the same error is in the other side too.
fn panel_gaps(right: i32, bottom: i32) -> (i32, i32) {
    let short = -right.min(bottom).min(0);
    (right + short, bottom + short)
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Style {
    Waves,
    Orb,
}

impl Style {
    /// logical size in px
    fn size(self) -> (u32, u32) {
        match self {
            Style::Orb => (260, 260), // at rest; more while it flies or is dragged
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
    /// One window-covering triangle, plus one per orb particle (6 * N * N, N from orb.wgsl).
    fn vertices(self) -> u32 {
        match self {
            Style::Orb => 3 + 3 * 6 * 44 * 44,
            Style::Waves => 3,
        }
    }
}

/// Start the overlay thread. Failures are logged, never fatal.
/// `on_click` is called (on that thread) when the orb is clicked.
pub fn spawn(style: Style, ui: Arc<UiState>, on_click: impl Fn() + Send + 'static) {
    let res = std::thread::Builder::new().name("overlay".into()).spawn(move || {
        if let Err(e) = run(style, ui, Box::new(on_click)) {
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
    // orb only; waves.wgsl declares just the fields above
    echo: [f32; 4],
    edges: [f32; 4],
    energy: f32,
    spin: f32,
    show: f32,
    unit: f32,
    home: [f32; 2],
    _pad: [f32; 2],
    trail: [[f32; 2]; TRAIL],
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
    show: f32, // the orb's entrance: 0 gone, 1 settled; linear, the shader eases it
    echo: [f32; 4], // voice level through a chain of lags, so syllables can travel
    energy: f32,    // slow voice envelope
    spin: f32,
    pos: [f32; 2],            // the orb's centre, in logical px on the sheet
    trail: [[f32; 2]; TRAIL], // where it was, each point lagging the one before
}

/// A part of the screen, in logical px from the sheet's top left.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Frame {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

/// The surface the orb is drawn on, and the sheet's size and contents: one transparent pixel,
/// stretched.
struct Canvas {
    surface: wl_surface::WlSurface,
    sub: WlSubsurface,
    sheet: WpViewport,
}

impl Drop for Canvas {
    fn drop(&mut self) {
        self.sheet.destroy();
        self.sub.destroy();
        self.surface.destroy();
    }
}

/// The left button is down on the orb.
struct Grab {
    start: (f64, f64),
    offset: [f32; 2], // from the pointer to the orb's centre
    moved: bool,      // past DRAG_MIN: a drag. Until then it may be a click.
}

/// Where the orb was dropped on each screen (by name), as fractions of the usable area.
fn positions_path() -> PathBuf {
    std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::config::home().join(".local/state"))
        .join("harold/orb.json")
}

fn load_positions() -> HashMap<String, [f32; 2]> {
    let text = std::fs::read_to_string(positions_path()).unwrap_or_default();
    serde_json::from_str(&text).unwrap_or_default()
}

fn save_positions(positions: &HashMap<String, [f32; 2]>) -> Result<()> {
    let path = positions_path();
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(&path, serde_json::to_string(positions)?).with_context(|| format!("writing {}", path.display()))
}

/// Keep the whole orb on a sheet of this size, off the panels around it.
fn keep_on(pos: [f32; 2], sheet: (i32, i32)) -> [f32; 2] {
    let fit = |x: f32, size: i32| x.min(size as f32 - ORB_REACH).max(ORB_REACH);
    [fit(pos[0], sheet.0), fit(pos[1], sheet.1)]
}

/// What we know about the screen's edges, where the orb flies in from and leaves by.
enum Edge {
    /// The sheet is new or was resized, and the compositor may still be animating it into place:
    /// how many answers in a row agreed, and on what. An orb about to appear waits out of sight.
    Settling { since: Instant, same: u32, gaps: (i32, i32) },
    Known,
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
    xdg: Option<XdgShell>,       // only for `probe_edge`
    probe: Option<Popup>,        // waiting for an answer; must drop before `layer`
    edge: Edge,
    gaps: (i32, i32), // what panels take up on the right and bottom of the screen
    seen: Vec<Seen>,
    output: Option<wl_output::WlOutput>, // the screen we're on
    sheet: (i32, i32),                   // logical size of the layer surface
    frame: Frame,                        // what the surface we draw on covers of it
    canvas: Option<Canvas>,              // orb only, while shown; must drop after `gpu`
    orb: Option<OrbGlobals>,             // orb only
    seats: SeatState,
    pointer: Option<(WlPointer, Option<WpCursorShapeDeviceV1>)>,
    cursors: Option<CursorShapeManager>,
    entered: u32, // serial of the pointer's last arrival, needed to change its shape
    grab: Option<Grab>,
    target: Target,
    positions: HashMap<String, [f32; 2]>,
    style: Style,
    scale: i32,
    ui: Arc<UiState>,
    on_click: Box<dyn Fn()>,
    anim: Anim,
    error: Option<anyhow::Error>,
    exit: bool,
}

/// What takes clicks now.
#[derive(Clone, Copy, PartialEq)]
enum Target {
    Nothing,
    /// A circle over the orb, centred here.
    Orb([i32; 2]),
    /// The whole sheet, while the button is down: Hyprland ends the press as soon as the pointer
    /// is outside, and a quick drag outruns the orb.
    Everything,
}

/// The gaps of a screen we've been on, while the usable area was this large.
struct Seen {
    output: wl_output::WlOutput,
    sheet: (i32, i32),
    gaps: (i32, i32),
}

struct OrbGlobals {
    shm: Shm,
    _pool: SlotPool,
    clear: Buffer, // one transparent pixel
    viewporter: WpViewporter,
    subcompositor: SubcompositorState,
}

fn run(style: Style, ui: Arc<UiState>, on_click: Box<dyn Fn()>) -> Result<()> {
    let conn = Connection::connect_to_env().context("no Wayland compositor")?;
    let (globals, mut queue) = registry_queue_init(&conn)?;
    let qh = queue.handle();
    let compositor = CompositorState::bind(&globals, &qh).context("wl_compositor missing")?;
    let layer_shell = LayerShell::bind(&globals, &qh).context("the compositor has no wlr layer-shell")?;

    let orb = match style {
        Style::Orb => {
            let shm = Shm::bind(&globals, &qh).context("wl_shm missing")?;
            let mut pool = SlotPool::new(4, &shm)?;
            let (clear, pixel) = pool.create_buffer(1, 1, 4, wl_shm::Format::Argb8888)?;
            pixel.fill(0);
            Some(OrbGlobals {
                shm,
                _pool: pool,
                clear,
                viewporter: globals.bind(&qh, 1..=1, ()).context("the compositor has no viewporter")?,
                subcompositor: SubcompositorState::bind(compositor.wl_compositor().clone(), &globals, &qh)
                    .context("wl_subcompositor missing")?,
            })
        }
        Style::Waves => None,
    };
    let (w, h) = style.size();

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
        xdg: XdgShell::bind(&globals, &qh).ok(),
        probe: None,
        edge: Edge::Known,
        gaps: (0, 0),
        seen: Vec::new(),
        output: None,
        sheet: (0, 0),
        frame: Frame { x: 0, y: 0, w: w as i32, h: h as i32 },
        canvas: None,
        orb,
        seats: SeatState::new(&globals, &qh),
        pointer: None,
        cursors: CursorShapeManager::bind(&globals, &qh).ok(),
        entered: 0,
        grab: None,
        target: Target::Nothing,
        positions: if style == Style::Orb { load_positions() } else { HashMap::new() },
        style,
        scale: 1,
        ui,
        on_click,
        anim: Anim { start: now, last: now, weights: [1.0, 0.0, 0.0, 0.0], mic: 0.0, voice: 0.0, tasks: 0.0, phase: 0.0, fade: 0.0, show: 0.0, echo: [0.0; 4], energy: 0.0, spin: 0.0, pos: [0.0; 2], trail: [[0.0; 2]; TRAIL] },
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
        self.scale = 1; // a new surface starts there; `scale_factor_changed` follows if it's more
        let surface = self.compositor.create_surface(qh);
        let layer = self.layer_shell.create_layer_surface(qh, surface, Layer::Overlay, Some(self.style.namespace()), None);
        match self.style {
            Style::Orb => {
                layer.set_anchor(Anchor::all()); // and no size of our own: all the usable area
            }
            // anchored to the bottom edge only: centred horizontally
            Style::Waves => {
                layer.set_anchor(Anchor::BOTTOM);
                layer.set_margin(0, 0, MARGIN, 0);
                layer.set_size(self.frame.w as u32, self.frame.h as u32);
            }
        }
        layer.set_keyboard_interactivity(KeyboardInteractivity::None);
        // empty input region: clicks go through to whatever is underneath
        let region = Region::new(&self.compositor)?;
        layer.set_input_region(Some(region.wl_region()));
        if let Some(orb) = &self.orb {
            let (sub, surface) = orb.subcompositor.create_subsurface(layer.wl_surface().clone(), qh);
            surface.set_input_region(Some(region.wl_region())); // the sheet takes the clicks
            let sheet = orb.viewporter.get_viewport(layer.wl_surface(), qh, ());
            self.canvas = Some(Canvas { surface, sub, sheet });
        }
        layer.commit();
        self.layer = Some(layer);
        self.target = Target::Nothing;
        self.anim.show = SHOW_FROM;
        Ok(())
    }

    /// The whole screen, from the sheet's top left.
    fn screen(&self) -> Frame {
        let (sw, sh) = self.sheet;
        let info = self.output.as_ref().and_then(|o| self.outputs.info(o));
        let (w, h) = info.and_then(|i| i.logical_size).unwrap_or((sw + self.gaps.0, sh + self.gaps.1));
        Frame { x: (sw + self.gaps.0 - w).min(0), y: (sh + self.gaps.1 - h).min(0), w, h }
    }

    /// Put the orb where it was last dropped on this screen, or else in the bottom right.
    fn place(&mut self) {
        if self.grab.as_ref().is_some_and(|g| g.moved) {
            return;
        }
        let (w, h) = (self.sheet.0 as f32, self.sheet.1 as f32);
        let pos = match self.output_name().and_then(|n| self.positions.get(&n)) {
            Some(&[x, y]) => [x * w, y * h],
            None => [w - 154.0, h - 154.0], // its 260 px square, MARGIN away
        };
        self.anim.pos = keep_on(pos, self.sheet);
        self.anim.trail = [self.anim.pos; TRAIL];
    }

    fn output_name(&self) -> Option<String> {
        self.outputs.info(self.output.as_ref()?)?.name
    }

    fn drag(&mut self, pointer: (f64, f64)) {
        let Some(grab) = &mut self.grab else { return };
        let (x, y) = (pointer.0 as f32, pointer.1 as f32);
        if !grab.moved {
            if (pointer.0 - grab.start.0).hypot(pointer.1 - grab.start.1) < DRAG_MIN {
                return;
            }
            grab.moved = true;
            grab.offset = [self.anim.pos[0] - x, self.anim.pos[1] - y];
        }
        self.anim.pos = keep_on([x + grab.offset[0], y + grab.offset[1]], self.sheet);
    }

    /// The button was released, or the orb is leaving. Remember where it was dragged to.
    fn let_go(&mut self) {
        if !self.grab.take().is_some_and(|g| g.moved) {
            return;
        }
        let Some(name) = self.output_name() else { return };
        let [x, y] = self.anim.pos;
        self.positions.insert(name, [x / self.sheet.0 as f32, y / self.sheet.1 as f32]);
        if let Err(e) = save_positions(&self.positions) {
            log::warn!("overlay: can't remember the orb's position: {e:#}");
        }
    }

    fn set_cursor(&self, shape: Shape) {
        if let Some((_, Some(device))) = &self.pointer {
            device.set_shape(self.entered, shape);
        }
    }

    /// The part of the screen the orb needs for what it's doing now.
    fn frame_for(&self) -> Frame {
        let a = &self.anim;
        let screen = self.screen();
        let trailing = trail_offsets(a.pos, &a.trail)[TRAIL - 1].iter().any(|x| x.abs() > 0.01);
        let dragged = trailing || self.grab.as_ref().is_some_and(|g| g.moved);
        let half = if a.show >= 1.0 {
            // the body, and the trail wherever it points
            if dragged { (TRAIL_MAX + 1.0) * ORB_UNIT } else { ORB_UNIT }
        } else if dragged {
            return screen;
        } else {
            // the edges that particles come from: see `outside` in orb.wgsl
            let closest = edge_distances(a.pos, screen).into_iter().fold(f32::MAX, f32::min);
            (2.5 * closest + 1.0) * ORB_UNIT
        };
        // the same size wherever it is, so that a drag needn't resize; pushed back onto the screen
        let size = (2.0 * half).ceil() as i32;
        let (w, h) = (size.min(screen.w), size.min(screen.h));
        Frame {
            x: ((a.pos[0] - half).floor() as i32).clamp(screen.x, screen.x + screen.w - w),
            y: ((a.pos[1] - half).floor() as i32).clamp(screen.y, screen.y + screen.h - h),
            w,
            h,
        }
    }

    fn set_frame(&mut self, frame: Frame) {
        let old = std::mem::replace(&mut self.frame, frame);
        if let Some(canvas) = &self.canvas {
            canvas.sub.set_position(frame.x, frame.y);
        }
        if (old.w, old.h) != (frame.w, frame.h) {
            self.resize();
        }
    }

    /// Let the orb take clicks, as soon as there is something to click on.
    fn set_target(&mut self) {
        let target = if self.grab.is_some() {
            Target::Everything
        } else if self.ui.visible() && self.anim.show > 0.6 {
            Target::Orb(self.anim.pos.map(|x| x.round() as i32))
        } else {
            Target::Nothing
        };
        if target == self.target {
            return;
        }
        let (Some(layer), Ok(region)) = (&self.layer, Region::new(&self.compositor)) else { return };
        if let Target::Orb([x, y]) = target {
            const R: i32 = 86;
            for dy in (-R..R).step_by(4) {
                let half = ((R * R - (dy + 2) * (dy + 2)) as f32).sqrt() as i32;
                region.add(x - half, y + dy, 2 * half, 4);
            }
        }
        layer.set_input_region((target != Target::Everything).then(|| region.wl_region()));
        self.target = target;
    }

    /// Find out how far the screen's edges are. Wayland won't say where our window is, so ask for a
    /// popup far off the bottom right and see where the compositor slides it back to: the corner
    /// of the screen, relative to our window. It never gets a buffer, so it never shows. The
    /// window has to be on screen already. The answer arrives in `PopupHandler::configure`;
    /// without one, the orb sets off after SETTLE_MAX from the edges as last known.
    fn probe_edge(&mut self, qh: &QueueHandle<Self>) {
        let (Some(xdg), Some(layer)) = (&self.xdg, &self.layer) else { return };
        let Ok(pos) = XdgPositioner::new(xdg) else { return };
        pos.set_size(1, 1);
        pos.set_anchor_rect(0, 0, 1, 1);
        pos.set_anchor(xdg_positioner::Anchor::TopLeft);
        pos.set_gravity(Gravity::BottomRight);
        pos.set_offset(FAR, FAR);
        pos.set_constraint_adjustment(ConstraintAdjustment::SlideX | ConstraintAdjustment::SlideY);
        let surface = self.compositor.create_surface(qh);
        let Ok(popup) = Popup::from_surface(None, &pos, qh, surface, xdg) else { return };
        layer.get_popup(popup.xdg_popup());
        popup.wl_surface().commit();
        self.probe = Some(popup);
    }

    fn hide(&mut self) {
        self.probe = None;
        self.output = None;
        self.gpu = None; // before the surface it draws into
        self.canvas = None;
        self.layer = None; // dropping it destroys the surface
        let _ = self.conn.flush();
    }

    fn pixel_size(&self) -> (u32, u32) {
        ((self.frame.w * self.scale) as u32, (self.frame.h * self.scale) as u32)
    }

    fn init_gpu(&mut self) -> Result<()> {
        let (width, height) = self.pixel_size();
        let display = NonNull::new(self.conn.backend().display_ptr() as *mut _).ok_or_else(|| anyhow!("null display"))?;
        let layer = self.layer.as_ref().ok_or_else(|| anyhow!("no surface"))?;
        let surface = self.canvas.as_ref().map_or(layer.wl_surface(), |c| &c.surface);
        let wl_surface = NonNull::new(surface.id().as_ptr() as *mut _).ok_or_else(|| anyhow!("null surface"))?;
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
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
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
                targets: &[Some(wgpu::ColorTargetState { format, blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        self.gpu = Some(Gpu { surface, device, queue, config, pipeline, ubuf, bind });
        // setting up took a while; don't skip that much animation, or count it as settling
        self.anim.last = Instant::now();
        if let Edge::Settling { since, .. } = &mut self.edge {
            *since = self.anim.last;
        }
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

    /// Advance the animation to now.
    fn update(&mut self) {
        let now = Instant::now();
        let a = &mut self.anim;
        let dt = (now - a.last).as_secs_f32().min(0.1);
        a.last = now;

        let mode = self.ui.mode();
        for i in 0..TRAIL {
            let to = if i == 0 { a.pos } else { a.trail[i - 1] };
            a.trail[i] = [0, 1].map(|k| follow(a.trail[i][k], to[k], dt, 32.0, 32.0));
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
        let mic_t = if mode == Mode::Listening { self.ui.mic() } else { 0.0 };
        let voice_t = if mode == Mode::Speaking { self.ui.voice() } else { 0.0 };
        a.mic = follow(a.mic, mic_t, dt, 30.0, 9.0);
        a.voice = follow(a.voice, voice_t, dt, 30.0, 9.0);
        a.tasks = follow(a.tasks, self.ui.tasks().min(4) as f32, dt, 5.0, 5.0);

        let level = (a.mic * a.weights[1]).max(a.voice * a.weights[3]);
        a.energy = follow(a.energy, level, dt, 3.0, 1.2);
        let mut from = level;
        for e in &mut a.echo {
            *e = follow(*e, from, dt, 10.0, 10.0);
            from = *e;
        }
        a.phase += dt * match self.style {
            // the slow envelope: following each syllable would make the flow stutter
            Style::Orb => 0.30 + 0.25 * a.weights[2] + 0.35 * a.energy,
            Style::Waves => 0.25 + 0.6 * a.weights[2] + 0.9 * level,
        };
        a.spin = (a.spin + dt * (0.10 + 0.25 * a.weights[2])) % std::f32::consts::TAU;
        let fade_t = if self.ui.visible() { 1.0 } else { 0.0 };
        match self.style {
            Style::Orb => {
                let settling = a.show <= SHOW_FROM && matches!(self.edge, Edge::Settling { .. });
                let step = if settling { 0.0 } else if fade_t > 0.5 { dt / ORB_IN } else { -dt / ORB_OUT };
                a.show = (a.show + step).clamp(0.0, 1.0);
                a.fade = if a.show > 0.0 { 1.0 } else { 0.0 };
            }
            Style::Waves => a.fade = follow(a.fade, fade_t, dt, 6.0, 8.0),
        }
    }

    fn uniforms(&self) -> Uniforms {
        let (w, h) = self.pixel_size();
        let a = &self.anim;
        let scale = self.scale as f32;
        Uniforms {
            time: (a.last - a.start).as_secs_f32(),
            mic: a.mic,
            voice: a.voice,
            tasks: a.tasks,
            mode: a.weights,
            res: [w as f32, h as f32],
            phase: a.phase,
            fade: a.fade,
            echo: a.echo,
            energy: a.energy,
            spin: a.spin,
            edges: edge_distances(a.pos, self.screen()),
            show: a.show,
            unit: ORB_UNIT * scale,
            home: [(a.pos[0] - self.frame.x as f32) * scale, (a.pos[1] - self.frame.y as f32) * scale],
            _pad: [0.0; 2],
            trail: trail_offsets(a.pos, &a.trail),
        }
    }

    fn draw(&mut self, qh: &QueueHandle<Self>) {
        if self.gpu.is_none() {
            return;
        }
        if !self.ui.visible() {
            self.let_go(); // he's leaving, dragged or not
        }
        self.update();
        if !self.ui.visible() && self.anim.fade < 0.01 {
            self.hide(); // gone: stop drawing until shown again
            return;
        }
        if self.style == Style::Orb {
            self.set_frame(self.frame_for());
            self.set_target();
        }
        let u = self.uniforms();
        let layer = self.layer.as_ref().unwrap();
        let surface = self.canvas.as_ref().map_or(layer.wl_surface(), |c| &c.surface);
        let gpu = self.gpu.as_mut().unwrap();
        gpu.queue.write_buffer(&gpu.ubuf, 0, bytemuck::bytes_of(&u));

        let frame = match gpu.surface.get_current_texture() {
            Ok(f) => f,
            Err(e) => {
                log::debug!("overlay: surface error {e:?}, reconfiguring");
                gpu.surface.configure(&gpu.device, &gpu.config);
                surface.frame(qh, surface.clone());
                surface.commit();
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
            pass.draw(0..self.style.vertices(), 0..1);
        }
        gpu.queue.submit([enc.finish()]);
        // ask for the next frame callback before present() commits the surface
        surface.frame(qh, surface.clone());
        frame.present();
        if self.canvas.is_some() {
            // the orb's surface is a synchronised subsurface: what was drawn, and where it goes,
            // take effect together, now
            layer.commit();
        }

        if self.style == Style::Orb && self.probe.is_none() {
            match self.edge {
                Edge::Settling { since, .. } => {
                    let seen = self.seen.iter().find(|s| Some(&s.output) == self.output.as_ref() && s.sheet == self.sheet);
                    if let Some(seen) = seen {
                        self.gaps = seen.gaps;
                        self.edge = Edge::Known;
                    } else if since.elapsed() > SETTLE_MAX {
                        self.edge = Edge::Known;
                    } else {
                        self.probe_edge(qh);
                    }
                }
                Edge::Known => {}
            }
        }
    }
}

impl CompositorHandler for App {
    fn scale_factor_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, new_factor: i32) {
        let Some(layer) = &self.layer else { return };
        if new_factor != self.scale {
            self.scale = new_factor;
            self.canvas.as_ref().map_or(layer.wl_surface(), |c| &c.surface).set_buffer_scale(new_factor);
            self.resize();
        }
    }
    fn transform_changed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: wl_output::Transform) {}
    fn frame(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: u32) {
        self.draw(qh);
    }
    fn surface_enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, output: &wl_output::WlOutput) {
        if self.output.as_ref() != Some(output) {
            self.output = Some(output.clone());
            self.place();
        }
    }
    fn surface_leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &wl_surface::WlSurface, _: &wl_output::WlOutput) {}
}

impl OutputHandler for App {
    fn output_state(&mut self) -> &mut OutputState {
        &mut self.outputs
    }
    fn new_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn update_output(&mut self, _: &Connection, _: &QueueHandle<Self>, _: wl_output::WlOutput) {}
    fn output_destroyed(&mut self, _: &Connection, _: &QueueHandle<Self>, output: wl_output::WlOutput) {
        self.seen.retain(|s| s.output != output);
    }
}

impl LayerShellHandler for App {
    fn closed(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &LayerSurface) {
        // the compositor closed it (e.g. its output went away): show again on the next toggle
        self.hide();
    }
    fn configure(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &LayerSurface, c: LayerSurfaceConfigure, _: u32) {
        let sheet = (c.new_size.0 as i32, c.new_size.1 as i32);
        if let (Some(canvas), Some(orb), Some(layer)) = (&self.canvas, &self.orb, &self.layer) {
            canvas.sheet.set_destination(sheet.0.max(1), sheet.1.max(1));
            layer.wl_surface().attach(Some(orb.clear.wl_buffer()), 0, 0);
            if self.gpu.is_none() || self.sheet != sheet {
                self.sheet = sheet;
                self.edge = Edge::Settling { since: Instant::now(), same: 0, gaps: (0, 0) };
                self.place();
            }
        }
        // the waves always ask for a fixed size, so that's the one they get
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

impl PopupHandler for App {
    fn configure(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Popup, c: PopupConfigure) {
        self.probe = None;
        let (right, bottom) = (c.position.0 - self.sheet.0, c.position.1 - self.sheet.1);
        if right.max(bottom) > FAR / 2 {
            return; // the compositor didn't keep the popup on screen, so this says nothing
        }
        if let Edge::Settling { same, gaps, .. } = &mut self.edge {
            *same = if *gaps == (right, bottom) { *same + 1 } else { 1 };
            *gaps = (right, bottom);
            if *same < 3 {
                return; // still moving, or might be: ask again on the next frame
            }
            self.edge = Edge::Known;
        }
        self.gaps = panel_gaps(right, bottom);
        if let Some(output) = &self.output {
            self.seen.retain(|s| s.output != *output);
            self.seen.push(Seen { output: output.clone(), sheet: self.sheet, gaps: self.gaps });
        }
        log::debug!("overlay: {right} px to the right edge, {bottom} px to the bottom");
    }
    fn done(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Popup) {
        self.probe = None;
    }
}

/// We open no windows, but the toolkit's xdg-shell support (needed for popups) insists on this.
impl WindowHandler for App {
    fn request_close(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Window) {}
    fn configure(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &Window, _: WindowConfigure, _: u32) {}
}

impl SeatHandler for App {
    fn seat_state(&mut self) -> &mut SeatState {
        &mut self.seats
    }
    fn new_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat) {}
    fn new_capability(&mut self, _: &Connection, qh: &QueueHandle<Self>, seat: WlSeat, capability: Capability) {
        if capability == Capability::Pointer && self.pointer.is_none() {
            if let Ok(pointer) = self.seats.get_pointer(qh, &seat) {
                let shape = self.cursors.as_ref().map(|c| c.get_shape_device(&pointer, qh));
                self.pointer = Some((pointer, shape));
            }
        }
    }
    fn remove_capability(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat, capability: Capability) {
        if capability == Capability::Pointer {
            self.let_go();
            if let Some((pointer, shape)) = self.pointer.take() {
                if let Some(shape) = shape {
                    shape.destroy();
                }
                pointer.release();
            }
        }
    }
    fn remove_seat(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat) {}
}

impl PointerHandler for App {
    fn pointer_frame(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlPointer, events: &[PointerEvent]) {
        for e in events {
            if self.layer.as_ref().map(|l| l.wl_surface()) != Some(&e.surface) {
                continue;
            }
            match e.kind {
                PointerEventKind::Enter { serial } => {
                    self.entered = serial;
                    self.set_cursor(Shape::Grab);
                }
                PointerEventKind::Press { button: BTN_LEFT, .. } if self.ui.visible() => {
                    self.grab = Some(Grab { start: e.position, offset: [0.0; 2], moved: false });
                    self.set_target();
                    if let Some(layer) = &self.layer {
                        layer.commit(); // now, not with the next frame
                    }
                    self.set_cursor(Shape::Grabbing);
                }
                PointerEventKind::Motion { .. } => self.drag(e.position),
                PointerEventKind::Release { button: BTN_LEFT, .. } => {
                    if self.grab.as_ref().is_some_and(|g| !g.moved) {
                        (self.on_click)();
                    }
                    self.let_go();
                    self.set_cursor(Shape::Grab);
                }
                _ => {}
            }
        }
    }
}

impl ShmHandler for App {
    fn shm_state(&mut self) -> &mut Shm {
        &mut self.orb.as_mut().expect("only the orb binds wl_shm").shm
    }
}

// neither has events
impl Dispatch<WpViewporter, ()> for App {
    fn event(_: &mut Self, _: &WpViewporter, _: wp_viewporter::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<WpViewport, ()> for App {
    fn event(_: &mut Self, _: &WpViewport, _: wp_viewport::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}

impl ProvidesRegistryState for App {
    fn registry(&mut self) -> &mut RegistryState {
        &mut self.registry
    }
    registry_handlers![OutputState, SeatState];
}

delegate_compositor!(App);
delegate_output!(App);
delegate_layer!(App);
delegate_xdg_shell!(App);
delegate_xdg_popup!(App);
delegate_xdg_window!(App);
delegate_registry!(App);
delegate_seat!(App);
delegate_pointer!(App);
delegate_shm!(App);
delegate_subcompositor!(App);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn corrects_the_probe_by_the_side_without_a_panel() {
        assert_eq!(panel_gaps(-5, 66), (0, 71)); // measured, with a 71 px dock
        assert_eq!(panel_gaps(-6, -6), (0, 0));
        assert_eq!(panel_gaps(40, 30), (40, 30));
    }

    #[test]
    fn measures_to_the_screen_edges_past_panels() {
        // a 1300x1040 screen with a 130 px bar on top, so the sheet starts below it
        let screen = Frame { x: 0, y: -130, w: 1300, h: 1040 };
        assert_eq!(edge_distances([260.0, 130.0], screen), [8.0, 2.0, 2.0, 6.0]);
    }

    #[test]
    fn stays_off_the_panels() {
        assert_eq!(keep_on([-50.0, 9999.0], (1000, 800)), [ORB_REACH, 800.0 - ORB_REACH]);
        assert_eq!(keep_on([500.0, 400.0], (1000, 800)), [500.0, 400.0]);
    }

    #[test]
    fn the_trail_is_short() {
        let mut trail = [[0.0; 2]; TRAIL];
        trail[TRAIL - 1] = [-ORB_UNIT * 20.0, 0.0];
        assert!((trail_offsets([0.0; 2], &trail)[TRAIL - 1][0] + TRAIL_MAX).abs() < 1e-3);
    }
}
