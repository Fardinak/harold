//! The floating animation: a Wayland layer-shell surface (overlay layer, transparent,
//! click-through) drawn by one wgpu shader, driven by `UiState`.
//!
//! The orb can be dragged. Its layer surface is an invisible sheet over the whole usable screen, so
//! pointer positions don't shift as the orb moves, and only a circle around the orb takes clicks.
//! The orb is drawn on a subsurface just large enough for what it is doing (see `App::frame_for`),
//! which moves and resizes in step with what is drawn on it.
//!
//! What is being said shows in a line of text under the orb, on a subsurface of its own, drawn on
//! the CPU (paint.rs) only when it changes (captions.rs decides what it says). A right click on
//! the orb opens its menu (menu.rs), an xdg popup that closes on a click elsewhere or Esc.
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
    delegate_compositor, delegate_keyboard, delegate_layer, delegate_output, delegate_pointer, delegate_registry,
    delegate_seat, delegate_shm, delegate_subcompositor, delegate_xdg_popup, delegate_xdg_shell, delegate_xdg_window,
    output::{OutputHandler, OutputState},
    reexports::client::{
        globals::registry_queue_init,
        protocol::{
            wl_keyboard::WlKeyboard, wl_output, wl_pointer::WlPointer, wl_seat::WlSeat, wl_shm,
            wl_subsurface::WlSubsurface, wl_surface,
        },
        Connection, Dispatch, Proxy, QueueHandle,
    },
    reexports::protocols::{
        wp::{
            cursor_shape::v1::client::wp_cursor_shape_device_v1::{Shape, WpCursorShapeDeviceV1},
            fractional_scale::v1::client::{
                wp_fractional_scale_manager_v1::{self, WpFractionalScaleManagerV1},
                wp_fractional_scale_v1::{self, WpFractionalScaleV1},
            },
            viewporter::client::{wp_viewport::{self, WpViewport}, wp_viewporter::{self, WpViewporter}},
        },
        xdg::shell::client::xdg_positioner::{self, ConstraintAdjustment, Gravity},
    },
    registry::{ProvidesRegistryState, RegistryState},
    registry_handlers,
    seat::{
        keyboard::{KeyEvent, KeyboardHandler, Keysym, Modifiers},
        pointer::{cursor_shape::CursorShapeManager, PointerEvent, PointerEventKind, PointerHandler, BTN_LEFT, BTN_RIGHT},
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

use crate::captions::{progress, Lines, Who};
use crate::menu::{Action, Key, Menu};
use crate::paint::{rgba, Canvas as Image, Painter};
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

/// How far the orb's centre stays from the edges of the usable screen, in px: just over its radius,
/// and at the bottom, enough for the line of text under it.
const ORB_REACH: f32 = 110.0;
const ORB_REACH_BELOW: f32 = 140.0;

/// The text's surface, in logical px (whole pixels at 1.2, 1.25, 1.33, 1.5, 1.6…), the size of
/// the text and the widest line, in its pill.
const TEXT_W: i32 = 420;
const TEXT_H: i32 = 60;
const TEXT_SIZE: f32 = 15.0;
const TEXT_MAX: f32 = 360.0;
/// The pill behind the text: its top on the surface, its height, and the space at its ends.
const PILL_TOP: f32 = 13.0;
const PILL_H: f32 = 34.0;
const PILL_PAD: f32 = 18.0;
/// From the orb's centre down to the pill.
const PILL_BELOW: f32 = 102.0;
/// The least space between the pill and the sides of its surface.
const TEXT_EDGE: f32 = 12.0;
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
/// `on_action` is called (on that thread) when the orb is clicked or its menu used; `phrase` is
/// the wake word, for the menu.
pub fn spawn(style: Style, ui: Arc<UiState>, phrase: String, on_action: impl Fn(Action) + Send + 'static) {
    let res = std::thread::Builder::new().name("overlay".into()).spawn(move || {
        if let Err(e) = run(style, ui, phrase, Box::new(on_action)) {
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

/// The line of text's surface, over the orb's. What was last drawn on it stays until it changes.
struct TextLayer {
    surface: wl_surface::WlSurface,
    sub: WlSubsurface,
    viewport: WpViewport,
    buffer: Option<Buffer>,
    at: (i32, i32), // logical px on the sheet
    home: [f32; 2], // where the orb was when it was drawn
}

impl Drop for TextLayer {
    fn drop(&mut self) {
        self.viewport.destroy();
        self.sub.destroy();
        self.surface.destroy();
    }
}

/// The open menu. `popup` must be the last to go: the viewport is for its surface.
struct OpenMenu {
    viewport: WpViewport,
    menu: Menu,
    buffer: Option<Buffer>,
    popup: Popup,
}

impl Drop for OpenMenu {
    fn drop(&mut self) {
        self.viewport.destroy();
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

/// Keep the whole orb, and the line of text under it, on a sheet of this size, off the panels
/// around it.
fn keep_on(pos: [f32; 2], sheet: (i32, i32)) -> [f32; 2] {
    let fit = |x: f32, size: i32, after: f32| x.min(size as f32 - after).max(ORB_REACH);
    [fit(pos[0], sheet.0, ORB_REACH), fit(pos[1], sheet.1, ORB_REACH_BELOW)]
}

/// The smallest step in logical px that lands on whole pixels at `scale`, if it's small enough to
/// snap positions to.
fn grid(scale: f64) -> i32 {
    let n = (scale * 120.0).round() as i32;
    let gcd = |mut a: i32, mut b: i32| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let step = 120 / gcd(n.max(1), 120);
    if step <= 10 { step } else { 1 }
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
    xdg: Option<XdgShell>,       // for `probe_edge` and the menu
    probe: Option<Popup>,        // waiting for an answer; must drop before `layer`
    menu: Option<OpenMenu>,      // must drop before `layer`
    edge: Edge,
    gaps: (i32, i32), // what panels take up on the right and bottom of the screen
    seen: Vec<Seen>,
    output: Option<wl_output::WlOutput>, // the screen we're on
    sheet: (i32, i32),                   // logical size of the layer surface
    frame: Frame,                        // what the surface we draw on covers of it
    canvas: Option<Canvas>,              // orb only, while shown; must drop after `gpu`
    orb: Option<OrbGlobals>,             // orb only
    text: Option<TextLayer>,             // orb only, while shown
    lines: Lines,
    redraw_text: bool,
    text_up: bool, // there is text on its surface
    fractional: Option<WpFractionalScaleV1>, // the layer surface's, while shown
    frac_scale: Option<f64>, // the exact scale, if the compositor says
    seats: SeatState,
    seat: Option<WlSeat>,
    keyboard: Option<WlKeyboard>,
    pointer: Option<(WlPointer, Option<WpCursorShapeDeviceV1>)>,
    cursors: Option<CursorShapeManager>,
    entered: u32, // serial of the pointer's last arrival, needed to change its shape
    grab: Option<Grab>,
    target: Target,
    positions: HashMap<String, [f32; 2]>,
    style: Style,
    scale: i32,
    ui: Arc<UiState>,
    phrase: String,
    on_action: Box<dyn Fn(Action)>,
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
    pool: SlotPool, // for the text and the menu too
    clear: Buffer,  // one transparent pixel
    viewporter: WpViewporter,
    subcompositor: SubcompositorState,
    fractional: Option<WpFractionalScaleManagerV1>,
    painter: Painter,
}

fn run(style: Style, ui: Arc<UiState>, phrase: String, on_action: Box<dyn Fn(Action)>) -> Result<()> {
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
            ui.want_captions();
            Some(OrbGlobals {
                shm,
                pool,
                clear,
                viewporter: globals.bind(&qh, 1..=1, ()).context("the compositor has no viewporter")?,
                subcompositor: SubcompositorState::bind(compositor.wl_compositor().clone(), &globals, &qh)
                    .context("wl_subcompositor missing")?,
                fractional: globals.bind(&qh, 1..=1, ()).ok(),
                painter: Painter::new(),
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
        menu: None,
        edge: Edge::Known,
        gaps: (0, 0),
        seen: Vec::new(),
        output: None,
        sheet: (0, 0),
        frame: Frame { x: 0, y: 0, w: w as i32, h: h as i32 },
        canvas: None,
        orb,
        text: None,
        lines: Lines::default(),
        redraw_text: false,
        text_up: false,
        fractional: None,
        frac_scale: None,
        seats: SeatState::new(&globals, &qh),
        seat: None,
        keyboard: None,
        pointer: None,
        cursors: CursorShapeManager::bind(&globals, &qh).ok(),
        entered: 0,
        grab: None,
        target: Target::Nothing,
        positions: if style == Style::Orb { load_positions() } else { HashMap::new() },
        style,
        scale: 1,
        ui,
        phrase,
        on_action,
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
            self.fractional = orb.fractional.as_ref().map(|m| m.get_fractional_scale(layer.wl_surface(), qh, ()));
            let (sub, surface) = orb.subcompositor.create_subsurface(layer.wl_surface().clone(), qh); // above the orb's
            surface.set_input_region(Some(region.wl_region())); // clicks go through it
            let viewport = orb.viewporter.get_viewport(&surface, qh, ());
            self.text = Some(TextLayer { surface, sub, viewport, buffer: None, at: (0, 0), home: [0.0; 2] });
            self.text_up = false;
            self.lines.reset();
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
        self.menu = None;
        self.text = None;
        self.text_up = false;
        self.lines.reset();
        if let Some(f) = self.fractional.take() {
            f.destroy();
        }
        self.output = None;
        self.gpu = None; // before the surface it draws into
        self.canvas = None;
        self.layer = None; // dropping it destroys the surface
        let _ = self.conn.flush();
    }

    /// The scale to draw text and the menu at.
    fn paint_scale(&self) -> f64 {
        self.frac_scale.unwrap_or(self.scale as f64)
    }

    /// Take what is to be shown from the feed, and draw the text's surface if it changed.
    fn update_text(&mut self) {
        let now = Instant::now();
        let taken = self.ui.captions().map(|mut c| c.take(self.ui.played())).unwrap_or_default();
        let (shown, visible) = (self.ui.show_text(), self.ui.visible());
        let Some(orb) = &mut self.orb else { return };
        self.redraw_text |= orb.painter.poll();
        if !shown || !visible {
            self.lines.reset();
        } else {
            let before = (self.lines.current.clone(), self.lines.leaving.is_some());
            let painter = &mut orb.painter;
            let mut width = |text: &str| painter.measure(text, TEXT_SIZE);
            if let Some(user) = &taken.user {
                self.lines.user(user.as_deref(), now, &mut width, TEXT_MAX);
            }
            if taken.cut {
                self.lines.end();
            }
            for (i, word) in taken.words.iter().enumerate() {
                // the words said at the same moment come before the ones still to be said
                let mut next = taken.words[i + 1..].to_vec();
                next.extend_from_slice(&taken.upcoming);
                self.lines.word(word, &next, now, &mut width, TEXT_MAX);
            }
            self.lines.tick(now, self.ui.mode());
            self.redraw_text |= before != (self.lines.current.clone(), self.lines.leaving.is_some());
        }

        // not while the orb is flying or dragged: its trail would run through the text
        let a = &self.anim;
        let moving = a.show < 1.0
            || self.grab.as_ref().is_some_and(|g| g.moved)
            || trail_offsets(a.pos, &a.trail)[TRAIL - 1].iter().any(|x| x.abs() > 0.01);
        let up = !moving && !self.lines.is_empty();
        let home = a.pos;
        let redraw = self.redraw_text || self.lines.animating(now);
        let scale = self.paint_scale();
        let at = self.text_place(home, scale);
        let Some(text) = &mut self.text else { return };
        if !up {
            if self.text_up {
                text.surface.attach(None, 0, 0);
                text.surface.commit(); // takes effect with the sheet's commit
                text.buffer = None;
                self.text_up = false;
            }
            self.redraw_text = true; // when it comes back
            return;
        }
        if at != text.at {
            text.sub.set_position(at.0, at.1);
            text.at = at;
        }
        if !redraw && self.text_up && home == text.home {
            return;
        }
        let Some(orb) = &mut self.orb else { return };
        let image = draw_lines(&self.lines, &mut orb.painter, home[0] - at.0 as f32, scale, now);
        match image.to_shm(&mut orb.pool) {
            Ok(buffer) => {
                if let Err(e) = buffer.attach_to(&text.surface) {
                    log::warn!("overlay: text: {e}");
                    return;
                }
                text.surface.damage_buffer(0, 0, image.w as i32, image.h as i32);
                text.viewport.set_destination(TEXT_W, TEXT_H);
                text.surface.commit();
                text.buffer = Some(buffer);
                text.home = home;
                self.text_up = true;
                self.redraw_text = false;
            }
            Err(e) => log::warn!("overlay: text: {e:#}"),
        }
    }

    /// Where the text's surface goes: its pill centred under the orb, moved sideways if that
    /// would be off the sheet, on whole pixels.
    fn text_place(&self, orb: [f32; 2], scale: f64) -> (i32, i32) {
        let screen = self.screen();
        let step = grid(scale);
        let snap = |x: f32, origin: i32| {
            // the screen's top left is on a pixel; the sheet's may not be
            let abs = x as i32 - origin;
            abs.div_euclid(step) * step + origin
        };
        let x = (orb[0] - TEXT_W as f32 / 2.0).clamp(0.0, (self.sheet.0 - TEXT_W).max(0) as f32);
        let y = orb[1] + PILL_BELOW - PILL_TOP;
        (snap(x, screen.x), snap(y, screen.y))
    }

    /// The right button went down on the orb: open its menu there.
    fn open_menu(&mut self, qh: &QueueHandle<Self>, at: (f64, f64), serial: u32) {
        self.menu = None;
        let scale = self.paint_scale();
        let step = grid(scale);
        let screen = self.screen();
        let menu = Menu::new(&self.phrase, self.ui.wake(), self.ui.show_text());
        let (w, h) = menu.size(step);
        let (Some(xdg), Some(layer), Some(seat), Some(orb)) = (&self.xdg, &self.layer, &self.seat, &self.orb) else { return };
        let Ok(pos) = XdgPositioner::new(xdg) else { return };
        let snap = |x: f64, origin: i32| (x as i32 - origin).div_euclid(step) * step + origin;
        pos.set_size(w, h);
        pos.set_anchor_rect(snap(at.0, screen.x), snap(at.1, screen.y), 1, 1);
        pos.set_anchor(xdg_positioner::Anchor::TopLeft);
        pos.set_gravity(Gravity::BottomRight);
        pos.set_constraint_adjustment(
            ConstraintAdjustment::FlipX | ConstraintAdjustment::FlipY | ConstraintAdjustment::SlideX | ConstraintAdjustment::SlideY,
        );
        let surface = self.compositor.create_surface(qh);
        let Ok(popup) = Popup::from_surface(None, &pos, qh, surface, xdg) else { return };
        layer.get_popup(popup.xdg_popup());
        popup.xdg_popup().grab(seat, serial); // the compositor closes it on a click outside
        let viewport = orb.viewporter.get_viewport(popup.wl_surface(), qh, ());
        viewport.set_destination(w, h);
        popup.wl_surface().commit();
        self.menu = Some(OpenMenu { viewport, menu, buffer: None, popup });
    }

    fn draw_menu(&mut self) {
        let scale = self.paint_scale();
        let step = grid(scale);
        let (Some(open), Some(orb)) = (&mut self.menu, &mut self.orb) else { return };
        let image = open.menu.draw(&mut orb.painter, scale, step);
        let surface = open.popup.wl_surface();
        match image.to_shm(&mut orb.pool) {
            Ok(buffer) if buffer.attach_to(surface).is_ok() => {
                surface.damage_buffer(0, 0, image.w as i32, image.h as i32);
                surface.commit();
                open.buffer = Some(buffer);
            }
            Ok(_) => {}
            Err(e) => log::warn!("overlay: menu: {e:#}"),
        }
    }

    /// A row of the menu was used. It stays open, showing the switch's new state.
    fn act(&mut self, action: Action) {
        match action {
            Action::Wake(on) => self.ui.set_wake(Some(on)), // at once; the conversation confirms it
            Action::ShowText(on) => self.ui.set_show_text(on),
            Action::Interrupt => {}
        }
        (self.on_action)(action);
        self.draw_menu();
    }

    fn menu_pointer(&mut self, e: &PointerEvent) {
        let Some(open) = &mut self.menu else { return };
        let at = open.menu.row_at(e.position.0, e.position.1);
        match e.kind {
            PointerEventKind::Enter { serial } => {
                open.menu.hot = at;
                self.entered = serial;
                self.set_cursor(Shape::Default);
                self.draw_menu();
            }
            PointerEventKind::Motion { .. } if open.menu.hot != at => {
                open.menu.hot = at;
                self.draw_menu();
            }
            PointerEventKind::Leave { .. } => {
                open.menu.hot = None;
                self.draw_menu();
            }
            PointerEventKind::Release { button: BTN_LEFT, .. } => {
                if let Some(action) = at.and_then(|i| open.menu.activate(i)) {
                    self.act(action);
                }
            }
            _ => {}
        }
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
            self.update_text();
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
    fn configure(&mut self, _: &Connection, _: &QueueHandle<Self>, popup: &Popup, c: PopupConfigure) {
        if self.menu.as_ref().is_some_and(|m| m.popup == *popup) {
            self.draw_menu();
            return;
        }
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
    fn done(&mut self, _: &Connection, _: &QueueHandle<Self>, popup: &Popup) {
        if self.menu.as_ref().is_some_and(|m| m.popup == *popup) {
            self.menu = None;
            return;
        }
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
        if self.style == Style::Orb && capability == Capability::Keyboard && self.keyboard.is_none() {
            self.keyboard = self.seats.get_keyboard(qh, &seat, None).ok(); // for the menu; it only hears that
        }
        if capability == Capability::Pointer && self.pointer.is_none() {
            self.seat = Some(seat.clone());
            if let Ok(pointer) = self.seats.get_pointer(qh, &seat) {
                let shape = self.cursors.as_ref().map(|c| c.get_shape_device(&pointer, qh));
                self.pointer = Some((pointer, shape));
            }
        }
    }
    fn remove_capability(&mut self, _: &Connection, _: &QueueHandle<Self>, _: WlSeat, capability: Capability) {
        if capability == Capability::Keyboard {
            if let Some(k) = self.keyboard.take() {
                k.release();
            }
        }
        if capability == Capability::Pointer {
            self.menu = None;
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

impl KeyboardHandler for App {
    fn enter(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlKeyboard, _: &wl_surface::WlSurface, _: u32, _: &[u32], _: &[Keysym]) {}
    fn leave(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlKeyboard, _: &wl_surface::WlSurface, _: u32) {}
    fn press_key(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlKeyboard, _: u32, event: KeyEvent) {
        let Some(open) = &mut self.menu else { return };
        match open.menu.key(event.keysym) {
            Key::Nothing => {}
            Key::Redraw => self.draw_menu(),
            Key::Close => self.menu = None,
            Key::Act(action) => self.act(action),
        }
    }
    fn release_key(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlKeyboard, _: u32, _: KeyEvent) {}
    fn update_modifiers(&mut self, _: &Connection, _: &QueueHandle<Self>, _: &WlKeyboard, _: u32, _: Modifiers, _: u32) {}
}

impl PointerHandler for App {
    fn pointer_frame(&mut self, _: &Connection, qh: &QueueHandle<Self>, _: &WlPointer, events: &[PointerEvent]) {
        for e in events {
            if self.menu.as_ref().is_some_and(|m| *m.popup.wl_surface() == e.surface) {
                self.menu_pointer(e);
                continue;
            }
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
                PointerEventKind::Press { button: BTN_RIGHT, serial, .. } if self.ui.visible() && self.grab.is_none() => {
                    self.open_menu(qh, e.position, serial);
                }
                PointerEventKind::Motion { .. } => self.drag(e.position),
                PointerEventKind::Release { button: BTN_LEFT, .. } => {
                    if self.grab.as_ref().is_some_and(|g| !g.moved) {
                        (self.on_action)(Action::Interrupt);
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

impl Dispatch<WpFractionalScaleManagerV1, ()> for App {
    fn event(_: &mut Self, _: &WpFractionalScaleManagerV1, _: wp_fractional_scale_manager_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {}
}
impl Dispatch<WpFractionalScaleV1, ()> for App {
    fn event(app: &mut Self, _: &WpFractionalScaleV1, e: wp_fractional_scale_v1::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let wp_fractional_scale_v1::Event::PreferredScale { scale } = e {
            let scale = scale as f64 / 120.0;
            if app.frac_scale != Some(scale) {
                app.frac_scale = Some(scale);
                app.redraw_text = true;
                app.draw_menu();
            }
        }
    }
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
delegate_keyboard!(App);
delegate_shm!(App);
delegate_subcompositor!(App);

/// Centred on `centre`, moved sideways if it would leave its surface.
fn pill_left(centre: f32, width: f32) -> f32 {
    (centre - width / 2.0).min(TEXT_W as f32 - TEXT_EDGE - width).max(TEXT_EDGE)
}

/// Draw the text's surface: a pill, and in it the current line coming in as the one before rises
/// out of its way. `centre`: the orb's, in logical px from the surface's left.
fn draw_lines(lines: &Lines, painter: &mut Painter, centre: f32, scale: f64, now: Instant) -> Image {
    let mut image = Image::new(TEXT_W, TEXT_H, scale);
    let coming = lines.current.as_ref().map_or(0.0, |l| progress(l.since, now));
    let going = lines.leaving.as_ref().map_or(0.0, |(l, _)| 1.0 - progress(l.since, now));
    // one line replacing another keeps the pill; otherwise it comes and goes with its line
    let replacing = lines.current.is_some() && lines.leaving.as_ref().is_some_and(|(_, rise)| *rise > 0.0);

    let width = lines.room(now) + 2.0 * PILL_PAD;
    let left = pill_left(centre, width);
    image.panel(left, PILL_TOP, width, PILL_H, PILL_H / 2.0);
    let clip = [left + PILL_PAD / 2.0, PILL_TOP + 1.0, left + width - PILL_PAD / 2.0, PILL_TOP + PILL_H - 1.0];
    let top = PILL_TOP + (PILL_H - TEXT_SIZE * 1.3) / 2.0;

    let leaving = lines.leaving.iter().map(|(l, rise)| (l, going, -rise * (1.0 - going)));
    let current = lines.current.iter().map(|l| (l, coming, 0.0));
    for (line, alpha, dy) in leaving.chain(current) {
        let mut text = painter.text(&line.text, TEXT_SIZE, scale as f32);
        let white = if line.who == Who::Harold { 0.97 } else { 0.72 };
        let alpha = if replacing { alpha } else { 1.0 };
        painter.draw(&mut image, &mut text, left + PILL_PAD, top + dy, rgba(255, 255, 255, white * alpha), Some(clip));
    }
    if !replacing {
        image.fade(coming.max(going));
    }
    image
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_land_on_whole_pixels() {
        assert_eq!([1.0, 1.25, 1.5, 1.6, 2.0, 4.0 / 3.0].map(grid), [1, 4, 2, 5, 1, 3]);
        for s in [1.25, 1.5, 1.6, 4.0 / 3.0] {
            assert!(((TEXT_W * grid(s)) as f64 * s).fract().abs() < 1e-6 && TEXT_W % grid(s) == 0 && TEXT_H % grid(s) == 0);
        }
    }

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
        assert_eq!(keep_on([-50.0, 9999.0], (1000, 800)), [ORB_REACH, 800.0 - ORB_REACH_BELOW]);
        assert_eq!(keep_on([500.0, 400.0], (1000, 800)), [500.0, 400.0]);
    }

    #[test]
    fn the_pill_stays_on_its_surface() {
        // the orb as close to the sides as it goes, and the widest line
        let width = TEXT_MAX + 2.0 * PILL_PAD;
        for centre in [ORB_REACH, TEXT_W as f32 / 2.0, TEXT_W as f32 - ORB_REACH] {
            let left = pill_left(centre, width);
            assert!(left >= TEXT_EDGE && left + width <= TEXT_W as f32 - TEXT_EDGE, "{left}");
        }
        assert!(PILL_BELOW + PILL_H < ORB_REACH_BELOW);
        assert!(PILL_TOP + PILL_H <= TEXT_H as f32);
    }

    #[test]
    fn the_trail_is_short() {
        let mut trail = [[0.0; 2]; TRAIL];
        trail[TRAIL - 1] = [-ORB_UNIT * 20.0, 0.0];
        assert!((trail_offsets([0.0; 2], &trail)[TRAIL - 1][0] + TRAIL_MAX).abs() < 1e-3);
    }
}
