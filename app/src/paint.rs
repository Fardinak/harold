//! Text and simple shapes, drawn on the CPU for the overlay's text and menu.
//!
//! cosmic-text shapes and rasterises the text; shapes are drawn from their distance fields. A
//! `Canvas` is premultiplied RGBA in physical pixels, copied into a wl_shm buffer when done. These
//! are redrawn only when something on them changes, so the orb's GPU pass is never touched.
//!
//! Only the bundled Inter is loaded at first. If some text needs a character Inter doesn't have,
//! the system's fonts are loaded once, on a helper thread, and the text is drawn again.

use std::sync::mpsc;

use anyhow::Result;
use cosmic_text::{fontdb, Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache, Weight};
use smithay_client_toolkit::{
    reexports::client::protocol::wl_shm,
    shm::slot::{Buffer as ShmBuffer, SlotPool},
};

const INTER: &[u8] = include_bytes!("../assets/Inter-Medium.ttf");

/// Premultiplied RGBA, 0..1.
pub type Rgba = [f32; 4];

pub fn rgba(r: u8, g: u8, b: u8, a: f32) -> Rgba {
    [r as f32 / 255.0 * a, g as f32 / 255.0 * a, b as f32 / 255.0 * a, a]
}

/// An image being drawn, in physical pixels; `scale` of them to a logical one.
pub struct Canvas {
    pub w: usize,
    pub h: usize,
    pub scale: f32,
    px: Vec<Rgba>,
}

impl Canvas {
    /// `w` by `h` logical px.
    pub fn new(w: i32, h: i32, scale: f64) -> Self {
        let (pw, ph) = (physical(w, scale), physical(h, scale));
        Self { w: pw, h: ph, scale: scale as f32, px: vec![[0.0; 4]; pw * ph] }
    }

    fn blend(&mut self, x: usize, y: usize, c: Rgba, coverage: f32) {
        let p = &mut self.px[y * self.w + x];
        let k = 1.0 - c[3] * coverage;
        for i in 0..4 {
            p[i] = c[i] * coverage + p[i] * k;
        }
    }

    /// A rounded rectangle, in logical px.
    pub fn rounded_rect(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32, c: Rgba) {
        let s = self.scale;
        let (x, y, w, h, r) = (x * s, y * s, w * s, h * s, r * s);
        let (cx, cy, hw, hh) = (x + w / 2.0, y + h / 2.0, w / 2.0, h / 2.0);
        let (x0, x1) = ((x.floor().max(0.0)) as usize, ((x + w).ceil() as usize).min(self.w));
        let (y0, y1) = ((y.floor().max(0.0)) as usize, ((y + h).ceil() as usize).min(self.h));
        for py in y0..y1 {
            for px in x0..x1 {
                // signed distance from the edge, at the pixel's centre
                let dx = ((px as f32 + 0.5 - cx).abs() - (hw - r)).max(0.0);
                let dy = ((py as f32 + 0.5 - cy).abs() - (hh - r)).max(0.0);
                let inner = ((px as f32 + 0.5 - cx).abs() - (hw - r)).max((py as f32 + 0.5 - cy).abs() - (hh - r)).min(0.0);
                let d = dx.hypot(dy) + inner - r;
                let coverage = (0.5 - d).clamp(0.0, 1.0);
                if coverage > 0.0 {
                    self.blend(px, py, c, coverage);
                }
            }
        }
    }

    /// The dark panel behind the menu and the text: a thin light edge, then the fill.
    pub fn panel(&mut self, x: f32, y: f32, w: f32, h: f32, r: f32) {
        self.rounded_rect(x, y, w, h, r, rgba(255, 255, 255, 0.12));
        self.rounded_rect(x + 1.0, y + 1.0, w - 2.0, h - 2.0, r - 1.0, rgba(20, 21, 30, 0.96));
    }

    /// Fade all that's drawn so far.
    pub fn fade(&mut self, alpha: f32) {
        for p in &mut self.px {
            *p = p.map(|x| x * alpha);
        }
    }

    /// Copy into a new shared-memory buffer.
    pub fn to_shm(&self, pool: &mut SlotPool) -> Result<ShmBuffer> {
        let (buffer, bytes) =
            pool.create_buffer(self.w as i32, self.h as i32, self.w as i32 * 4, wl_shm::Format::Argb8888)?;
        for (out, p) in bytes.chunks_exact_mut(4).zip(&self.px) {
            let b = |x: f32| (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            out.copy_from_slice(&[b(p[2]), b(p[1]), b(p[0]), b(p[3])]); // ARGB, little-endian
        }
        Ok(buffer)
    }
}

/// Logical px to physical, as the compositor rounds a viewport's size.
pub fn physical(logical: i32, scale: f64) -> usize {
    (logical as f64 * scale).round().max(1.0) as usize
}

/// Shaped text, ready to draw.
pub struct Text {
    buffer: Buffer,
    pub width: f32, // logical px
}

pub struct Painter {
    fonts: FontSystem,
    swash: SwashCache,
    system: Option<mpsc::Receiver<fontdb::Database>>, // the system's fonts, while they load
    has_system: bool,
}

impl Painter {
    pub fn new() -> Self {
        let mut db = fontdb::Database::new();
        db.load_font_data(INTER.to_vec());
        let locale = std::env::var("LANG").ok().and_then(|l| l.split('.').next().map(|l| l.replace('_', "-")));
        Self {
            fonts: FontSystem::new_with_locale_and_db(locale.unwrap_or_else(|| "en-US".into()), db),
            swash: SwashCache::new(),
            system: None,
            has_system: false,
        }
    }

    /// The system's fonts have arrived: text drawn before may look different now.
    pub fn poll(&mut self) -> bool {
        let Some(db) = self.system.as_ref().and_then(|rx| rx.try_recv().ok()) else { return false };
        self.system = None;
        let locale = self.fonts.locale().to_string();
        self.fonts = FontSystem::new_with_locale_and_db(locale, db);
        self.swash = SwashCache::new();
        true
    }

    fn load_system_fonts(&mut self) {
        if self.has_system {
            return;
        }
        self.has_system = true;
        let (tx, rx) = mpsc::channel();
        let res = std::thread::Builder::new().name("fonts".into()).spawn(move || {
            let mut db = fontdb::Database::new();
            db.load_font_data(INTER.to_vec());
            db.load_system_fonts();
            let _ = tx.send(db);
        });
        if res.is_ok() {
            self.system = Some(rx);
        }
    }

    /// Lay out one line of `text`, `size` logical px high, for a canvas at `scale`.
    pub fn text(&mut self, text: &str, size: f32, scale: f32) -> Text {
        let mut buffer = Buffer::new(&mut self.fonts, Metrics::new(size * scale, size * 1.3 * scale));
        buffer.set_size(None, None);
        let attrs = Attrs::new().family(Family::Name("Inter")).weight(Weight::MEDIUM);
        buffer.set_text(text, &attrs, Shaping::Advanced, None);
        buffer.shape_until_scroll(&mut self.fonts, false);
        let mut width = 0.0f32;
        let mut missing = false;
        for run in buffer.layout_runs() {
            width = width.max(run.line_w);
            missing |= run.glyphs.iter().any(|g| g.glyph_id == 0 && !run.text[g.start..g.end].trim().is_empty());
        }
        if missing {
            self.load_system_fonts();
        }
        Text { buffer, width: width / scale }
    }

    /// Width of one line of `text`, in logical px.
    pub fn measure(&mut self, text: &str, size: f32) -> f32 {
        self.text(text, size, 1.0).width
    }

    /// Draw `text` with its top left at `x`, `y` (logical px), and only what falls inside
    /// `clip` (left, top, right, bottom).
    pub fn draw(&mut self, canvas: &mut Canvas, text: &mut Text, x: f32, y: f32, color: Rgba, clip: Option<[f32; 4]>) {
        let (ox, oy) = ((x * canvas.scale).round() as i32, (y * canvas.scale).round() as i32);
        let (w, h) = (canvas.w as i32, canvas.h as i32);
        let [x0, y0, x1, y1] = match clip {
            Some(c) => c.map(|v| (v * canvas.scale).round() as i32),
            None => [0, 0, w, h],
        };
        let (x0, y0, x1, y1) = (x0.max(0), y0.max(0), x1.min(w), y1.min(h));
        let mut mask = vec![0f32; canvas.w * canvas.h];
        text.buffer.draw(&mut self.fonts, &mut self.swash, Color::rgb(255, 255, 255), |gx, gy, gw, gh, c| {
            for yy in 0..gh as i32 {
                for xx in 0..gw as i32 {
                    let (px, py) = (ox + gx + xx, oy + gy + yy);
                    if px >= x0 && py >= y0 && px < x1 && py < y1 {
                        let m = &mut mask[py as usize * canvas.w + px as usize];
                        *m = (*m + c.a() as f32 / 255.0).min(1.0);
                    }
                }
            }
        });
        for (i, m) in mask.iter().enumerate() {
            if *m > 0.0 {
                canvas.blend(i % canvas.w, i / canvas.w, color, *m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measures_and_draws_inter() {
        let mut p = Painter::new();
        let short = p.measure("Hi.", 15.0);
        let long = p.measure("Hello there, how are you today?", 15.0);
        assert!(short > 10.0 && long > 4.0 * short, "{short} {long}");
        let mut c = Canvas::new(300, 40, 1.6);
        assert_eq!((c.w, c.h), (480, 64));
        let mut t = p.text("Hello", 15.0, 1.6);
        p.draw(&mut c, &mut t, 10.0, 10.0, [1.0; 4], None);
        let lit = c.px.iter().filter(|p| p[3] > 0.9).count();
        assert!(lit > 100, "{lit}");
        assert!(c.px.iter().all(|p| p[0] <= p[3] + 1e-4), "not premultiplied");
    }
}
