//! The orb's menu, opened with a right click: a list of rows, each a switch for now. A later
//! "Settings…" is one more entry in `Menu::new`. The overlay shows it in an xdg popup; this file
//! only lays it out, draws it and says what a click or key does.

use crate::paint::{rgba, Canvas, Painter};

/// What the user asked for, from the orb or its menu.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Action {
    /// Stop talking (a left click on the orb).
    Interrupt,
    /// Listen for the wake word while paused, or not.
    Wake(bool),
    /// Show the line of text under the orb, or not.
    ShowText(bool),
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Wake,
    ShowText,
}

struct Row {
    kind: Kind,
    label: String,
    hint: Option<String>,
    on: bool,
    enabled: bool,
}

pub enum Key {
    Nothing,
    Redraw,
    Close,
    Act(Action),
}

pub struct Menu {
    rows: Vec<Row>,
    /// The row under the pointer, or picked with the arrow keys.
    pub hot: Option<usize>,
}

const WIDTH: i32 = 300;
const PAD: f32 = 6.0;
const ROW: f32 = 40.0;
const ROW_WITH_HINT: f32 = 56.0;
const LABEL: f32 = 14.0;
const HINT: f32 = 12.0;
const INSET: f32 = 14.0; // text from the row's edge

impl Menu {
    /// `wake`: None if there is no wake word to listen for.
    pub fn new(phrase: &str, wake: Option<bool>, show_text: bool) -> Self {
        let rows = vec![
            Row {
                kind: Kind::Wake,
                label: format!("Listen for \u{201c}{phrase}\u{201d}"),
                hint: Some(match wake {
                    Some(_) => "Wakes him while he\u{2019}s paused".into(),
                    None => "Record it first: harold wake record".into(),
                }),
                on: wake == Some(true),
                enabled: wake.is_some(),
            },
            Row { kind: Kind::ShowText, label: "Show text".into(), hint: None, on: show_text, enabled: true },
        ];
        Self { rows, hot: None }
    }

    fn heights(&self) -> impl Iterator<Item = f32> + '_ {
        self.rows.iter().map(|r| if r.hint.is_some() { ROW_WITH_HINT } else { ROW })
    }

    /// Logical size, rounded up to whole multiples of `step`.
    pub fn size(&self, step: i32) -> (i32, i32) {
        let h = (2.0 * PAD + self.heights().sum::<f32>()).ceil() as i32;
        let up = |x: i32| (x + step - 1) / step * step;
        (up(WIDTH), up(h))
    }

    /// The row at `x`, `y` (logical px from the menu's top left).
    pub fn row_at(&self, x: f64, y: f64) -> Option<usize> {
        if x < PAD as f64 || x > (WIDTH as f32 - PAD) as f64 {
            return None;
        }
        let mut top = PAD as f64;
        for (i, h) in self.heights().enumerate() {
            if y >= top && y < top + h as f64 {
                return self.rows[i].enabled.then_some(i);
            }
            top += h as f64;
        }
        None
    }

    /// Flip the row's switch, and say so.
    pub fn activate(&mut self, i: usize) -> Option<Action> {
        let row = self.rows.get_mut(i).filter(|r| r.enabled)?;
        row.on = !row.on;
        Some(match row.kind {
            Kind::Wake => Action::Wake(row.on),
            Kind::ShowText => Action::ShowText(row.on),
        })
    }

    /// Arrows move between rows, Enter or Space flips one, Esc closes.
    pub fn key(&mut self, key: smithay_client_toolkit::seat::keyboard::Keysym) -> Key {
        use smithay_client_toolkit::seat::keyboard::Keysym as K;
        let enabled: Vec<usize> = (0..self.rows.len()).filter(|&i| self.rows[i].enabled).collect();
        let at = self.hot.and_then(|h| enabled.iter().position(|&i| i == h));
        let step = |d: isize| {
            let n = enabled.len() as isize;
            if n == 0 {
                return None;
            }
            let next = match at {
                Some(a) => (a as isize + d).rem_euclid(n),
                None if d > 0 => 0,
                None => n - 1,
            };
            Some(enabled[next as usize])
        };
        match key {
            K::Escape => Key::Close,
            K::Down | K::Tab => {
                self.hot = step(1);
                Key::Redraw
            }
            K::Up | K::ISO_Left_Tab => {
                self.hot = step(-1);
                Key::Redraw
            }
            K::Return | K::KP_Enter | K::space => match self.hot.and_then(|i| self.activate(i)) {
                Some(a) => Key::Act(a),
                None => Key::Nothing,
            },
            _ => Key::Nothing,
        }
    }

    pub fn draw(&self, painter: &mut Painter, scale: f64, step: i32) -> Canvas {
        let (w, h) = self.size(step);
        let mut c = Canvas::new(w, h, scale);
        let (w, h) = (w as f32, h as f32);
        c.panel(0.0, 0.0, w, h, 12.0);
        let s = c.scale;
        let mut top = PAD;
        for (i, (row, rh)) in self.rows.iter().zip(self.heights()).enumerate() {
            if self.hot == Some(i) {
                c.rounded_rect(PAD, top, w - 2.0 * PAD, rh, 8.0, rgba(255, 255, 255, 0.08));
            }
            let dim = if row.enabled { 1.0 } else { 0.45 };
            let label_y = if row.hint.is_some() { top + 9.0 } else { top + (rh - LABEL * 1.3) / 2.0 };
            let mut label = painter.text(&row.label, LABEL, s);
            painter.draw(&mut c, &mut label, PAD + INSET, label_y, rgba(255, 255, 255, 0.94 * dim), None);
            if let Some(hint) = &row.hint {
                let mut hint = painter.text(hint, HINT, s);
                painter.draw(&mut c, &mut hint, PAD + INSET, label_y + LABEL * 1.3 + 3.0, rgba(255, 255, 255, 0.55 * dim), None);
            }
            // the switch: a pill with a knob, on the right in the orb's blue when on
            let (sw, sh) = (34.0, 20.0);
            let (sx, sy) = (w - PAD - INSET - sw, top + (rh - sh) / 2.0);
            let track = if row.on { rgba(74, 144, 255, dim) } else { rgba(255, 255, 255, 0.20 * dim) };
            c.rounded_rect(sx, sy, sw, sh, sh / 2.0, track);
            let knob = sh - 6.0;
            let kx = if row.on { sx + sw - 3.0 - knob } else { sx + 3.0 };
            c.rounded_rect(kx, sy + 3.0, knob, knob, knob / 2.0, rgba(255, 255, 255, dim));
            top += rh;
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smithay_client_toolkit::seat::keyboard::Keysym;

    #[test]
    fn switches_flip_and_say_so() {
        let mut m = Menu::new("Hey Harold", Some(false), true);
        assert_eq!(m.row_at(50.0, 20.0), Some(0));
        assert_eq!(m.row_at(50.0, 70.0), Some(1));
        assert_eq!(m.row_at(2.0, 20.0), None);
        assert_eq!(m.activate(0), Some(Action::Wake(true)));
        assert_eq!(m.activate(1), Some(Action::ShowText(false)));
        assert_eq!(m.size(5), (300, 110));
    }

    #[test]
    fn without_a_wake_word_its_row_is_off_limits() {
        let mut m = Menu::new("Hey Harold", None, true);
        assert_eq!(m.row_at(50.0, 20.0), None);
        assert_eq!(m.activate(0), None);
        assert!(matches!(m.key(Keysym::Down), Key::Redraw));
        assert_eq!(m.hot, Some(1));
        assert!(matches!(m.key(Keysym::Down), Key::Redraw));
        assert_eq!(m.hot, Some(1)); // the only row it can go to
        assert!(matches!(m.key(Keysym::Return), Key::Act(Action::ShowText(false))));
        assert!(matches!(m.key(Keysym::Escape), Key::Close));
    }

    #[test]
    fn draws() {
        let mut p = Painter::new();
        let c = Menu::new("Hey Harold", Some(true), false).draw(&mut p, 1.6, 5);
        assert_eq!((c.w, c.h), (480, 176));
    }
}
