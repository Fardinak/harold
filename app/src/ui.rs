//! State shared between the audio callbacks, the conversation loop and the overlay.
//! The levels are lock-free: the audio threads write them in real time and the overlay reads
//! them every frame. Visibility uses a condvar so a hidden overlay can sleep.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::captions::Feed;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mode {
    Idle = 0,
    Listening = 1, // the user is talking
    Thinking = 2,  // a response is being generated, nothing playing yet
    Speaking = 3,  // Harold's audio is playing (derived from the speaker, see `UiState::mode`)
}

pub struct UiState {
    epoch: Instant,
    mode: AtomicU8,
    mic: AtomicU32,   // f32 bits, 0..1
    voice: AtomicU32, // f32 bits, 0..1
    tasks: AtomicU32,
    last_sound_ms: AtomicU64, // ms since epoch + 1 of the last audible speaker block; 0 = never
    visible: Mutex<bool>,     // overlay shown (Harold active, or speaking while paused)
    visible_cv: Condvar,
    wake: AtomicU8,           // 0: no wake word detector, 1: off, 2: on
    show_text: AtomicBool,    // the line of text under the orb
    captions_wanted: AtomicBool, // an overlay that shows text is running
    played: AtomicU64,        // samples the speaker has played, ever
    captions: Mutex<Feed>,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            epoch: Instant::now(),
            mode: AtomicU8::new(Mode::Idle as u8),
            mic: AtomicU32::new(0),
            voice: AtomicU32::new(0),
            tasks: AtomicU32::new(0),
            last_sound_ms: AtomicU64::new(0),
            visible: Mutex::new(false),
            visible_cv: Condvar::new(),
            wake: AtomicU8::new(0),
            show_text: AtomicBool::new(true),
            captions_wanted: AtomicBool::new(false),
            played: AtomicU64::new(0),
            captions: Mutex::new(Feed::default()),
        }
    }
}

impl UiState {
    pub fn set_mode(&self, m: Mode) {
        self.mode.store(m as u8, Relaxed);
    }

    /// What the overlay shows: the conversation's mode, or Speaking while audio plays.
    pub fn mode(&self) -> Mode {
        if self.since_sound() < Duration::from_millis(250) {
            return Mode::Speaking;
        }
        match self.mode.load(Relaxed) {
            1 => Mode::Listening,
            2 => Mode::Thinking,
            3 => Mode::Speaking,
            _ => Mode::Idle,
        }
    }

    pub fn set_mic(&self, v: f32) {
        self.mic.store(v.to_bits(), Relaxed);
    }
    pub fn mic(&self) -> f32 {
        f32::from_bits(self.mic.load(Relaxed))
    }
    pub fn set_voice(&self, v: f32) {
        self.voice.store(v.to_bits(), Relaxed);
    }
    pub fn voice(&self) -> f32 {
        f32::from_bits(self.voice.load(Relaxed))
    }
    pub fn set_tasks(&self, n: u32) {
        self.tasks.store(n, Relaxed);
    }
    pub fn tasks(&self) -> u32 {
        self.tasks.load(Relaxed)
    }

    pub fn set_visible(&self, v: bool) {
        let mut g = self.visible.lock().unwrap();
        if *g != v {
            *g = v;
            self.visible_cv.notify_all();
        }
    }
    pub fn visible(&self) -> bool {
        *self.visible.lock().unwrap()
    }
    /// Block until the overlay should be shown.
    pub fn wait_visible(&self) {
        let mut g = self.visible.lock().unwrap();
        while !*g {
            g = self.visible_cv.wait(g).unwrap();
        }
    }

    /// The wake word: None without a detector, else whether it's on.
    pub fn set_wake(&self, on: Option<bool>) {
        self.wake.store(on.map_or(0, |on| 1 + on as u8), Relaxed);
    }
    pub fn wake(&self) -> Option<bool> {
        match self.wake.load(Relaxed) {
            0 => None,
            w => Some(w == 2),
        }
    }

    pub fn set_show_text(&self, on: bool) {
        self.show_text.store(on, Relaxed);
    }
    pub fn show_text(&self) -> bool {
        self.show_text.load(Relaxed)
    }

    /// The overlay shows text: from now on, feed it.
    pub fn want_captions(&self) {
        self.captions_wanted.store(true, Relaxed);
    }
    /// The words waiting to be shown, if anyone shows them.
    pub fn captions(&self) -> Option<MutexGuard<'_, Feed>> {
        self.captions_wanted.load(Relaxed).then(|| self.captions.lock().unwrap())
    }
    /// What the user has said so far in this turn (cascade only).
    pub fn set_user_caption(&self, text: Option<String>) {
        if let Some(mut c) = self.captions() {
            c.set_user(text);
        }
    }

    pub fn set_played(&self, samples: u64) {
        self.played.store(samples, Relaxed);
    }
    pub fn played(&self) -> u64 {
        self.played.load(Relaxed)
    }

    pub fn mark_sound(&self) {
        self.last_sound_ms.store(self.epoch.elapsed().as_millis() as u64 + 1, Relaxed);
    }
    fn since_sound(&self) -> Duration {
        match self.last_sound_ms.load(Relaxed) {
            0 => Duration::MAX,
            ms => self.epoch.elapsed().saturating_sub(Duration::from_millis(ms - 1)),
        }
    }
}

/// Map an RMS level in dBFS to 0..1 for the animation.
pub fn level_from_db(db: f32, floor: f32, range: f32) -> f32 {
    ((db - floor) / range).clamp(0.0, 1.0)
}
