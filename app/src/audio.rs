//! Microphone, speaker and a small energy-based voice activity detector.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{mpsc as std_mpsc, Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use tokio::sync::mpsc;

use crate::captions::Passage;
pub use crate::config::VadConfig;
use crate::config::{expand, VadEngine};
use crate::silero::{Silero, SileroModel};
use crate::ui::{level_from_db, UiState};

pub const MIC_RATE: u32 = 16000; // LFM3-Audio's encoder rate, so the server doesn't need to resample
pub const FRAME_MS: u32 = 20;
pub const FRAME_SAMPLES: usize = (MIC_RATE * FRAME_MS / 1000) as usize;

pub type Frame = Vec<i16>;

fn find_device(input: bool, name: Option<&str>) -> Result<cpal::Device> {
    let host = cpal::default_host();
    match name {
        None => if input { host.default_input_device() } else { host.default_output_device() }
            .ok_or_else(|| anyhow!("no default {} device", if input { "input" } else { "output" })),
        Some(want) => {
            let devices: Vec<_> = if input { host.input_devices()?.collect() } else { host.output_devices()?.collect() };
            devices
                .into_iter()
                .find(|d| d.name().map(|n| n.contains(want)).unwrap_or(false))
                .ok_or_else(|| anyhow!("no audio device matching {want:?} (see --list-devices)"))
        }
    }
}

pub fn list_devices() -> Result<()> {
    let host = cpal::default_host();
    println!("Input devices:");
    for d in host.input_devices()? {
        println!("  {}", d.name().unwrap_or_else(|_| "?".into()));
    }
    println!("Output devices:");
    for d in host.output_devices()? {
        println!("  {}", d.name().unwrap_or_else(|_| "?".into()));
    }
    Ok(())
}

/// RMS level in dBFS, ignoring DC offset (the T2 mic has a constant one at -43 dB).
pub fn rms_db(x: &[f32]) -> f32 {
    if x.is_empty() {
        return -100.0;
    }
    let n = x.len() as f64;
    let mean = x.iter().map(|&s| s as f64).sum::<f64>() / n;
    let var = x.iter().map(|&s| (s as f64 - mean).powi(2)).sum::<f64>() / n;
    (20.0 * (var.sqrt() + 1e-9).log10()) as f32
}

fn frame_db(frame: &[i16]) -> f32 {
    let f: Vec<f32> = frame.iter().map(|&s| s as f32 / 32768.0).collect();
    rms_db(&f)
}

// ---------------------------------------------------------------- mic

type MicCmd = (bool, std_mpsc::SyncSender<Result<()>>);

/// The microphone, on its own thread so it can be opened and closed (closed = really off, so the
/// system's mic-in-use indicator goes out). Sends 20 ms PCM16 frames, DC-blocked and boosted by
/// `gain_db`, while open.
///
/// Captures float32 so a very quiet mic keeps its detail: the T2 internal mic speaks at about
/// -80..-65 dBFS, only a few steps of a 16-bit sample, so boosting after int16 would only
/// amplify rounding noise. The gain is applied before the VAD and before the model hears it.
pub struct Mic {
    ctl: std_mpsc::Sender<MicCmd>,
    pub clipped: Arc<AtomicU32>, // frames that hit full scale after gain, for --mic-check
}

impl Mic {
    /// Starts closed.
    pub fn new(device: Option<String>, gain_db: f32, tx: mpsc::Sender<Frame>, ui: Arc<UiState>) -> Self {
        let (ctl, rx) = std_mpsc::channel::<MicCmd>();
        let clipped = Arc::new(AtomicU32::new(0));
        let clipped_t = clipped.clone();
        std::thread::Builder::new()
            .name("mic".into())
            .spawn(move || {
                let mut stream: Option<cpal::Stream> = None;
                for (open, reply) in rx {
                    let r = if open && stream.is_none() {
                        open_mic(device.as_deref(), gain_db, tx.clone(), ui.clone(), clipped_t.clone()).map(|s| {
                            stream = Some(s);
                        })
                    } else {
                        if !open {
                            stream = None; // dropping the stream closes the device
                            ui.set_mic(0.0);
                        }
                        Ok(())
                    };
                    let _ = reply.send(r);
                }
            })
            .expect("spawning the mic thread");
        Self { ctl, clipped }
    }

    pub fn set_open(&self, open: bool) -> Result<()> {
        let (tx, rx) = std_mpsc::sync_channel(1);
        self.ctl.send((open, tx)).map_err(|_| anyhow!("the mic thread is gone"))?;
        rx.recv_timeout(Duration::from_secs(5)).map_err(|_| anyhow!("the mic didn't respond"))?
    }
}

fn open_mic(device: Option<&str>, gain_db: f32, tx: mpsc::Sender<Frame>, ui: Arc<UiState>,
            clipped: Arc<AtomicU32>) -> Result<cpal::Stream> {
    let dev = find_device(true, device)?;
    let config = cpal::StreamConfig {
        channels: 1,
        sample_rate: cpal::SampleRate(MIC_RATE),
        buffer_size: cpal::BufferSize::Default,
    };
    let gain = 10f64.powf(gain_db as f64 / 20.0);
    let mut dc = 0.0f64; // running DC estimate (one-pole high-pass, ~5 Hz corner)
    let mut frame: Frame = Vec::with_capacity(FRAME_SAMPLES);
    let mut frame_clipped = false;
    let stream = dev
        .build_input_stream(
            &config,
            move |data: &[f32], _: &cpal::InputCallbackInfo| {
                for &v in data {
                    let v = v as f64;
                    dc = 0.998 * dc + 0.002 * v;
                    let x = (v - dc) * gain;
                    frame_clipped |= x.abs() >= 1.0;
                    frame.push((x.clamp(-1.0, 1.0) * 32767.0) as i16);
                    if frame.len() == FRAME_SAMPLES {
                        ui.set_mic(level_from_db(frame_db(&frame), -55.0, 35.0));
                        if frame_clipped {
                            clipped.fetch_add(1, Relaxed);
                            frame_clipped = false;
                        }
                        // drop the frame rather than block the audio thread
                        let _ = tx.try_send(std::mem::replace(&mut frame, Vec::with_capacity(FRAME_SAMPLES)));
                    }
                }
            },
            |e| log::error!("mic: {e}"),
            None,
        )
        .context("opening the microphone (16 kHz mono)")?;
    stream.play()?;
    Ok(stream)
}

// ---------------------------------------------------------------- speaker

struct SpeakerState {
    buf: VecDeque<i16>,
    holding: bool,
    last_sound: Option<Instant>,
    // samples ever written and played: a position in the output, for the captions. A flush
    // takes `written` back to `played`.
    written: u64,
    played: u64,
}

/// Plays PCM16 mono pushed with `write`; `flush` drops whatever hasn't played yet, and the
/// captions waiting for it.
/// Cheap to clone. A real speaker's cpal stream is returned separately and must be kept alive.
#[derive(Clone)]
pub struct Speaker {
    st: Arc<Mutex<SpeakerState>>,
    pub rate: u32,
    prebuffer: f32, // seconds to queue before playing, hides a model slower than real time
    recording: Option<Arc<Mutex<Vec<i16>>>>,
    ui: Arc<UiState>,
}

fn new_state() -> Arc<Mutex<SpeakerState>> {
    Arc::new(Mutex::new(SpeakerState { buf: VecDeque::new(), holding: false, last_sound: None, written: 0, played: 0 }))
}

/// Fill `out` from the queue; returns how many samples were real audio (the rest is silence).
fn pull(st: &Mutex<SpeakerState>, out: &mut [i16], ui: &UiState) -> usize {
    let mut s = st.lock().unwrap();
    let mut played = 0;
    for o in out.iter_mut() {
        match if s.holding { None } else { s.buf.pop_front() } {
            Some(x) => {
                *o = x;
                played += 1;
            }
            None => *o = 0,
        }
    }
    if played > 0 {
        s.last_sound = Some(Instant::now());
        s.played += played as u64;
        ui.set_played(s.played);
    }
    played
}

fn report_level(ui: &UiState, played: &[i16]) {
    if played.is_empty() {
        ui.set_voice(0.0);
    } else {
        ui.mark_sound();
        ui.set_voice(level_from_db(frame_db(played), -45.0, 33.0));
    }
}

impl Speaker {
    pub fn open(device: Option<&str>, rate: u32, prebuffer: f32, ui: Arc<UiState>) -> Result<(cpal::Stream, Self)> {
        let dev = find_device(false, device)?;
        let config = cpal::StreamConfig {
            channels: 1,
            sample_rate: cpal::SampleRate(rate),
            buffer_size: cpal::BufferSize::Default,
        };
        let st = new_state();
        let st_cb = st.clone();
        let ui_speaker = ui.clone();
        let mut tmp: Vec<i16> = Vec::new();
        let stream = dev
            .build_output_stream(
                &config,
                move |out: &mut [f32], _: &cpal::OutputCallbackInfo| {
                    tmp.resize(out.len(), 0);
                    let played = pull(&st_cb, &mut tmp, &ui);
                    for (o, s) in out.iter_mut().zip(&tmp) {
                        *o = *s as f32 / 32768.0;
                    }
                    report_level(&ui, &tmp[..played]);
                },
                |e| log::error!("speaker: {e}"),
                None,
            )
            .with_context(|| format!("opening the speaker ({rate} Hz mono)"))?;
        stream.play()?;
        Ok((stream, Self { st, rate, prebuffer, recording: None, ui: ui_speaker }))
    }

    /// A speaker that plays into memory in real time (for the benchmark). `take_recording`
    /// returns what has played since the last call.
    pub fn virtual_(rate: u32, prebuffer: f32, ui: Arc<UiState>) -> Self {
        let st = new_state();
        let recording = Arc::new(Mutex::new(Vec::new()));
        let weak: Weak<Mutex<SpeakerState>> = Arc::downgrade(&st);
        let rec = recording.clone();
        let ui_speaker = ui.clone();
        std::thread::Builder::new()
            .name("virtual-speaker".into())
            .spawn(move || {
                let block = (rate / 50) as usize; // 20 ms
                let mut buf = vec![0i16; block];
                let start = Instant::now();
                let mut n = 0u32;
                while let Some(st) = weak.upgrade() {
                    let played = pull(&st, &mut buf, &ui);
                    drop(st);
                    report_level(&ui, &buf[..played]);
                    rec.lock().unwrap().extend_from_slice(&buf[..played]);
                    n += 1;
                    let next = start + Duration::from_millis(20 * n as u64);
                    std::thread::sleep(next.saturating_duration_since(Instant::now()));
                }
            })
            .expect("spawning the virtual speaker");
        Self { st, rate, prebuffer, recording: Some(recording), ui: ui_speaker }
    }

    pub fn take_recording(&self) -> Vec<i16> {
        self.recording.as_ref().map(|r| std::mem::take(&mut *r.lock().unwrap())).unwrap_or_default()
    }

    /// A new response starts: hold playback until `prebuffer` seconds are queued, unless the
    /// previous response is still playing (holding then would cut it off mid-sentence until the
    /// new one has produced enough audio, or forever if it's text-only).
    pub fn begin(&self) {
        let mut s = self.st.lock().unwrap();
        s.holding = self.prebuffer > 0.0 && s.buf.is_empty();
    }

    /// The response is complete: play whatever is queued.
    pub fn end(&self) {
        self.st.lock().unwrap().holding = false;
    }

    pub fn write(&self, pcm: &[i16]) {
        let mut s = self.st.lock().unwrap();
        s.buf.extend(pcm);
        s.written += pcm.len() as u64;
        if s.holding && s.buf.len() as f32 / self.rate as f32 >= self.prebuffer {
            s.holding = false;
        }
    }

    pub fn flush(&self) {
        let mut s = self.st.lock().unwrap();
        s.buf.clear();
        s.holding = false;
        s.written = s.played;
        drop(s);
        if let Some(mut c) = self.ui.captions() {
            c.flush();
        }
    }

    /// Where the next sample written will be in the output (see `UiState::played`).
    pub fn position(&self) -> u64 {
        self.st.lock().unwrap().written
    }

    /// A streamed reply, whose words show as it plays: its start, its text, its end.
    pub fn caption_begin(&self) {
        let at = self.position();
        if let Some(mut c) = self.ui.captions() {
            c.begin_stream(at);
        }
    }
    pub fn caption_stream(&self, delta: &str) {
        let at = self.position();
        if let Some(mut c) = self.ui.captions() {
            c.stream(at, delta);
        }
    }
    pub fn caption_end(&self) {
        let at = self.position();
        if let Some(mut c) = self.ui.captions() {
            c.end_stream(at);
        }
    }

    /// A sentence about to be written. Pass what this returns to `caption_ended` once it is.
    pub fn caption_sentence(&self, text: &str) -> Option<Passage> {
        let start = self.position();
        Some(self.ui.captions()?.sentence(start, text))
    }
    pub fn caption_ended(&self, p: Passage) {
        let end = self.position();
        if let Some(mut c) = self.ui.captions() {
            c.ended(p, end);
        }
    }

    /// True while audio is queued or played within the last `tail` (room echo).
    pub fn busy(&self, tail: Duration) -> bool {
        let s = self.st.lock().unwrap();
        !s.buf.is_empty() || s.last_sound.is_some_and(|t| t.elapsed() < tail)
    }
}

// ---------------------------------------------------------------- VAD

pub enum VadEvent {
    None,
    Start(Vec<Frame>), // turn opened, pre-roll included
    Speech(Frame),
    End,
}

/// Load the Silero model if the config uses it.
pub fn load_vad_model(cfg: &VadConfig) -> Result<Option<SileroModel>> {
    match cfg.engine {
        VadEngine::Energy => Ok(None),
        VadEngine::Silero => {
            let path = cfg.silero_model.as_deref().ok_or_else(|| {
                anyhow!("set vad.silero_model in the config (or vad.engine = \"energy\"); see README.md")
            })?;
            Ok(Some(SileroModel::load(&expand(path))?))
        }
    }
}

/// Turn detection: per 20 ms frame, is this speech? Silero decides when it's loaded, else loudness
/// above an adaptive noise floor. Either way a turn opens after `start_ms` of speech and closes
/// after `end_ms` of non-speech. The noise floor is tracked in both modes (for --mic-check).
pub struct Vad {
    pub cfg: VadConfig,
    silero: Option<Silero>,
    pub floor_db: f32,
    pub speaking: bool,
    pub level_db: f32,
    pub prob: f32, // Silero's speech probability for the latest chunk
    voiced: u32,
    silent: u32,
    pre: VecDeque<Frame>,
    n_pre: usize,
}

impl Vad {
    pub fn new(cfg: VadConfig, silero: Option<SileroModel>) -> Self {
        let n_pre = ((cfg.preroll_ms + cfg.start_ms) / FRAME_MS) as usize;
        Self {
            cfg,
            silero: silero.map(Silero::new),
            floor_db: -60.0,
            speaking: false,
            level_db: -100.0,
            prob: 0.0,
            voiced: 0,
            silent: 0,
            pre: VecDeque::new(),
            n_pre,
        }
    }

    pub fn reset(&mut self) {
        if let Some(s) = &mut self.silero {
            s.reset();
        }
        self.speaking = false;
        self.voiced = 0;
        self.silent = 0;
        self.pre.clear();
    }

    /// Threshold a frame must exceed to count as speech.
    pub fn trigger_db(&self) -> f32 {
        (self.floor_db + self.cfg.margin_db as f32).max(self.cfg.min_db as f32)
    }

    pub fn feed(&mut self, frame: Frame) -> VadEvent {
        let db = frame_db(&frame);
        self.level_db = db;
        let voiced = match &mut self.silero {
            Some(s) => {
                if let Err(e) = s.push(&frame) {
                    log::error!("silero: {e:#}");
                }
                self.prob = s.prob;
                // hysteresis: easier to stay in a turn than to open one
                let bar = if self.speaking { self.cfg.threshold - 0.15 } else { self.cfg.threshold };
                s.prob as f64 >= bar
            }
            None => db > self.trigger_db(),
        };

        if !self.speaking {
            // track the noise floor only while nobody talks: fast down, slow up
            let a = if db < self.floor_db { 0.2 } else { 0.01 };
            self.floor_db += a * (db - self.floor_db);
            self.pre.push_back(frame);
            while self.pre.len() > self.n_pre {
                self.pre.pop_front();
            }
            self.voiced = if voiced { self.voiced + 1 } else { self.voiced.saturating_sub(1) };
            if self.voiced * FRAME_MS >= self.cfg.start_ms {
                self.speaking = true;
                self.silent = 0;
                return VadEvent::Start(self.pre.drain(..).collect());
            }
            return VadEvent::None;
        }

        self.silent = if voiced { 0 } else { self.silent + 1 };
        if self.silent * FRAME_MS >= self.cfg.end_ms {
            self.reset();
            return VadEvent::End;
        }
        VadEvent::Speech(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Silero model from the repo's models/ folder; tests that need it skip without it.
    fn silero() -> Option<SileroModel> {
        let p = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../models/silero_vad.onnx"));
        p.exists().then(|| SileroModel::load(p).unwrap())
    }

    /// Does `audio` (16 kHz), after a second of near-silence, open a turn?
    fn opens_turn(vad: &mut Vad, audio: &[i16]) -> bool {
        let mut seed = 1u32;
        let mut quiet = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) % 7) as i16 - 3
        };
        let mut all: Vec<i16> = (0..MIC_RATE).map(|_| quiet()).collect();
        all.extend_from_slice(audio);
        all.chunks_exact(FRAME_SAMPLES).any(|f| matches!(vad.feed(f.to_vec()), VadEvent::Start(_)))
    }

    fn noise(secs: f32, amp: f32) -> Vec<i16> {
        let mut seed = 7u32;
        (0..(secs * MIC_RATE as f32) as usize)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0 * amp * 32767.0) as i16
            })
            .collect()
    }

    fn tone(secs: f32, hz: f32, amp: f32) -> Vec<i16> {
        (0..(secs * MIC_RATE as f32) as usize)
            .map(|i| ((i as f32 * hz * std::f32::consts::TAU / MIC_RATE as f32).sin() * amp * 32767.0) as i16)
            .collect()
    }

    /// Typing: a short loud click every 70 ms.
    fn clicks(secs: f32) -> Vec<i16> {
        let n = noise(secs, 0.6);
        n.iter().enumerate().map(|(i, &s)| if i % 1120 < 80 { s } else { s / 200 }).collect()
    }

    fn speech() -> Option<Vec<i16>> {
        let dir = crate::config::home().join(".cache/harold/phrases/male");
        let f = std::fs::read_dir(dir).ok()?.flatten().find(|e| e.path().extension().is_some_and(|x| x == "wav"))?;
        let (pcm, rate) = crate::wav::read(&f.path()).ok()?;
        Some(crate::wav::resample(&pcm, rate, MIC_RATE))
    }

    #[test]
    fn silero_ignores_noise_that_triggers_energy() {
        let Some(model) = silero() else { return eprintln!("skipped: no models/silero_vad.onnx") };
        let cfg = VadConfig::default();
        let cases: [(&str, Vec<i16>); 3] =
            [("white noise", noise(1.5, 0.05)), ("440 Hz tone", tone(1.5, 440.0, 0.1)), ("typing", clicks(2.0))];
        for (name, audio) in &cases {
            let energy = opens_turn(&mut Vad::new(cfg.clone(), None), audio);
            let silero = opens_turn(&mut Vad::new(cfg.clone(), Some(model.clone())), audio);
            eprintln!("{name:12} energy opens a turn: {energy:5}  silero: {silero}");
            assert!(!silero, "silero opened a turn on {name}");
        }
        if let Some(sp) = speech() {
            assert!(opens_turn(&mut Vad::new(cfg.clone(), Some(model.clone())), &sp), "silero missed speech");
            assert!(opens_turn(&mut Vad::new(cfg, None), &sp), "energy missed speech");
            eprintln!("speech       both open a turn");
        }
    }
}
