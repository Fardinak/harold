//! Wake word: say "Hey Harold" to wake a paused Harold.
//!
//! [Rustpotter](https://github.com/GiviMAD/rustpotter) compares the live mic's MFCCs with a few
//! recordings of you saying the wake word (a "wakeword reference", `.rpw`), using dynamic time
//! warping. No training, no network; it is tuned to your voice and your mic.
//!
//! The reference is built from 5-10 clips with `harold wake record` and `harold wake build`;
//! `harold wake test` shows live scores for tuning `wake.threshold`. While Harold is paused and the
//! wake word is on, the mic stays open (the system's mic indicator stays on) and only this
//! detector hears it.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use rustpotter::{
    Rustpotter, RustpotterConfig, RustpotterDetection, ScoreMode, WakewordLoad, WakewordRef,
    WakewordRefBuildFromFiles, WakewordSave,
};

use crate::audio::{Frame, MIC_RATE};
use crate::config::{expand, WakeConfig};

/// MFCC coefficients per 10 ms; rustpotter-cli's default.
const MFCC_SIZE: u16 = 16;
/// Ignore the detector for this long after it fires, so one "Hey Harold" wakes him once.
const COOLDOWN: Duration = Duration::from_secs(2);

pub struct WakeWord {
    det: Rustpotter,
    frame: usize,     // samples per rustpotter frame (30 ms)
    buf: Vec<f32>,    // mic samples waiting for a full rustpotter frame
    last: Option<Instant>,
    pub name: String,
    pub on: bool, // `harold wake on|off|toggle` flips it while Harold runs
}

impl WakeWord {
    /// Load the reference the config names.
    pub fn load(cfg: &WakeConfig) -> Result<Self> {
        let path = expand(&cfg.reference);
        if !path.exists() {
            bail!(
                "no wake word reference at {}: record clips with `harold wake record`, then `harold wake build`",
                path.display()
            );
        }
        let r = WakewordRef::load_from_file(path_str(&path)?).map_err(|e| anyhow!("loading {}: {e}", path.display()))?;
        Self::new(cfg, r)
    }

    fn new(cfg: &WakeConfig, r: WakewordRef) -> Result<Self> {
        let mut c = RustpotterConfig::default(); // 16 kHz mono f32: what we feed it
        c.detector.threshold = cfg.threshold as f32;
        c.detector.avg_threshold = cfg.avg_threshold as f32;
        c.detector.min_scores = cfg.min_scores;
        c.detector.score_mode = ScoreMode::Max;
        let mut det = Rustpotter::new(&c).map_err(|e| anyhow!("rustpotter: {e}"))?;
        let name = r.name.clone();
        det.add_wakeword_ref("wake", r).map_err(|e| anyhow!("rustpotter: {e}"))?;
        let frame = det.get_samples_per_frame();
        Ok(Self { det, frame, buf: Vec::with_capacity(frame * 2), last: None, name, on: true })
    }

    /// Feed one mic frame (any length, 16 kHz). Returns a detection once per wake word.
    pub fn feed(&mut self, frame: &[i16]) -> Option<RustpotterDetection> {
        self.buf.extend(frame.iter().map(|&s| s as f32 / 32768.0));
        let mut hit = None;
        while self.buf.len() >= self.frame {
            let chunk: Vec<f32> = self.buf.drain(..self.frame).collect();
            if let Some(d) = self.det.process_samples(chunk) {
                if self.last.map_or(true, |t| t.elapsed() > COOLDOWN) {
                    self.last = Some(Instant::now());
                    hit = Some(d);
                }
            }
        }
        hit
    }

    /// The best score of a detection still being confirmed (for `harold wake test`).
    pub fn partial(&self) -> Option<f32> {
        self.det.get_partial_detection().map(|d| d.score)
    }

    /// Forget what was heard, e.g. after Harold spoke (his voice must not count toward a detection).
    pub fn reset(&mut self) {
        self.det.reset();
        self.buf.clear();
    }
}

fn path_str(p: &Path) -> Result<&str> {
    p.to_str().ok_or_else(|| anyhow!("{} is not valid UTF-8", p.display()))
}

/// The recorded clips in `dir`, sorted.
pub fn clips(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "wav"))
        .collect();
    v.sort();
    Ok(v)
}

/// Build the reference from WAV clips (16-bit PCM, ideally just the wake word with little silence).
pub fn build(name: &str, clips: &[PathBuf], out: &Path) -> Result<WakewordRef> {
    if clips.len() < 3 {
        bail!("need at least 3 clips (5-10 is better), found {}", clips.len());
    }
    let files = clips.iter().map(|p| path_str(p).map(str::to_string)).collect::<Result<Vec<_>>>()?;
    let r = WakewordRef::new_from_sample_files(name.to_string(), None, None, files, MFCC_SIZE)
        .map_err(|e| anyhow!("building the wake word: {e}"))?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    r.save_to_file(path_str(out)?).map_err(|e| anyhow!("saving {}: {e}", out.display()))?;
    Ok(r)
}

/// Cut a recorded turn down to the speech: drop leading and trailing frames quieter than
/// `margin_db` below the loudest 20 ms, keeping `pad_ms` on each side.
pub fn trim(pcm: &[i16], margin_db: f32, pad_ms: u32) -> Vec<i16> {
    let n = (MIC_RATE / 50) as usize; // 20 ms
    let db: Vec<f32> = pcm
        .chunks(n)
        .map(|c| crate::audio::rms_db(&c.iter().map(|&s| s as f32 / 32768.0).collect::<Vec<_>>()))
        .collect();
    let Some(peak) = db.iter().cloned().reduce(f32::max) else { return pcm.to_vec() };
    let loud = |d: &f32| *d > peak - margin_db;
    let (Some(first), Some(last)) = (db.iter().position(loud), db.iter().rposition(loud)) else { return pcm.to_vec() };
    let pad = (pad_ms / 20) as usize;
    let a = first.saturating_sub(pad) * n;
    let b = ((last + 1 + pad) * n).min(pcm.len());
    pcm[a..b].to_vec()
}

// ---------------------------------------------------------------- `harold wake …`

#[derive(clap::Subcommand, Debug)]
pub enum WakeCmd {
    /// Record clips of you saying the wake word (one per turn), into wake.clips_dir
    Record {
        /// How many clips to record
        #[arg(long, default_value_t = 8)]
        count: usize,
    },
    /// Build the wake word reference (wake.reference) from the clips in wake.clips_dir
    Build,
    /// Live: show the detector's score, and when it would wake Harold. With WAV files, run on them instead.
    Test {
        /// WAV files (16-bit PCM) to run the detector on instead of the mic
        wav: Vec<PathBuf>,
    },
    /// Turn the running Harold's wake word on, until he restarts
    On,
    /// Turn the running Harold's wake word off, until he restarts
    Off,
    /// Turn the running Harold's wake word on or off, until he restarts
    Toggle,
}

pub async fn run(cfg: &crate::config::Config, cmd: WakeCmd) -> Result<()> {
    let w = &cfg.wake;
    match cmd {
        WakeCmd::Record { count } => record(cfg, count).await,
        WakeCmd::Build => {
            let dir = expand(&w.clips_dir);
            let clips = clips(&dir)?;
            let out = expand(&w.reference);
            build(&w.phrase, &clips, &out)?;
            println!("Built \"{}\" from {} clips: {}", w.phrase, clips.len(), out.display());
            println!("Try it with `harold wake test`, then run Harold with --wake-word (or wake.enabled = true).");
            Ok(())
        }
        WakeCmd::Test { wav } if !wav.is_empty() => {
            WakeWord::load(w)?; // the missing-reference hint before any file error
            for p in wav {
                let (pcm, rate) = crate::wav::read(&p)?;
                // quiet room around it: a detection is confirmed half a reference length after its
                // best score, so the file's own end would cut it off
                let mut all = room_noise(MIC_RATE as usize, 5);
                all.extend(crate::wav::resample(&pcm, rate, MIC_RATE));
                all.extend(room_noise(3 * MIC_RATE as usize, 6));
                let mut ww = WakeWord::load(w)?;
                let mut hits = vec![];
                for (i, f) in all.chunks(320).enumerate() {
                    if let Some(d) = ww.feed(f) {
                        let t = i as f32 * 0.02 - 1.0;
                        hits.push(format!("{t:.2}s score {:.3} avg {:.3}", d.score, d.avg_score));
                    }
                }
                println!("{}: {}", p.display(), if hits.is_empty() { "no detection".into() } else { hits.join(", ") });
            }
            Ok(())
        }
        WakeCmd::Test { .. } => live_test(cfg).await,
        WakeCmd::On | WakeCmd::Off | WakeCmd::Toggle => unreachable!("main sends these to the running Harold"),
    }
}

/// Very quiet noise (about -60 dBFS), standing in for a silent room.
fn room_noise(n: usize, mut seed: u32) -> Vec<i16> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) % 61) as i16 - 30
        })
        .collect()
}

fn open_mic(cfg: &crate::config::Config) -> Result<(crate::audio::Mic, tokio::sync::mpsc::Receiver<Frame>)> {
    let (tx, rx) = tokio::sync::mpsc::channel(500);
    let ui = std::sync::Arc::new(crate::ui::UiState::default());
    let mic = crate::audio::Mic::new(cfg.audio.input_device.clone(), cfg.audio.mic_gain_db as f32, tx, ui);
    mic.set_open(true)?;
    Ok((mic, rx))
}

/// Record `count` clips with the same mic chain Harold uses (DC removal, gain), so the reference
/// matches what the detector hears. Each clip is one voice-detector turn, trimmed to the speech.
async fn record(cfg: &crate::config::Config, count: usize) -> Result<()> {
    use crate::audio::{Vad, VadEvent};
    let dir = expand(&cfg.wake.clips_dir);
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let start = clips(&dir)?.len();
    let mut vad_cfg = cfg.vad.clone();
    vad_cfg.end_ms = 400; // a short phrase: end the clip soon after it
    let mut vad = Vad::new(vad_cfg, crate::audio::load_vad_model(&cfg.vad)?);
    let (_mic, mut rx) = open_mic(cfg)?;
    println!("Say \"{}\" once each time you're asked, as you would to wake Harold.", cfg.wake.phrase);
    println!("Vary it a little (louder, softer, faster) and stay where you usually sit. Ctrl+C stops.\n");
    let mut n = 0;
    while n < count {
        print!("[{}/{count}] Say \"{}\" … ", n + 1, cfg.wake.phrase);
        std::io::stdout().flush()?;
        vad.reset();
        let mut turn: Vec<i16> = vec![];
        let t0 = Instant::now();
        loop {
            let f = tokio::select! {
                f = rx.recv() => f.ok_or_else(|| anyhow!("the mic stopped"))?,
                _ = tokio::signal::ctrl_c() => { println!(); return Ok(()); }
            };
            if t0.elapsed() < Duration::from_millis(300) {
                continue; // skip the tail of the last clip and the prompt's keyboard noise
            }
            match vad.feed(f) {
                VadEvent::Start(pre) => pre.iter().for_each(|p| turn.extend_from_slice(p)),
                VadEvent::Speech(f) => turn.extend_from_slice(&f),
                VadEvent::End => break,
                VadEvent::None => {}
            }
        }
        let clip = trim(&turn, 25.0, 60);
        let secs = clip.len() as f32 / MIC_RATE as f32;
        if !(0.25..=2.5).contains(&secs) {
            println!("{secs:.2} s: that doesn't sound like the wake word, again please.");
            continue;
        }
        let path = dir.join(format!("wake_{:02}.wav", start + n + 1));
        crate::wav::write(&path, &clip, MIC_RATE)?;
        println!("{secs:.2} s, saved {}", path.display());
        n += 1;
    }
    println!("\nDone. Listen to them if you like (e.g. `pw-play {}`), delete bad ones, then `harold wake build`.",
             dir.join("wake_01.wav").display());
    Ok(())
}

async fn live_test(cfg: &crate::config::Config) -> Result<()> {
    let mut ww = WakeWord::load(&cfg.wake)?;
    let (_mic, mut rx) = open_mic(cfg)?;
    println!(
        "Listening for \"{}\" (threshold {:.2}). Say it, and other things; Ctrl+C to stop.",
        ww.name, cfg.wake.threshold
    );
    let mut n = 0u32;
    let mut out = std::io::stdout();
    loop {
        let f = tokio::select! {
            f = rx.recv() => f.ok_or_else(|| anyhow!("the mic stopped"))?,
            _ = tokio::signal::ctrl_c() => { println!(); return Ok(()); }
        };
        if let Some(d) = ww.feed(&f) {
            print!("\r\x1b[2K");
            println!("★ wake: score {:.3}  avg {:.3}  partial detections {}", d.score, d.avg_score, d.counter);
        }
        n += 1;
        if n % 5 == 0 {
            let p = ww.partial().unwrap_or(0.0);
            print!("\r\x1b[2K  partial score {p:.3} {}", "█".repeat((p * 40.0) as usize));
            out.flush()?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_silence() {
        let quiet = vec![3i16; 16000];
        let mut pcm = quiet.clone();
        pcm.extend((0..8000).map(|i| ((i as f32 * 0.2).sin() * 8000.0) as i16));
        pcm.extend(&quiet);
        let t = trim(&pcm, 25.0, 60);
        // 0.5 s of tone plus up to 60 ms each side
        assert!((8000..=8000 + 2 * 960 + 640).contains(&t.len()), "{}", t.len());
    }

    /// Needs Silencio-2: SILENCIO_DIR=/path/to/silencio2 cargo test --release wake -- --ignored --nocapture
    /// Builds a reference from synthesized "Hey Harold" clips (two voices, three takes each), then
    /// checks that held-out takes wake it and other phrases don't. Prints each peak score, so the
    /// margin around `wake.threshold` is visible.
    #[test]
    #[ignore]
    fn detects_synthesized_wake_word() {
        let dir = std::env::var("SILENCIO_DIR").expect("SILENCIO_DIR");
        let tmp = std::env::temp_dir().join(format!("harold-wake-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let others = [
            "What time is it right now?", "Thanks, that's all for now.", "How are you?",
            "Hello there.", "Hey, how are you doing?", "Harry, look at that.", "Can you find out the weather?",
        ];
        let (mut clip_paths, mut held_out, mut negatives) = (vec![], vec![], vec![]);
        for voice in ["male", "female"] {
            let engine = crate::tts::Engine::load(Path::new(&dir), voice).unwrap();
            let mic = |pcm: Vec<i16>| crate::wav::resample(&pcm, crate::tts::SAMPLE_RATE, MIC_RATE);
            for seed in 0..5u64 {
                let clip = trim(&mic(engine.synthesize("Hey Harold.", seed + 1).unwrap()), 25.0, 60);
                if seed >= 3 {
                    held_out.push((format!("{voice} take {seed}"), clip));
                } else {
                    let p = tmp.join(format!("{voice}_{seed}.wav"));
                    crate::wav::write(&p, &clip, MIC_RATE).unwrap();
                    clip_paths.push(p);
                }
            }
            for (i, o) in others.iter().enumerate() {
                negatives.push((format!("{voice} {o:?}"), mic(engine.synthesize(o, 100 + i as u64).unwrap())));
            }
        }
        let threshold = WakeConfig::default().threshold as f32;
        let mut failed = vec![];
        for (name, clip) in &held_out {
            let (peak, woke) = run_on(&mut detector(&clip_paths, &tmp), clip);
            eprintln!("wake word  {name:42} peak {peak:.3} {}", if woke { "WAKES" } else { "missed" });
            if !woke { failed.push(name.clone()) }
        }
        for (name, pcm) in &negatives {
            let (peak, woke) = run_on(&mut detector(&clip_paths, &tmp), pcm);
            eprintln!("other      {name:42} peak {peak:.3} {}", if woke { "WAKES" } else { "-" });
            if woke { failed.push(name.clone()) }
        }
        eprintln!("threshold {threshold}");
        let _ = std::fs::remove_dir_all(&tmp);
        assert!(failed.is_empty(), "wrong: {failed:?}");
    }

    fn detector(clips: &[PathBuf], tmp: &Path) -> WakeWord {
        let r = build("hey harold", clips, &tmp.join("ref.rpw")).unwrap();
        WakeWord::new(&WakeConfig::default(), r).unwrap()
    }

    /// Room-ish noise, then the audio, then silence: (peak score seen, whether it woke).
    fn run_on(ww: &mut WakeWord, pcm: &[i16]) -> (f32, bool) {
        let mut all = room_noise(16000, 5);
        all.extend_from_slice(pcm);
        all.extend(room_noise(24000, 6));
        let (mut peak, mut woke) = (0f32, false);
        for f in all.chunks(320) {
            if let Some(d) = ww.feed(f) {
                woke = true;
                peak = peak.max(d.score);
            }
            peak = peak.max(ww.partial().unwrap_or(0.0));
        }
        (peak, woke)
    }
}

