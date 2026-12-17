//! What the user said, in-process: Parakeet (any transcribe.cpp GGUF) on its own thread.
//!
//! The user's audio is streamed in while they talk, so when the VAD closes the turn only the last
//! piece is left to decode. Parakeet Unified streams natively ("buffered" chunked attention, with
//! the 560 ms chunk and lookahead T3 Code uses for low latency); models that can't stream
//! transcribe the whole turn at the end instead.

use std::path::Path;
use std::sync::mpsc as std_mpsc;
use std::time::Instant;

use anyhow::{Context, Result};
use tokio::sync::mpsc;
use transcribe_cpp::{
    Model, ParakeetBufferedStreamOptions, RunOptions, SessionOptions, StreamExtension, StreamOptions,
};

enum Job {
    Begin,
    Audio(Vec<i16>),
    /// The turn is over: finish and report.
    End(Instant),
    /// Drop the current turn (Harold was paused).
    Discard,
}

/// A turn's transcript: so far while the user talks (`partial`), then the final one.
#[derive(Debug, Clone)]
pub struct Heard {
    pub text: String,
    pub partial: bool,
    pub turn_end: Instant, // when the VAD closed the turn
    pub done: Instant,     // when the transcript was ready
}

pub struct Asr {
    tx: std_mpsc::Sender<Job>,
}

impl Asr {
    /// Load the model and start the thread. `threads` 0 lets the library choose.
    pub fn start(path: &Path, threads: i32) -> Result<(Self, mpsc::UnboundedReceiver<Heard>)> {
        let t = Instant::now();
        transcribe_cpp::disable_logging();
        let model = Model::load(path).with_context(|| format!("loading the ASR model {}", path.display()))?;
        let streaming = model.capabilities()?.supports_streaming;
        log::info!("ASR {} ({}) loaded in {:.1}s, streaming: {streaming}", model.arch(), model.variant(),
                   t.elapsed().as_secs_f32());
        let (tx, rx) = std_mpsc::channel();
        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        std::thread::Builder::new()
            .name("asr".into())
            .spawn(move || {
                if let Err(e) = worker(model, streaming, threads, rx, ev_tx) {
                    log::error!("ASR stopped: {e:#}");
                }
            })
            .context("spawning the ASR thread")?;
        Ok((Self { tx }, ev_rx))
    }

    pub fn begin(&self) {
        let _ = self.tx.send(Job::Begin);
    }
    pub fn feed(&self, pcm: &[i16]) {
        let _ = self.tx.send(Job::Audio(pcm.to_vec()));
    }
    pub fn end(&self, turn_end: Instant) {
        let _ = self.tx.send(Job::End(turn_end));
    }
    pub fn discard(&self) {
        let _ = self.tx.send(Job::Discard);
    }
}

fn to_f32(pcm: &[i16]) -> Vec<f32> {
    pcm.iter().map(|&s| s as f32 / 32768.0).collect()
}

fn worker(model: Model, streaming: bool, threads: i32, rx: std_mpsc::Receiver<Job>,
          events: mpsc::UnboundedSender<Heard>) -> Result<()> {
    let mut session = model.session_with(&SessionOptions { n_threads: threads, ..Default::default() })?;
    let run = RunOptions::default();
    let stream_opts = StreamOptions {
        family: Some(StreamExtension::ParakeetBuffered(ParakeetBufferedStreamOptions {
            left_ms: None,
            chunk_ms: Some(560),
            right_ms: Some(560),
        })),
        ..Default::default()
    };
    let mut pending: Option<Job> = None;
    loop {
        let job = match pending.take() {
            Some(j) => j,
            None => match rx.recv() {
                Ok(j) => j,
                Err(_) => return Ok(()),
            },
        };
        if !matches!(job, Job::Begin) {
            continue; // audio or an end without a turn: nothing to do
        }
        // one turn: returns the next job if it wasn't this turn's
        let mut buffered: Vec<f32> = Vec::new(); // non-streaming models
        let mut stream = if streaming { Some(session.stream(&run, &stream_opts)?) } else { None };
        let mut so_far = String::new();
        let end = loop {
            let Ok(job) = rx.recv() else { return Ok(()) };
            match job {
                Job::Audio(pcm) => {
                    let pcm = to_f32(&pcm);
                    match &mut stream {
                        Some(s) => {
                            if s.feed(&pcm)?.result_changed {
                                let text = s.text().display().trim().to_string();
                                if text != so_far {
                                    so_far = text.clone();
                                    let now = Instant::now();
                                    let _ = events.send(Heard { text, partial: true, turn_end: now, done: now });
                                }
                            }
                        }
                        None => buffered.extend(pcm),
                    }
                }
                Job::End(turn_end) => {
                    let text = match &mut stream {
                        Some(s) => {
                            s.finalize()?;
                            Some(s.text().full)
                        }
                        None => None,
                    };
                    break Some((turn_end, text));
                }
                Job::Discard => break None,
                Job::Begin => {
                    // a new turn without an end: start over
                    pending = Some(Job::Begin);
                    break None;
                }
            }
        };
        drop(stream);
        if let Some((turn_end, text)) = end {
            let text = match text {
                Some(t) => t,
                None => session.run(&buffered, &run)?.text,
            };
            let _ = events.send(Heard { text: text.trim().to_string(), partial: false, turn_end, done: Instant::now() });
        }
    }
}
