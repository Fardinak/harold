//! `harold bench`: talk to Harold with synthesized speech and measure him.
//!
//! Test phrases are synthesized once with `llama-tts` (cached in ~/.cache/harold/phrases), then
//! fed through the real conversation loop as if spoken into the mic, in real time: the same VAD,
//! rescue logic and transcription as when you talk. Harold "speaks" into a virtual speaker and
//! the agent is a stand-in with a fixed answer, so nothing real is run.
//!
//! Per turn it records the tools Harold called, the time from the end of your turn to his first
//! audio, his speech generation speed and what he said; results go to
//! `<log_dir>/bench/<time>[-label]/results.json` so runs with different models can be compared.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot};

use crate::agent::{Agent, TaskManager};
use crate::audio::{Speaker, FRAME_SAMPLES, MIC_RATE};
use crate::cascade::{self, Cascade};
use crate::config::{expand, Config, Device, Pipeline, TtsEngine, VadEngine};
use crate::silero::SileroModel;
use crate::realtime::Realtime;
use crate::session::{self, Control, Harold, Kind, Observed};
use crate::transcriber::Transcriber;
use crate::ui::UiState;
use crate::wav;

const DEFAULT_SCENARIOS: &str = include_str!("../bench/default.toml");

#[derive(clap::Args, Debug)]
pub struct BenchArgs {
    /// Scenario file (default: the built-in app/bench/default.toml)
    #[arg(long)]
    scenarios: Option<PathBuf>,
    /// Only run conversations whose name contains this
    #[arg(long)]
    only: Option<String>,
    /// Name for this run, added to the results folder and file
    #[arg(long)]
    label: Option<String>,
    /// Model GGUF to test (default: server.model from the config)
    #[arg(long)]
    model: Option<PathBuf>,
    /// Audio projector GGUF to test (default: server.mmproj from the config)
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// Extra llama-server argument (repeat for more)
    #[arg(long = "server-arg", allow_hyphen_values = true)]
    server_args: Vec<String>,
    /// Run the model on the iGPU
    #[arg(long)]
    gpu: bool,
    /// Port for the benchmark's own llama-server (kept apart from the service's)
    #[arg(long, default_value_t = 8090)]
    port: u16,
    /// Use this running server instead of starting one
    #[arg(long)]
    url: Option<String>,
    /// Voice for the test phrases (llama-tts --tts-voice)
    #[arg(long, default_value = "male")]
    voice: String,
    /// Save each turn's reply audio next to the results
    #[arg(long)]
    save_replies: bool,
    /// Don't run the transcription session
    #[arg(long)]
    no_transcript: bool,
    /// Turn detection: silero or energy (default: the config's)
    #[arg(long, value_parser = ["silero", "energy"])]
    vad: Option<String>,
    /// Silence that ends a turn, in ms (default: the config's)
    #[arg(long)]
    vad_end_ms: Option<u32>,
    /// Who speaks: lfm3 or silencio (default: the config's)
    #[arg(long, value_parser = ["lfm3", "silencio"])]
    tts: Option<String>,
    /// Silencio-2 voice: male, female or a voice id (default: the config's)
    #[arg(long)]
    tts_voice: Option<String>,
    /// lfm3 or cascade (Parakeet -> Claude -> Silencio-2) (default: the config's)
    #[arg(long, value_parser = ["lfm3", "cascade"])]
    pipeline: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Scenarios {
    #[serde(default)]
    defaults: Defaults,
    conversation: Vec<Conversation>,
}

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields, default)]
struct Defaults {
    agent_delay_s: f32,
    agent_answer: String,
    wait_for_answers: bool,
}

impl Default for Defaults {
    fn default() -> Self {
        Self { agent_delay_s: 3.0, agent_answer: "It's done.".into(), wait_for_answers: true }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Conversation {
    name: String,
    turns: Vec<Turn>,
    agent_delay_s: Option<f32>,
    agent_answer: Option<String>,
    wait_for_answers: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    say: String,
    expect: Expect,
}

#[derive(Deserialize, Serialize, Clone, Copy, PartialEq, Debug)]
#[serde(rename_all = "snake_case")]
enum Expect {
    None,
    LookInto,
    CheckProgress,
    Progress,
    NeverMind,
    Cancel,
}

#[derive(Serialize)]
struct TurnResult {
    conversation: String,
    say: String,
    expect: Expect,
    pass: bool,
    rescued: bool, // passed only thanks to the forced follow-up call
    tools: Vec<String>,   // `*` marks a call forced by the rescue follow-up
    calls: Vec<String>,   // the same with their arguments
    cancelled: Option<String>, // the request that got stopped
    heard: Option<String>, // the transcript
    /// From the end of the spoken phrase to Harold's first audio: what you wait for
    response_s: Option<f32>,
    /// From the VAD closing the turn to Harold's first audio (excludes the end-of-turn wait)
    first_audio_s: Option<f32>,
    speed: Option<f32>,
    reply: String,
    output_tokens: u64,
    error: Option<String>,
}

#[derive(Serialize)]
struct Summary {
    turns: usize,
    passed: usize,
    rescued: usize,
    response_median_s: Option<f32>,
    response_p90_s: Option<f32>,
    first_audio_median_s: Option<f32>,
    first_audio_p90_s: Option<f32>,
    speed_median: Option<f32>,
}

#[derive(Serialize)]
struct Results {
    label: Option<String>,
    started: String,
    model: String,
    server_args: Vec<String>,
    voice: String,
    vad: String,
    vad_end_ms: u32,
    /// "lfm3", or "silencio:<voice>"
    tts: String,
    summary: Summary,
    turns: Vec<TurnResult>,
}

fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.to_lowercase().chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    out.trim_matches('_').chars().take(60).collect()
}

/// The phrase as 16 kHz PCM, synthesized with llama-tts on first use.
async fn phrase(text: &str, voice: &str, model: &Path, mmproj: &Path) -> Result<Vec<i16>> {
    let dir = crate::config::home().join(".cache/harold/phrases").join(voice);
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{}.wav", slug(text)));
    if !path.exists() {
        println!("  synthesizing \"{text}\"");
        let tmp = path.with_extension("tmp.wav");
        let out = tokio::process::Command::new("llama-tts")
            .arg("-m").arg(model).arg("--mmproj").arg(mmproj)
            .args(["-ngl", "0", "--device", "none", "--tts-voice", voice, "-p", text, "-o"])
            .arg(&tmp)
            .output()
            .await
            .context("running llama-tts")?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            bail!("llama-tts failed for \"{text}\": {}", err.lines().last().unwrap_or(""));
        }
        std::fs::rename(&tmp, &path)?;
    }
    let (pcm, rate) = wav::read(&path)?;
    Ok(wav::resample(&pcm, rate, MIC_RATE))
}

/// Audio waiting to be "spoken", and when the last of it went out.
#[derive(Default)]
struct Feed {
    samples: VecDeque<i16>,
    drained_at: Option<Instant>,
}

/// Feeds the virtual mic in real time: queued speech, else near-silence (a real mic is never 0).
fn spawn_feeder(queue: Arc<Mutex<Feed>>, tx: mpsc::Sender<Vec<i16>>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(20));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Burst);
        let mut seed = 12345u32;
        loop {
            tick.tick().await;
            let frame: Vec<i16> = {
                let mut q = queue.lock().unwrap();
                let had_speech = !q.samples.is_empty();
                let frame = (0..FRAME_SAMPLES)
                    .map(|_| {
                        q.samples.pop_front().unwrap_or_else(|| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            ((seed >> 16) % 7) as i16 - 3
                        })
                    })
                    .collect();
                if had_speech && q.samples.is_empty() {
                    q.drained_at = Some(Instant::now());
                }
                frame
            };
            if tx.send(frame).await.is_err() {
                return;
            }
        }
    })
}

fn median(v: &mut [f32]) -> Option<f32> {
    percentile(v, 0.5)
}

fn percentile(v: &mut [f32], p: f32) -> Option<f32> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((v.len() - 1) as f32 * p).round() as usize;
    Some(v[i])
}

fn strip_tool_calls(s: &str) -> String {
    match s.find("<tool_call>") {
        Some(i) => s[..i].trim().to_string(),
        None => s.trim().to_string(),
    }
}

pub async fn run(mut cfg: Config, a: BenchArgs) -> Result<()> {
    if let Some(v) = &a.vad {
        cfg.vad.engine = if v == "energy" { VadEngine::Energy } else { VadEngine::Silero };
    }
    if let Some(ms) = a.vad_end_ms {
        cfg.vad.end_ms = ms;
    }
    if let Some(v) = &a.tts {
        cfg.tts.engine = if v == "silencio" { TtsEngine::Silencio } else { TtsEngine::Lfm3 };
    }
    if let Some(v) = &a.tts_voice {
        cfg.tts.voice = v.clone();
    }
    if let Some(v) = &a.pipeline {
        cfg.pipeline = if v == "cascade" { Pipeline::Cascade } else { Pipeline::Lfm3 };
    }
    if cfg.pipeline == Pipeline::Cascade {
        cfg.tts.engine = TtsEngine::Silencio;
    }
    let silero = crate::audio::load_vad_model(&cfg.vad)?;
    let tts = crate::config::load_tts(&cfg.tts)?.map(Arc::new);
    let scenarios: Scenarios = match &a.scenarios {
        Some(p) => toml::from_str(&std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?)
            .with_context(|| format!("parsing {}", p.display()))?,
        None => toml::from_str(DEFAULT_SCENARIOS).context("the built-in scenarios")?,
    };
    let conversations: Vec<&Conversation> = scenarios
        .conversation
        .iter()
        .filter(|c| a.only.as_ref().is_none_or(|o| c.name.contains(o.as_str())))
        .collect();
    if conversations.is_empty() {
        bail!("no conversation matches --only");
    }

    let started = chrono::Local::now();
    let mut out_name = started.format("%Y%m%d-%H%M%S").to_string();
    if let Some(l) = &a.label {
        out_name.push('-');
        out_name.push_str(&slug(l));
    }
    let out_dir = cfg.log_dir().join("bench").join(out_name);
    std::fs::create_dir_all(&out_dir)?;

    // the phrases are always spoken by the configured (LFM3) model, so runs stay comparable
    let tts_model = expand(cfg.server.model.as_deref().context("set server.model in the config (used for llama-tts)")?);
    let tts_mmproj = expand(cfg.server.mmproj.as_deref().context("set server.mmproj in the config")?);
    println!("Preparing phrases ({} voice)…", a.voice);
    let mut audio = Vec::new();
    for c in &conversations {
        let mut v = Vec::new();
        for t in &c.turns {
            v.push(phrase(&t.say, &a.voice, &tts_model, &tts_mmproj).await?);
        }
        audio.push(v);
    }

    let mut server_cfg = cfg.server.clone();
    if let Some(m) = &a.model {
        server_cfg.model = Some(m.display().to_string());
    }
    if let Some(m) = &a.mmproj {
        server_cfg.mmproj = Some(m.display().to_string());
    }
    if a.gpu {
        server_cfg.device = Device::Gpu;
    }
    server_cfg.extra_args.extend(a.server_args.iter().cloned());
    server_cfg.spawn = a.url.is_none();
    server_cfg.url = a.url.clone().unwrap_or_else(|| format!("ws://127.0.0.1:{}/v1/realtime", a.port));
    let server = if cfg.pipeline == Pipeline::Cascade {
        None // nothing to serve: Parakeet and Silencio-2 run in-process, Claude is a child process
    } else {
        Some(crate::server::ensure(&server_cfg, &out_dir.join("llama-server.log")).await?)
    };

    let mut results = Vec::new();
    let mut model_name = String::new();
    for (c, phrases) in conversations.iter().zip(audio) {
        println!("\n{}", c.name);
        match conversation(&cfg, silero.clone(), tts.clone(), &server_cfg.url, &scenarios.defaults, c, phrases, &a, &out_dir, &mut model_name).await {
            Ok(mut r) => results.append(&mut r),
            Err(e) => println!("  ✗ {e:#}"),
        }
        tokio::time::sleep(Duration::from_millis(500)).await; // let the server free the slots
    }
    if let Some(s) = server {
        s.stop().await;
    }

    let mut fa: Vec<f32> = results.iter().filter_map(|r| r.first_audio_s).collect();
    let mut rs: Vec<f32> = results.iter().filter_map(|r| r.response_s).collect();
    let mut sp: Vec<f32> = results.iter().filter_map(|r| r.speed).collect();
    let summary = Summary {
        turns: results.len(),
        passed: results.iter().filter(|r| r.pass).count(),
        rescued: results.iter().filter(|r| r.rescued).count(),
        response_median_s: median(&mut rs),
        response_p90_s: percentile(&mut rs, 0.9),
        first_audio_median_s: median(&mut fa),
        first_audio_p90_s: percentile(&mut fa, 0.9),
        speed_median: median(&mut sp),
    };
    let f = |v: Option<f32>, unit: &str| v.map(|x| format!("{x:.2}{unit}")).unwrap_or_else(|| "–".into());
    println!(
        "\n{}/{} turns as expected ({} only after a forced call) · response median {} p90 {} · first audio after the turn closed median {} p90 {} · speed median {}",
        summary.passed, summary.turns, summary.rescued,
        f(summary.response_median_s, "s"), f(summary.response_p90_s, "s"),
        f(summary.first_audio_median_s, "s"), f(summary.first_audio_p90_s, "s"), f(summary.speed_median, "x"),
    );
    let res = Results {
        label: a.label.clone(),
        started: started.to_rfc3339(),
        model: model_name,
        server_args: server_cfg.extra_args.clone(),
        voice: a.voice.clone(),
        vad: format!("{:?}", cfg.vad.engine).to_lowercase(),
        vad_end_ms: cfg.vad.end_ms,
        tts: match cfg.tts.engine {
            TtsEngine::Lfm3 => "lfm3".into(),
            TtsEngine::Silencio => format!("silencio:{}", crate::tts::voice_id(&cfg.tts.voice)),
        },
        summary,
        turns: results,
    };
    let path = out_dir.join("results.json");
    std::fs::write(&path, serde_json::to_string_pretty(&res)?)?;
    println!("Results: {}", path.display());
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn conversation(cfg: &Config, silero: Option<SileroModel>, tts: Option<Arc<crate::tts::Engine>>, url: &str, defaults: &Defaults, c: &Conversation, phrases: Vec<Vec<i16>>,
                      a: &BenchArgs, out_dir: &Path, model_name: &mut String) -> Result<Vec<TurnResult>> {
    let ui = Arc::new(UiState::default());
    let (mic_tx, mic_rx) = mpsc::channel(500);
    let (ctl_tx, ctl_rx) = mpsc::channel(16);
    let (obs_tx, mut obs_rx) = mpsc::unbounded_channel();
    let agent = Agent::Canned {
        delay: Duration::from_secs_f32(c.agent_delay_s.unwrap_or(defaults.agent_delay_s)),
        answer: c.agent_answer.clone().unwrap_or_else(|| defaults.agent_answer.clone()),
    };
    let wait_for_answers = c.wait_for_answers.unwrap_or(defaults.wait_for_answers);
    let (tasks, finished) = TaskManager::new(agent, Duration::from_secs(600));
    let (speaker, session, has_transcriber) = if cfg.pipeline == Pipeline::Cascade {
        *model_name = format!("cascade: {} + {} + silencio-2:{}",
            cfg.asr.model.as_deref().unwrap_or("?").rsplit('/').next().unwrap_or("?"),
            cfg.brain.command.as_ref().map(|c| c.join(" ")).unwrap_or_else(|| "claude haiku".into()),
            crate::tts::voice_id(&cfg.tts.voice));
        let speaker = Speaker::virtual_(crate::tts::SAMPLE_RATE, 0.0, ui.clone());
        let engine = tts.context("the cascade pipeline needs Silencio-2")?;
        let parts = crate::cascade_parts(cfg, engine, &speaker)?;
        let harold = Cascade::new(
            cascade::Config { voice: true, vad: cfg.vad.clone(), silero, start_paused: false, echo: false, log_dir: None },
            parts.asr, parts.brain, parts.speech, speaker.clone(), tasks, None, ui, Some(obs_tx),
        );
        let inputs = cascade::Inputs {
            mic: Some(mic_rx), text: None, heard: parts.heard, brain: parts.brain_events, spoken: parts.spoken,
            finished, control: ctl_rx,
        };
        (speaker, tokio::spawn(harold.run(inputs)), true)
    } else {
        let (speaker, session, has_transcriber) =
            realtime_harold(cfg, silero, tts, url, a, model_name, ui, mic_rx, ctl_rx, obs_tx, tasks, finished).await?;
        (speaker, session, has_transcriber)
    };
    let queue = Arc::new(Mutex::new(Feed::default()));
    let feeder = spawn_feeder(queue.clone(), mic_tx);
    conversation_turns(c, phrases, a, out_dir, wait_for_answers, has_transcriber, speaker, session, feeder, queue, ctl_tx, &mut obs_rx).await
}

/// Harold on the realtime pipeline (LFM3 on llama-server), for one bench conversation.
#[allow(clippy::too_many_arguments)]
async fn realtime_harold(cfg: &Config, silero: Option<SileroModel>, tts: Option<Arc<crate::tts::Engine>>, url: &str,
                         a: &BenchArgs, model_name: &mut String, ui: Arc<UiState>, mic_rx: mpsc::Receiver<Vec<i16>>,
                         ctl_rx: mpsc::Receiver<Control>, obs_tx: mpsc::UnboundedSender<Observed>, tasks: TaskManager,
                         finished: mpsc::UnboundedReceiver<crate::agent::Finished>)
                         -> Result<(Speaker, tokio::task::JoinHandle<Result<()>>, bool)> {
    let (rt, events) = Realtime::connect(url).await?;
    *model_name = rt.session["model"].as_str().unwrap_or("?").to_string();
    let rate = if tts.is_some() { crate::tts::SAMPLE_RATE } else { rt.output_rate() };
    let speaker = Speaker::virtual_(rate, cfg.audio.prebuffer_s as f32, ui.clone());
    let (speech, spoken) = match tts {
        Some(e) => {
            let (s, rx) = crate::tts::Speech::start(e, speaker.clone());
            (Some(s), Some(rx))
        }
        None => (None, None),
    };
    let (transcriber, transcripts) = if a.no_transcript {
        (None, None)
    } else {
        match Transcriber::try_start(url).await {
            Some((t, ev)) => (Some(t), Some(ev)),
            None => (None, None),
        }
    };
    let has_transcriber = transcriber.is_some();
    let harold = Harold::new(
        rt,
        session::Config { voice: true, speak: true, vad: cfg.vad.clone(), silero, start_paused: false, echo: false, log_dir: None, speech },
        tasks, Some(speaker.clone()), None, transcriber, ui, Some(obs_tx),
    );
    let inputs = session::Inputs { events, mic: Some(mic_rx), text: None, transcripts, finished, control: ctl_rx, spoken };
    Ok((speaker, tokio::spawn(harold.run(inputs)), has_transcriber))
}

/// Play the conversation's turns into a running Harold and score them.
#[allow(clippy::too_many_arguments)]
async fn conversation_turns(c: &Conversation, phrases: Vec<Vec<i16>>, a: &BenchArgs, out_dir: &Path, wait_for_answers: bool,
                            has_transcriber: bool, speaker: Speaker, session: tokio::task::JoinHandle<Result<()>>,
                            feeder: tokio::task::JoinHandle<()>, queue: Arc<Mutex<Feed>>, ctl_tx: mpsc::Sender<Control>,
                            obs_rx: &mut mpsc::UnboundedReceiver<Observed>) -> Result<Vec<TurnResult>> {
    let status = || async {
        let (tx, rx) = oneshot::channel();
        ctl_tx.send(Control::Status(tx)).await.ok()?;
        rx.await.ok()
    };

    tokio::time::sleep(Duration::from_secs(1)).await; // noise floor settles
    let mut out = Vec::new();
    for (i, (turn, pcm)) in c.turns.iter().zip(phrases).enumerate() {
        let spoken = Duration::from_secs_f32(pcm.len() as f32 / MIC_RATE as f32);
        speaker.take_recording();
        {
            let mut q = queue.lock().unwrap();
            q.samples.extend(pcm);
            q.drained_at = None;
        }
        let mut obs: Vec<Observed> = Vec::new();
        let mut error = None;

        // wait for the VAD to close the turn
        let deadline = Instant::now() + spoken + Duration::from_secs(10);
        let turn_end = loop {
            match tokio::time::timeout_at(deadline.into(), obs_rx.recv()).await {
                Ok(Some(Observed::TurnEnded { at })) => break Some(at),
                Ok(Some(ev)) => obs.push(ev),
                Ok(None) => bail!("the session ended"),
                Err(_) => break None,
            }
        };
        if turn_end.is_none() {
            error = Some("Harold didn't hear the turn (the VAD never closed it)".into());
        }

        // wait until Harold is done: replies spoken, answers announced (if asked), transcript in
        if turn_end.is_some() {
            let deadline = Instant::now() + Duration::from_secs(120);
            let mut quiet = 0;
            let mut transcript_wait = Instant::now() + Duration::from_secs(6);
            loop {
                tokio::time::sleep(Duration::from_millis(100)).await;
                while let Ok(ev) = obs_rx.try_recv() {
                    obs.push(ev);
                }
                if session.is_finished() {
                    bail!("the session ended");
                }
                let Some(st) = status().await else { bail!("the session ended") };
                let busy = st.responding || st.speaking || st.listening || st.pending_announcements > 0
                    || (wait_for_answers && !st.running_tasks.is_empty());
                let have_transcript = !has_transcriber || obs.iter().any(|e| matches!(e, Observed::Transcript(_)));
                if busy {
                    transcript_wait = Instant::now() + Duration::from_secs(6);
                }
                quiet = if busy { 0 } else { quiet + 1 };
                if quiet >= 5 && (have_transcript || Instant::now() > transcript_wait) {
                    break;
                }
                if Instant::now() > deadline {
                    error = Some("timed out waiting for Harold to finish".into());
                    break;
                }
            }
        }

        let speech_end = queue.lock().unwrap().drained_at;
        let r = score(c, turn, speech_end, turn_end, &obs, error);
        let mark = if r.pass { if r.rescued { "✓*" } else { "✓ " } } else { "✗ " };
        let tools = if r.tools.is_empty() { "–".into() } else { r.tools.join(", ") };
        let fa = r.response_s.map(|x| format!("{x:.2}s")).unwrap_or_else(|| "–".into());
        let sp = r.speed.map(|x| format!("{x:.2}x")).unwrap_or_else(|| "–".into());
        println!("  {mark} \"{}\"  expect {:?}, got {tools}{}  · response {fa} · speed {sp}",
                 turn.say, turn.expect, if r.cancelled.is_some() { " (cancelled)" } else { "" });
        if let Some(h) = &r.heard {
            println!("       heard: \"{h}\"");
        }
        if !r.reply.is_empty() {
            println!("       said:  \"{}\"", r.reply);
        }
        if let Some(e) = &r.error {
            println!("       {e}");
        }
        if a.save_replies {
            let rec = speaker.take_recording();
            if !rec.is_empty() {
                let name = format!("{}-{}-{}.wav", slug(&c.name), i, slug(&turn.say));
                wav::write(&out_dir.join(name), &rec, speaker.rate)?;
            }
        }
        out.push(r);
    }
    feeder.abort();
    session.abort();
    Ok(out)
}

fn score(c: &Conversation, turn: &Turn, speech_end: Option<Instant>, turn_end: Option<Instant>, obs: &[Observed],
         error: Option<String>) -> TurnResult {
    let mut tools = Vec::new();
    let mut calls = Vec::new();
    let mut forced_tools = Vec::new();
    let mut cancelled = None;
    let mut started = 0;
    let mut output_tokens = 0;
    let mut heard = None;
    let mut first_audio: Option<Instant> = None;
    let mut speed = None;
    let mut best_audio = 0.0;
    let mut reply = Vec::new();
    for ev in obs {
        match ev {
            Observed::ToolCall { name, args, forced } => {
                let star = if *forced { "*" } else { "" };
                tools.push(format!("{name}{star}"));
                calls.push(format!("{name}{star}({args})"));
                if *forced {
                    forced_tools.push(name.clone());
                }
            }
            Observed::Cancelled { request } => cancelled = Some(request.clone()),
            Observed::TaskStarted => started += 1,
            Observed::Transcript(t) => heard = Some(t.clone()),
            Observed::Response(r) if matches!(r.kind, Kind::Reply | Kind::AfterTool | Kind::Forced | Kind::Close) => {
                output_tokens += r.tokens.unwrap_or(0);
                if matches!(r.kind, Kind::Forced | Kind::Close) {
                    continue; // text-only bookkeeping turns: tokens count, nothing is said
                }
                if let (Some(t), Some(end)) = (r.t_first_audio, turn_end) {
                    if t > end && first_audio.is_none_or(|f| t < f) {
                        first_audio = Some(t);
                    }
                }
                if let Some(t) = r.t_first_audio {
                    let gen = (r.t_done - t).as_secs_f32();
                    if r.audio_s > best_audio && gen > 0.0 {
                        best_audio = r.audio_s;
                        speed = Some(r.audio_s / gen);
                    }
                }
                let s = strip_tool_calls(&r.said);
                if !s.is_empty() {
                    reply.push(s);
                }
            }
            // Silencio-2: the audio of a Reply or AfterTool response, reported once it's all generated
            Observed::Spoken(s) if matches!(s.kind, "reply" | "after_tool") => {
                if let (Some(t), Some(end)) = (s.first_audio, turn_end) {
                    if t > end && first_audio.is_none_or(|f| t < f) {
                        first_audio = Some(t);
                    }
                }
                if let Some(t) = s.first_audio {
                    let gen = (s.done - t).as_secs_f32();
                    if s.audio_s > best_audio && gen > 0.0 {
                        best_audio = s.audio_s;
                        speed = Some(s.audio_s / gen);
                    }
                }
            }
            _ => {}
        }
    }
    let called = |n: &str| tools.iter().any(|t| t.trim_end_matches('*') == n);
    let pass = error.is_none()
        && match turn.expect {
            Expect::None => tools.is_empty() && cancelled.is_none(),
            Expect::LookInto => started > 0,
            Expect::CheckProgress => called("check_progress"),
            Expect::Progress => called("check_progress") || (started == 0 && cancelled.is_none()),
            Expect::NeverMind => called("never_mind"),
            Expect::Cancel => cancelled.is_some() || called("never_mind"),
        };
    let wanted = match turn.expect {
        Expect::LookInto => Some("look_into"),
        Expect::CheckProgress | Expect::Progress => Some("check_progress"),
        Expect::NeverMind => Some("never_mind"),
        _ => None,
    };
    let rescued = pass && wanted.is_some_and(|w| forced_tools.iter().any(|f| f == w) && !tools.iter().any(|t| t == w));
    TurnResult {
        conversation: c.name.clone(),
        say: turn.say.clone(),
        expect: turn.expect,
        pass,
        rescued,
        tools,
        calls,
        cancelled,
        heard,
        response_s: first_audio.zip(speech_end).map(|(f, e)| (f - e).as_secs_f32()),
        first_audio_s: first_audio.zip(turn_end).map(|(f, e)| (f - e).as_secs_f32()),
        speed,
        reply: reply.join(" "),
        output_tokens,
        error,
    }
}
