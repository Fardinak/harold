//! harold — a local live-voice assistant. `harold` (or `harold run`) starts him: the model server
//! if needed, the mic and speaker, the floating overlay and the control socket. The other
//! subcommands talk to a running Harold through that socket, benchmark him, or show the config.

mod agent;
mod asr;
mod brain;
mod captions;
mod cascade;
mod audio;
mod bench;
mod config;
mod ipc;
mod menu;
mod overlay;
mod paint;
mod realtime;
mod server;
mod session;
mod silero;
mod transcriber;
mod tts;
mod ui;
mod wake;
mod wav;

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand};
use tokio::io::AsyncBufReadExt;
use tokio::sync::mpsc;

use crate::audio::{Mic, Speaker, Vad, VadEvent};
use crate::config::{Config, Device, OverlayStyle, Pipeline, TtsEngine};
use crate::ui::UiState;

#[derive(Parser, Debug)]
#[command(name = "harold", about = "A local live-voice assistant for your agent.", args_conflicts_with_subcommands = true)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
    #[command(flatten)]
    run: RunArgs,
    /// Config file (default: ~/.config/harold/config.toml)
    #[arg(long, global = true)]
    config: Option<PathBuf>,
    /// Log protocol events
    #[arg(short, long, global = true)]
    verbose: bool,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Start Harold (the default)
    Run(RunArgs),
    /// Pause Harold if he's active, wake him if he's paused
    Toggle,
    /// Stop listening and talking (the mic is closed); answers wait until resumed
    Pause,
    /// Start listening again
    Resume,
    /// Cut off what Harold is saying; he keeps listening
    Interrupt,
    /// Show what a running Harold is doing
    Status,
    /// Have Harold tell you something
    Notify {
        /// What to tell you
        text: String,
        /// Who it's from, e.g. "calendar"
        #[arg(long)]
        source: Option<String>,
        /// Speak it even while Harold is paused
        #[arg(long)]
        urgent: bool,
    },
    /// Benchmark Harold with synthesized speech
    Bench(bench::BenchArgs),
    /// Set up and test the wake word ("Hey Harold"): record clips, build, test
    Wake {
        #[command(subcommand)]
        what: wake::WakeCmd,
    },
    /// Show the config's location, the effective config, or its JSON Schema
    Config {
        #[command(subcommand)]
        what: ConfigCmd,
    },
}

#[derive(Subcommand, Debug)]
enum ConfigCmd {
    /// Where the config file is read from
    Path,
    /// The effective config (file plus defaults), as TOML
    Show,
    /// The JSON Schema for the config file
    Schema,
}

/// Flags for running Harold; each overrides the config file.
#[derive(clap::Args, Debug, Default)]
struct RunArgs {
    /// Type instead of talking (good for testing tools)
    #[arg(long)]
    text: bool,
    /// Text replies only, no audio output
    #[arg(long)]
    no_speak: bool,
    /// Don't transcribe what you say
    #[arg(long)]
    no_transcript: bool,
    /// Start paused
    #[arg(long, conflicts_with = "active")]
    paused: bool,
    /// Start active (overrides start_paused in the config)
    #[arg(long)]
    active: bool,
    /// Floating animation: waves, orb or none
    #[arg(long, value_parser = ["waves", "orb", "none"])]
    overlay: Option<String>,
    /// Realtime endpoint
    #[arg(long)]
    url: Option<String>,
    /// Only use a running server, don't start one
    #[arg(long)]
    no_server: bool,
    /// Start the server on the iGPU
    #[arg(long)]
    gpu: bool,
    /// Agent command: gets the request on stdin, prints the answer
    #[arg(long)]
    agent_cmd: Option<String>,
    /// Seconds of reply audio to queue before playing
    #[arg(long)]
    prebuffer: Option<f64>,
    /// Turn detection: silero or energy
    #[arg(long, value_parser = ["silero", "energy"])]
    vad: Option<String>,
    /// dB above the noise floor that counts as speech (energy VAD)
    #[arg(long)]
    vad_margin: Option<f64>,
    /// Silence that ends your turn, in ms
    #[arg(long)]
    vad_end_ms: Option<u32>,
    /// dB of boost on the mic
    #[arg(long, allow_negative_numbers = true)]
    mic_gain: Option<f64>,
    /// Input device (part of its name)
    #[arg(long)]
    input_device: Option<String>,
    /// Who speaks: lfm3 (the model's own audio) or silencio (Silencio-2 reads the model's text)
    #[arg(long, value_parser = ["lfm3", "silencio"])]
    tts: Option<String>,
    /// Silencio-2 voice: male, female or a voice id
    #[arg(long)]
    tts_voice: Option<String>,
    /// lfm3 (LFM3-Audio on llama-server) or cascade (Parakeet -> Claude -> Silencio-2)
    #[arg(long, value_parser = ["lfm3", "cascade"])]
    pipeline: Option<String>,
    /// Output device (part of its name)
    #[arg(long)]
    output_device: Option<String>,
    /// List audio devices
    #[arg(long)]
    list_devices: bool,
    /// Live mic level and what the voice detector does; no server needed
    #[arg(long)]
    mic_check: bool,
    /// Wake a paused Harold with the wake word (keeps the mic open while paused)
    #[arg(long, conflicts_with = "no_wake_word")]
    wake_word: bool,
    /// Start with the wake word off (overrides wake.enabled; `harold wake on` turns it on)
    #[arg(long)]
    no_wake_word: bool,
}

impl RunArgs {
    fn apply(&self, c: &mut Config) -> Result<()> {
        if self.no_speak {
            c.audio.speak = false;
        }
        if self.no_transcript || self.text {
            c.audio.transcribe = false;
        }
        if self.paused {
            c.start_paused = true;
        }
        if self.active {
            c.start_paused = false;
        }
        if let Some(o) = &self.overlay {
            c.overlay.style = match o.as_str() {
                "orb" => OverlayStyle::Orb,
                "none" => OverlayStyle::None,
                _ => OverlayStyle::Waves,
            };
        }
        if let Some(u) = &self.url {
            c.server.url = u.clone();
        }
        if self.no_server {
            c.server.spawn = false;
        }
        if self.gpu {
            c.server.device = Device::Gpu;
        }
        if let Some(a) = &self.agent_cmd {
            c.agent.command = Some(agent::parse_cmd(a)?);
        }
        if let Some(v) = self.prebuffer {
            c.audio.prebuffer_s = v;
        }
        if let Some(v) = &self.vad {
            c.vad.engine = if v == "energy" { config::VadEngine::Energy } else { config::VadEngine::Silero };
        }
        if let Some(v) = self.vad_margin {
            c.vad.margin_db = v;
        }
        if let Some(v) = self.vad_end_ms {
            c.vad.end_ms = v;
        }
        if let Some(v) = self.mic_gain {
            c.audio.mic_gain_db = v;
        }
        if let Some(v) = &self.input_device {
            c.audio.input_device = Some(v.clone());
        }
        if let Some(v) = &self.tts {
            c.tts.engine = if v == "silencio" { TtsEngine::Silencio } else { TtsEngine::Lfm3 };
        }
        if let Some(v) = &self.tts_voice {
            c.tts.voice = v.clone();
        }
        if let Some(v) = &self.pipeline {
            c.pipeline = if v == "cascade" { Pipeline::Cascade } else { Pipeline::Lfm3 };
        }
        if let Some(v) = &self.output_device {
            c.audio.output_device = Some(v.clone());
        }
        if self.wake_word {
            c.wake.enabled = true;
        }
        if self.no_wake_word {
            c.wake.enabled = false;
        }
        Ok(())
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    env_logger::Builder::new()
        .filter_level(log::LevelFilter::Warn)
        .filter_module("wgpu_hal", log::LevelFilter::Error)
        .filter_module("harold", if cli.verbose { log::LevelFilter::Debug } else { log::LevelFilter::Info })
        .format_timestamp_secs()
        .init();
    if let Err(e) = dispatch(cli).await {
        log::error!("{e:#}");
        std::process::exit(1);
    }
}

async fn dispatch(cli: Cli) -> Result<()> {
    if let Some(Cmd::Config { what: ConfigCmd::Schema }) = &cli.cmd {
        println!("{}", Config::schema());
        return Ok(());
    }
    if let Some(Cmd::Config { what: ConfigCmd::Path }) = &cli.cmd {
        println!("{}", cli.config.clone().unwrap_or_else(Config::default_path).display());
        return Ok(());
    }
    let mut cfg = Config::load(cli.config.as_deref())?;
    let config_path = cli.config.clone().unwrap_or_else(Config::default_path);
    let req = |r: ipc::Request| (r, cfg.socket_path());
    let control = match cli.cmd {
        None => return run(cfg, cli.run, config_path).await,
        Some(Cmd::Run(args)) => return run(cfg, args, config_path).await,
        Some(Cmd::Bench(args)) => return bench::run(cfg, args).await,
        Some(Cmd::Wake { what: wake::WakeCmd::On }) => req(ipc::Request::Wake { on: Some(true) }),
        Some(Cmd::Wake { what: wake::WakeCmd::Off }) => req(ipc::Request::Wake { on: Some(false) }),
        Some(Cmd::Wake { what: wake::WakeCmd::Toggle }) => req(ipc::Request::Wake { on: None }),
        Some(Cmd::Wake { what }) => return wake::run(&cfg, what).await,
        Some(Cmd::Config { .. }) => {
            cfg.agent.command.get_or_insert_with(agent::default_agent_cmd);
            print!("{}", toml::to_string_pretty(&cfg)?);
            return Ok(());
        }
        Some(Cmd::Toggle) => req(ipc::Request::Toggle),
        Some(Cmd::Pause) => req(ipc::Request::Pause),
        Some(Cmd::Resume) => req(ipc::Request::Resume),
        Some(Cmd::Interrupt) => req(ipc::Request::Interrupt),
        Some(Cmd::Status) => req(ipc::Request::Status),
        Some(Cmd::Notify { text, source, urgent }) => req(ipc::Request::Notify { text, source, urgent }),
    };
    let (r, path) = control;
    let st = ipc::request(&path, &r).await?;
    match r {
        ipc::Request::Status => println!("{}", serde_json::to_string_pretty(&st)?),
        ipc::Request::Notify { .. } => println!("Harold got it."),
        ipc::Request::Wake { .. } => match st["wake_word"].as_bool() {
            Some(on) => println!("The wake word is {} (until Harold restarts).", if on { "on" } else { "off" }),
            None => anyhow::bail!(
                "Harold has no wake word: he's in --text mode, or had no reference when he started \
                 (`harold wake record`, `harold wake build`, then restart him)"
            ),
        },
        _ => println!("Harold is {}.", if st["active"] == true { "active" } else { "paused" }),
    }
    Ok(())
}

async fn run(mut cfg: Config, a: RunArgs, config_path: PathBuf) -> Result<()> {
    if a.list_devices {
        return audio::list_devices();
    }
    a.apply(&mut cfg)?;
    let ui = Arc::new(UiState::default());
    if a.mic_check {
        return mic_check(&cfg, ui).await;
    }

    // the socket first: it also makes sure only one Harold runs
    let (listener, _socket_guard) = ipc::bind(&cfg.socket_path()).await?;
    let (ctl_tx, ctl_rx) = mpsc::channel(16);
    ipc::serve(listener, ctl_tx.clone());
    // clicks on the orb and its menu; what the menu changes is saved to the config file
    let on_action = move |action| {
        let save = |table: &str, key: &str, on: bool| {
            if let Err(e) = config::save_value(&config_path, table, key, on) {
                log::warn!("not saved: {e:#}");
            }
        };
        match action {
            menu::Action::Interrupt => {
                let _ = ctl_tx.try_send(session::Control::Interrupt); // ignored unless he's talking
            }
            menu::Action::Wake(on) => {
                let _ = ctl_tx.try_send(session::Control::Wake(Some(on)));
                save("wake", "enabled", on);
            }
            menu::Action::ShowText(on) => save("overlay", "text", on), // the overlay applies it itself
        }
    };

    ui.set_show_text(cfg.overlay.text);
    let style = match cfg.overlay.style {
        OverlayStyle::Waves => Some(overlay::Style::Waves),
        OverlayStyle::Orb => Some(overlay::Style::Orb),
        OverlayStyle::None => None,
    };
    if let Some(style) = style {
        overlay::spawn(style, ui.clone(), cfg.wake.phrase.clone(), on_action);
    }

    if cfg.pipeline == Pipeline::Cascade {
        return converse_cascade(&cfg, a.text, ui, ctl_rx).await;
    }
    let log_dir = cfg.log_dir();
    let server = server::ensure(&cfg.server, &log_dir.join("llama-server.log")).await?;
    let result = converse(&cfg, a.text, ui, ctl_rx).await;
    server.stop().await;
    result
}

/// The parts of the cascade pipeline, loaded and started: Parakeet, Claude, Silencio-2.
pub struct CascadeParts {
    pub asr: asr::Asr,
    pub heard: mpsc::UnboundedReceiver<asr::Heard>,
    pub brain: brain::Brain,
    pub brain_events: mpsc::UnboundedReceiver<brain::BrainEvent>,
    pub speech: tts::Speech,
    pub spoken: mpsc::UnboundedReceiver<tts::Spoken>,
}

pub fn cascade_parts(cfg: &Config, engine: Arc<tts::Engine>, speaker: &Speaker) -> Result<CascadeParts> {
    let model = cfg.asr.model.as_deref().ok_or_else(|| anyhow::anyhow!("set asr.model in the config; see README.md"))?;
    let (asr, heard) = asr::Asr::start(&config::expand(model), cfg.asr.threads)?;
    let (brain, brain_events) = brain::Brain::new(cfg.brain.command.clone().unwrap_or_else(brain::default_brain_cmd));
    let (speech, spoken) = tts::Speech::start(engine, speaker.clone());
    Ok(CascadeParts { asr, heard, brain, brain_events, speech, spoken })
}

/// Silencio-2 for the cascade pipeline, whatever `tts.engine` says.
pub fn cascade_tts(cfg: &Config) -> Result<Arc<tts::Engine>> {
    let mut t = cfg.tts.clone();
    t.engine = TtsEngine::Silencio;
    Ok(Arc::new(config::load_tts(&t)?.expect("silencio")))
}

async fn converse_cascade(cfg: &Config, text: bool, ui: Arc<UiState>, ctl_rx: mpsc::Receiver<session::Control>) -> Result<()> {
    let voice = !text;
    let engine = cascade_tts(cfg)?;
    // the cpal output stream stays here, in this future: it isn't Send
    let (_out_stream, speaker) =
        Speaker::open(cfg.audio.output_device.as_deref(), tts::SAMPLE_RATE, 0.0, ui.clone())?;
    let parts = cascade_parts(cfg, engine, &speaker)?;
    let (mic, mic_rx) = if voice {
        let (tx, rx) = mpsc::channel(500);
        let mic = Mic::new(cfg.audio.input_device.clone(), cfg.audio.mic_gain_db as f32, tx, ui.clone());
        mic.set_open(true)?;
        mic.set_open(false)?;
        (Some(mic), Some(rx))
    } else {
        (None, None)
    };
    let text_rx = if voice {
        None
    } else {
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                if tx.send(l).await.is_err() {
                    break;
                }
            }
        });
        Some(rx)
    };
    let agent = agent::Agent::Command(cfg.agent.command.clone().unwrap_or_else(agent::default_agent_cmd));
    let (tasks, finished) = agent::TaskManager::new(agent, Duration::from_secs(cfg.agent.timeout_s));
    let harold = cascade::Cascade::new(
        cascade::Config {
            voice,
            vad: cfg.vad.clone(),
            silero: audio::load_vad_model(&cfg.vad)?,
            start_paused: cfg.start_paused,
            echo: true,
            log_dir: Some(cfg.log_dir()),
        },
        parts.asr, parts.brain, parts.speech, speaker, tasks, mic, ui, None,
    )
    .with_wake(load_wake(cfg, voice)?);
    let inputs = cascade::Inputs {
        mic: mic_rx, text: text_rx, heard: parts.heard, brain: parts.brain_events, spoken: parts.spoken,
        finished, control: ctl_rx,
    };
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        r = harold.run(inputs) => r,
        _ = tokio::signal::ctrl_c() => {
            println!();
            Ok(())
        }
        _ = sigterm.recv() => Ok(()),
    }
}

async fn converse(cfg: &Config, text: bool, ui: Arc<UiState>, ctl_rx: mpsc::Receiver<session::Control>) -> Result<()> {
    let (rt, events) = realtime::Realtime::connect(&cfg.server.url).await?;
    log::info!("connected: model={} output_rate={}", rt.session["model"], rt.output_rate());

    let voice = !text;
    // the cpal output stream stays here, in this future: it isn't Send
    let mut _out_stream = None;
    let engine = if cfg.audio.speak { config::load_tts(&cfg.tts)? } else { None };
    let rate = if engine.is_some() { tts::SAMPLE_RATE } else { rt.output_rate() };
    let speaker = if cfg.audio.speak {
        let (stream, spk) = Speaker::open(cfg.audio.output_device.as_deref(), rate, cfg.audio.prebuffer_s as f32, ui.clone())?;
        _out_stream = Some(stream);
        Some(spk)
    } else {
        None
    };
    let (speech, spoken) = match (engine, &speaker) {
        (Some(e), Some(spk)) => {
            let (s, rx) = tts::Speech::start(Arc::new(e), spk.clone());
            (Some(s), Some(rx))
        }
        _ => (None, None),
    };
    let (mic, mic_rx) = if voice {
        let (tx, rx) = mpsc::channel(500);
        let mic = Mic::new(cfg.audio.input_device.clone(), cfg.audio.mic_gain_db as f32, tx, ui.clone());
        // fail now rather than on the first toggle if there's no usable mic
        mic.set_open(true)?;
        mic.set_open(false)?;
        (Some(mic), Some(rx))
    } else {
        (None, None)
    };
    let text_rx = if voice {
        None
    } else {
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                if tx.send(l).await.is_err() {
                    break;
                }
            }
        });
        Some(rx)
    };
    let (transcriber, transcripts) = if voice && cfg.audio.transcribe {
        match transcriber::Transcriber::try_start(&cfg.server.url).await {
            Some((t, ev)) => (Some(t), Some(ev)),
            None => (None, None),
        }
    } else {
        (None, None)
    };

    let agent = agent::Agent::Command(cfg.agent.command.clone().unwrap_or_else(agent::default_agent_cmd));
    let (tasks, finished) = agent::TaskManager::new(agent, Duration::from_secs(cfg.agent.timeout_s));
    let harold = session::Harold::new(
        rt,
        session::Config {
            voice,
            speak: cfg.audio.speak,
            vad: cfg.vad.clone(),
            silero: audio::load_vad_model(&cfg.vad)?,
            start_paused: cfg.start_paused,
            echo: true,
            log_dir: Some(cfg.log_dir()),
            speech,
        },
        tasks, speaker, mic, transcriber, ui, None,
    )
    .with_wake(load_wake(cfg, voice)?);
    let inputs = session::Inputs { events, mic: mic_rx, text: text_rx, transcripts, finished, control: ctl_rx, spoken };
    let mut sigterm = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        r = harold.run(inputs) => r,
        _ = tokio::signal::ctrl_c() => {
            println!();
            Ok(())
        }
        _ = sigterm.recv() => Ok(()), // systemctl stop
    }
}

/// The wake word detector, unless Harold is in --text mode. It's loaded even when wake.enabled is
/// off (if there's a reference), so `harold wake on` can turn it on without a restart.
fn load_wake(cfg: &Config, voice: bool) -> Result<Option<wake::WakeWord>> {
    let w = &cfg.wake;
    if !voice || (!w.enabled && !config::expand(&w.reference).exists()) {
        return Ok(None);
    }
    let mut ww = match wake::WakeWord::load(w) {
        Ok(ww) => ww,
        Err(e) if !w.enabled => {
            log::warn!("wake word unavailable: {e:#}");
            return Ok(None);
        }
        Err(e) => return Err(e),
    };
    ww.on = w.enabled;
    if ww.on {
        log::info!("wake word \"{}\" on: the mic stays open while paused", ww.name);
    }
    Ok(Some(ww))
}

/// Live meter: level, noise floor, and when the VAD would open/close your turn.
async fn mic_check(cfg: &Config, ui: Arc<UiState>) -> Result<()> {
    let (tx, mut rx) = mpsc::channel(500);
    let mic = Mic::new(cfg.audio.input_device.clone(), cfg.audio.mic_gain_db as f32, tx, ui);
    mic.set_open(true)?;
    let mut vad = Vad::new(cfg.vad.clone(), audio::load_vad_model(&cfg.vad)?);
    let silero = cfg.vad.engine == config::VadEngine::Silero;
    println!("Talk and watch the bar. Speech should rise well above 'floor'; Ctrl+C to stop.");
    let mut n = 0u32;
    let mut out = std::io::stdout();
    loop {
        tokio::select! {
            f = rx.recv() => {
                let Some(f) = f else { return Ok(()) };
                match vad.feed(f) {
                    VadEvent::Start(_) => print!("\n▶ turn started\n"),
                    VadEvent::End => print!("\n■ turn ended\n"),
                    _ => {}
                }
                n += 1;
                if n % 5 == 0 { // ~10 updates a second
                    let level = vad.level_db;
                    let bar = "█".repeat(((level + 90.0) / 2.0).max(0.0) as usize);
                    let state = if vad.speaking { "SPEECH" } else { "      " };
                    let clipped = mic.clipped.load(std::sync::atomic::Ordering::Relaxed);
                    let clip = if clipped > 0 { format!(" CLIPPING x{clipped}") } else { String::new() };
                    if silero {
                        let pbar = "█".repeat((vad.prob * 20.0) as usize);
                        print!("\r{level:6.1} dB  speech {:4.2} {pbar:<20}  {state} {bar:<45}{clip}", vad.prob);
                    } else {
                        print!("\r{level:6.1} dB  floor {:6.1}  trigger >{:6.1}  {state} {bar:<45}{clip}", vad.floor_db, vad.trigger_db());
                    }
                    let _ = out.flush();
                }
            }
            _ = tokio::signal::ctrl_c() => {
                println!();
                return Ok(());
            }
        }
    }
}
