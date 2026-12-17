//! Harold's configuration: `~/.config/harold/config.toml` (or `--config FILE`).
//!
//! Every field is optional; a missing file means all defaults. Command-line flags override it.
//! `harold config schema` prints the JSON Schema generated from these types (checked in as
//! `app/config.schema.json`), so editors can validate and complete the file.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Harold's configuration.
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct Config {
    /// Start paused (mic closed, overlay hidden) until `harold toggle` or `harold resume`.
    pub start_paused: bool,
    /// Folder for the conversation log and llama-server's output. `~` is expanded.
    pub log_dir: String,
    pub server: ServerConfig,
    /// How Harold hears, thinks and speaks.
    pub pipeline: Pipeline,
    pub audio: AudioConfig,
    pub tts: TtsConfig,
    pub asr: AsrConfig,
    pub brain: BrainConfig,
    pub vad: VadConfig,
    pub agent: AgentConfig,
    pub overlay: OverlayConfig,
    pub socket: SocketConfig,
    pub wake: WakeConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            start_paused: false,
            log_dir: "~/.local/state/harold".into(),
            server: Default::default(),
            pipeline: Pipeline::Lfm3,
            audio: Default::default(),
            tts: Default::default(),
            asr: Default::default(),
            brain: Default::default(),
            vad: Default::default(),
            agent: Default::default(),
            overlay: Default::default(),
            socket: Default::default(),
            wake: Default::default(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    /// Fastest on the i5-1038NG7 (~0.9x real time vs 0.44x on the Iris iGPU).
    Cpu,
    /// Vulkan, all layers offloaded.
    Gpu,
}

/// The model server: llama.cpp's `llama-server` with the realtime API.
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct ServerConfig {
    /// Realtime endpoint. If nothing listens on its host and port, Harold starts llama-server there.
    pub url: String,
    /// Start llama-server when nothing is listening on `url`. If false, a running server is required.
    pub spawn: bool,
    /// The llama-server executable.
    pub binary: String,
    /// Model GGUF (required when Harold starts the server). `~` is expanded.
    pub model: Option<String>,
    /// Multimodal (audio) projector GGUF. `~` is expanded.
    pub mmproj: Option<String>,
    pub device: Device,
    /// Context size in tokens, shared by all slots.
    pub context: u32,
    /// Parallel slots: one for the conversation, one for transcribing what you say.
    pub slots: u32,
    /// Extra llama-server arguments, appended last.
    pub extra_args: Vec<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            url: "ws://127.0.0.1:8080/v1/realtime".into(),
            spawn: true,
            binary: "llama-server".into(),
            model: None,
            mmproj: None,
            device: Device::Cpu,
            context: 16384,
            slots: 2,
            extra_args: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct AudioConfig {
    /// Input device: part of its name (see `harold --list-devices`). Default: the system default.
    pub input_device: Option<String>,
    /// Output device: part of its name. Default: the system default.
    pub output_device: Option<String>,
    /// Boost on the mic in dB. 24 suits the very quiet MacBook T2 internal mic; use ~0 for a headset.
    pub mic_gain_db: f64,
    /// Seconds of reply audio to queue before playing. Raise it if speech stutters.
    pub prebuffer_s: f64,
    /// Speak replies (false: text only).
    pub speak: bool,
    /// Transcribe what you say, for the conversation log and "never mind" detection (needs 2 slots).
    pub transcribe: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self { input_device: None, output_device: None, mic_gain_db: 24.0, prebuffer_s: 0.8, speak: true, transcribe: true }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum Pipeline {
    /// LFM3-Audio on llama-server hears, chats and calls tools (`[server]`); `[tts]` picks the voice.
    Lfm3,
    /// Three steps: Parakeet hears (`[asr]`), Claude thinks (`[brain]`), Silencio-2 speaks (`[tts]`,
    /// whose engine is then always Silencio-2). No llama-server.
    Cascade,
}

/// Speech recognition for the cascade pipeline: a transcribe.cpp GGUF, run in-process.
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct AsrConfig {
    /// The model, e.g. parakeet-unified-en-0.6b-Q8_0.gguf from
    /// https://huggingface.co/handy-computer/parakeet-unified-en-0.6b-gguf. `~` is expanded.
    pub model: Option<String>,
    /// CPU threads (0: the library's default).
    pub threads: i32,
}

impl Default for AsrConfig {
    fn default() -> Self {
        Self { model: None, threads: 4 }
    }
}

/// The conversation model for the cascade pipeline: a long-running command speaking Claude Code's
/// stream-json protocol.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct BrainConfig {
    /// Default: `claude -p --model haiku` in stream-json mode, without tools (see app/src/brain.rs).
    pub command: Option<Vec<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum TtsEngine {
    /// LFM3-Audio speaks its replies itself (its female voice: with tools offered it ignores the voice setting).
    Lfm3,
    /// LFM3-Audio only writes text and Silencio-2 speaks it, in-process with tract: male or
    /// female voice, emotion and sound tags. Needs `model_dir`.
    Silencio,
}

/// Who speaks Harold's replies.
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct TtsConfig {
    pub engine: TtsEngine,
    /// Silencio-2 ONNX export (flow_prefill.onnx, flow_step.onnx, mimi_decode.onnx, tokenizer.json,
    /// meta.json, voices/), made by eval/silencio2/scripts/export_onnx.py. `~` is expanded.
    pub model_dir: Option<String>,
    /// Silencio-2 voice: "male" (7127), "female" (3575) or another exported voice id.
    pub voice: String,
}

impl Default for TtsConfig {
    fn default() -> Self {
        Self { engine: TtsEngine::Lfm3, model_dir: None, voice: "male".into() }
    }
}

/// Load Silencio-2 if the config uses it.
pub fn load_tts(cfg: &TtsConfig) -> Result<Option<crate::tts::Engine>> {
    match cfg.engine {
        TtsEngine::Lfm3 => Ok(None),
        TtsEngine::Silencio => {
            let dir = cfg.model_dir.as_deref().ok_or_else(|| {
                anyhow::anyhow!("set tts.model_dir in the config (or tts.engine = \"lfm3\"); see README.md")
            })?;
            Ok(Some(crate::tts::Engine::load(&expand(dir), &cfg.voice)?))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum VadEngine {
    /// Silero VAD, a small neural network: tells speech from other sounds. Needs `silero_model`.
    Silero,
    /// Loudness above an adaptive noise floor: no model, but noise can trigger it.
    Energy,
}

/// When your turn starts and ends.
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct VadConfig {
    pub engine: VadEngine,
    /// Silero VAD ONNX model (v5), from
    /// https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
    pub silero_model: Option<String>,
    /// Silero: speech probability that opens a turn (0..1). While you talk, the bar is 0.15 lower.
    pub threshold: f64,
    /// Energy: how far above the noise floor counts as speech, in dB.
    pub margin_db: f64,
    /// Energy: never trigger below this level (dBFS), even in a silent room.
    pub min_db: f64,
    /// Speech needed before a turn opens, in ms (filters clicks and coughs).
    pub start_ms: u32,
    /// Silence that ends your turn, in ms.
    pub end_ms: u32,
    /// Audio kept from before the trigger, in ms, so first syllables aren't cut.
    pub preroll_ms: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            engine: VadEngine::Silero,
            silero_model: None,
            threshold: 0.5,
            margin_db: 8.0,
            min_db: -48.0,
            start_ms: 200,
            end_ms: 800,
            preroll_ms: 300,
        }
    }
}

/// The agent that does the real work behind `look_into`.
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct AgentConfig {
    /// Command that gets the request on stdin and prints a short spoken answer on stdout.
    /// Default: `claude -p --model haiku` with read-only tools (see app/src/agent.rs).
    pub command: Option<Vec<String>>,
    /// Give up on a request after this many seconds.
    pub timeout_s: u64,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self { command: None, timeout_s: 600 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum OverlayStyle {
    /// Glowing wavy lines, bottom centre.
    Waves,
    /// A glowing orb. It starts bottom right; drag it where you like.
    Orb,
    /// No overlay.
    None,
}

#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct OverlayConfig {
    pub style: OverlayStyle,
    /// Show what is being said in a line of text under the orb. The orb's menu (right click)
    /// switches it and saves it here.
    pub text: bool,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self { style: OverlayStyle::Waves, text: true }
    }
}

/// The control socket other programs use to toggle Harold or have him tell you something.
#[derive(Debug, Clone, Default, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct SocketConfig {
    /// Default: `$XDG_RUNTIME_DIR/harold.sock`.
    pub path: Option<String>,
}

/// Wake a paused Harold by saying the wake word (Rustpotter, matched against your own recordings).
#[derive(Debug, Clone, Deserialize, Serialize, JsonSchema)]
#[serde(deny_unknown_fields, default)]
pub struct WakeConfig {
    /// Listen for the wake word while paused. The mic then stays open (its indicator stays on)
    /// while Harold is paused; only the wake word detector hears it. The orb's menu (right click)
    /// switches it and saves it here.
    pub enabled: bool,
    /// The phrase, for prompts and the reference's name.
    pub phrase: String,
    /// The wake word reference built by `harold wake build`. `~` is expanded.
    pub reference: String,
    /// Where `harold wake record` puts the clips and `harold wake build` reads them. `~` is expanded.
    pub clips_dir: String,
    /// Score (0..1) that counts as the wake word. Raise it if he wakes on other words, lower it
    /// if he misses you; `harold wake test` shows the scores.
    pub threshold: f64,
    /// Quick pre-check against the clips' average (0..1); 0 disables it.
    pub avg_threshold: f64,
    /// Scores above the threshold needed (10 ms apart) before he wakes; filters short noises.
    pub min_scores: usize,
}

impl Default for WakeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            phrase: "Hey Harold".into(),
            reference: "~/.local/share/harold/wake/hey_harold.rpw".into(),
            clips_dir: "~/.local/share/harold/wake/clips".into(),
            threshold: 0.6, // synthesized test: the wake word peaked 0.68-0.70, other phrases <= 0.54
            avg_threshold: 0.2,
            min_scores: 5,
        }
    }
}

impl Config {
    pub fn default_path() -> PathBuf {
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home().join(".config"));
        base.join("harold/config.toml")
    }

    /// Load `path`, or the default location (where a missing file means defaults).
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let (path, required) = match path {
            Some(p) => (p.to_path_buf(), true),
            None => (Self::default_path(), false),
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => toml::from_str(&text).with_context(|| format!("reading {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !required => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
        }
    }

    pub fn log_dir(&self) -> PathBuf {
        expand(&self.log_dir)
    }

    pub fn socket_path(&self) -> PathBuf {
        match &self.socket.path {
            Some(p) => expand(p),
            None => std::env::var_os("XDG_RUNTIME_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir)
                .join("harold.sock"),
        }
    }

    pub fn schema() -> String {
        serde_json::to_string_pretty(&schemars::schema_for!(Config)).unwrap()
    }
}

/// Set `[table] key = value` in the config file at `path`, keeping everything else in it as it
/// was, comments included. A missing file is created. A symlink is followed, so the file it
/// points to is what changes.
pub fn save_value(path: &Path, table: &str, key: &str, value: impl Into<toml_edit::Value>) -> Result<()> {
    let path = match std::fs::canonicalize(path) {
        Ok(p) => p,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => path.to_path_buf(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
    };
    let mut doc: toml_edit::DocumentMut = text.parse().with_context(|| format!("reading {}", path.display()))?;
    let section = doc.entry(table).or_insert_with(toml_edit::table);
    let section = section.as_table_like_mut().with_context(|| format!("{table} in {} isn't a table", path.display()))?;
    match section.get_mut(key).and_then(|item| item.as_value_mut()) {
        // in place, so a comment after it stays
        Some(v) => {
            let decor = v.decor().clone();
            *v = value.into();
            *v.decor_mut() = decor;
        }
        None => {
            section.insert(key, toml_edit::value(value));
        }
    }
    // a new file beside it, then renamed over it: never half written
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("toml.new");
    std::fs::write(&tmp, doc.to_string()).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("writing {}", path.display()))
}

pub fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

/// Expand a leading `~/`.
pub fn expand(p: &str) -> PathBuf {
    match p.strip_prefix("~/") {
        Some(rest) => home().join(rest),
        None if p == "~" => home(),
        None => PathBuf::from(p),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saving_keeps_the_rest_of_the_file() {
        let dir = std::env::temp_dir().join(format!("harold-config-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let real = dir.join("real.toml");
        let link = dir.join("config.toml");
        let _ = std::fs::remove_file(&link);
        std::fs::write(&real, "# mine\npipeline = \"lfm3\"\n\n[wake]\nenabled = true # on for now\nthreshold = 0.5\n").unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();

        save_value(&link, "wake", "enabled", false).unwrap();
        save_value(&link, "overlay", "text", false).unwrap();
        let text = std::fs::read_to_string(&real).unwrap();
        assert!(std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        assert!(text.starts_with("# mine\npipeline = \"lfm3\"\n"), "{text}");
        assert!(text.contains("enabled = false # on for now\nthreshold = 0.5\n"), "{text}");
        let cfg: Config = toml::from_str(&text).unwrap();
        assert!(!cfg.wake.enabled && !cfg.overlay.text);

        let fresh = dir.join("new/config.toml");
        save_value(&fresh, "overlay", "text", true).unwrap();
        assert!(toml::from_str::<Config>(&std::fs::read_to_string(&fresh).unwrap()).unwrap().overlay.text);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
