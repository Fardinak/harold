//! Harold as a three-step pipeline: mic -> VAD -> Parakeet (asr.rs) -> Claude (brain.rs) ->
//! Silencio-2 (tts.rs) -> speaker, with background tasks for real work (agent.rs).
//!
//! Same shape as session.rs: one task owns all conversation state and reacts to whichever input
//! arrives next. It accepts the same controls and reports the same observations, so the control
//! socket, the overlay and `harold bench` work unchanged.

use std::collections::VecDeque;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use tokio::sync::mpsc;

use crate::agent::{self, Finished, TaskManager};
use crate::asr::{Asr, Heard};
use crate::audio::{Frame, Mic, Speaker, Vad, VadConfig, VadEvent};
use crate::brain::{Action, ActionFilter, Brain, BrainEvent};
use crate::session::{conversation_log, Control, Kind, Observed, ResponseReport, Status};
use crate::silero::SileroModel;
use crate::transcriber::asks_to_cancel;
use crate::tts::{Sentences, Speech, Spoken};
use crate::ui::{Mode, UiState};

/// Said by Harold himself when Claude asks for a lookup without a word first.
const ACKS: [&str; 5] = ["Sure, one sec.", "On it.", "Let me find out.", "Give me a moment.", "Sure, let me check."];

pub struct Config {
    pub voice: bool,
    pub vad: VadConfig,
    pub silero: Option<SileroModel>,
    pub start_paused: bool,
    pub echo: bool,
    pub log_dir: Option<PathBuf>,
}

pub struct Inputs {
    pub mic: Option<mpsc::Receiver<Frame>>,
    pub text: Option<mpsc::Receiver<String>>,
    pub heard: mpsc::UnboundedReceiver<Heard>,
    pub brain: mpsc::UnboundedReceiver<BrainEvent>,
    pub spoken: mpsc::UnboundedReceiver<Spoken>,
    pub finished: mpsc::UnboundedReceiver<Finished>,
    pub control: mpsc::Receiver<Control>,
}

struct Announcement {
    msg: String,
    urgent: bool,
}

pub struct Cascade {
    cfg: Config,
    asr: Asr,
    brain: Brain,
    speech: Speech,
    speaker: Speaker,
    tasks: TaskManager,
    mic: Option<Mic>,
    vad: Vad,
    ui: Arc<UiState>,
    observer: Option<mpsc::UnboundedSender<Observed>>,

    active: bool,
    user_speaking: bool,
    hearing: bool,    // the turn is over and Parakeet is finishing the transcript
    warming: bool,    // the hidden warm-up exchange with Claude is under way
    responding: bool, // Claude is writing a reply
    dropping: bool,   // ignore the rest of the current reply (Harold was paused)
    urgent_while_paused: bool,
    pending_announcements: VecDeque<Announcement>,
    pending_text: VecDeque<String>,
    acks: usize,

    // the reply being written
    kind: Kind,
    t_request: Instant,
    t_first_text: Option<Instant>,
    said: String,
    actions: ActionFilter,
    sentences: Sentences,
    text_open: bool,
}

async fn recv_opt<T>(rx: &mut Option<mpsc::Receiver<T>>) -> Option<T> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

impl Cascade {
    #[allow(clippy::too_many_arguments)]
    pub fn new(cfg: Config, asr: Asr, brain: Brain, speech: Speech, speaker: Speaker, tasks: TaskManager,
               mic: Option<Mic>, ui: Arc<UiState>, observer: Option<mpsc::UnboundedSender<Observed>>) -> Self {
        let vad = Vad::new(cfg.vad.clone(), cfg.silero.clone());
        Self {
            cfg, asr, brain, speech, speaker, tasks, mic, vad, ui, observer,
            active: false,
            user_speaking: false,
            hearing: false,
            warming: false,
            responding: false,
            dropping: false,
            urgent_while_paused: false,
            pending_announcements: VecDeque::new(),
            pending_text: VecDeque::new(),
            acks: 0,
            kind: Kind::Reply,
            t_request: Instant::now(),
            t_first_text: None,
            said: String::new(),
            actions: ActionFilter::default(),
            sentences: Sentences::default(),
            text_open: false,
        }
    }

    fn say(&self, text: &str) {
        if self.cfg.echo {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(text.as_bytes());
            let _ = out.flush();
        }
    }

    fn observe(&self, ev: Observed) {
        if let Some(o) = &self.observer {
            let _ = o.send(ev);
        }
    }

    pub async fn run(mut self, mut inp: Inputs) -> Result<()> {
        match self.brain.warm_up().await {
            Ok(()) => self.warming = true,
            Err(e) => log::error!("starting the brain: {e:#}"),
        }
        if self.cfg.start_paused {
            self.say("⏸  Harold is paused: `harold toggle` (or your shortcut) wakes him.\n");
        } else {
            self.resume();
        }
        let mut tick = tokio::time::interval(Duration::from_millis(250));
        let mut stdin_closed = false;
        loop {
            tokio::select! {
                Some(frame) = recv_opt(&mut inp.mic) => self.on_mic(frame),
                Some(h) = inp.heard.recv() => self.on_heard(h).await,
                Some(ev) = inp.brain.recv() => self.on_brain(ev),
                Some(s) = inp.spoken.recv() => self.on_spoken(s),
                line = recv_opt(&mut inp.text), if !stdin_closed => match line {
                    Some(l) => if !l.trim().is_empty() { self.pending_text.push_back(l.trim().to_string()) },
                    None => stdin_closed = true,
                },
                Some(f) = inp.finished.recv() => self.on_task_finished(f).await,
                Some(c) = inp.control.recv() => self.on_control(c).await,
                _ = tick.tick() => self.try_announce().await,
            }
            self.try_text().await;
            if stdin_closed && self.idle() && self.pending_text.is_empty() && !self.talking() {
                return Ok(());
            }
            self.update_ui();
        }
    }

    fn idle(&self) -> bool {
        !self.responding && !self.user_speaking && !self.hearing
    }

    fn talking(&self) -> bool {
        self.speaker.busy(Duration::from_millis(400)) || self.speech.busy()
    }

    fn update_ui(&self) {
        let mode = if self.user_speaking {
            Mode::Listening
        } else if self.responding || self.hearing {
            Mode::Thinking
        } else {
            Mode::Idle
        };
        self.ui.set_mode(mode);
        self.ui.set_tasks(self.tasks.running().len() as u32);
        self.ui.set_visible(self.active || self.responding || self.talking());
    }

    // ------------------------------------------------------------ control

    async fn on_control(&mut self, c: Control) {
        match c {
            Control::Toggle => {
                if self.active {
                    self.pause()
                } else {
                    self.resume()
                }
            }
            Control::Pause => self.pause(),
            Control::Resume => self.resume(),
            Control::Notify { text, source, urgent } => {
                let msg = match source {
                    Some(src) => format!("[A message from {src}: {text}] Tell the user about it briefly and naturally."),
                    None => format!("[A message for the user: {text}] Tell the user about it briefly and naturally."),
                };
                self.say(&format!("📣 {}{text}\n", if urgent { "(urgent) " } else { "" }));
                self.pending_announcements.push_back(Announcement { msg, urgent });
                self.try_announce().await;
            }
            Control::Status(reply) => {
                let _ = reply.send(Status {
                    active: self.active,
                    listening: self.user_speaking,
                    responding: self.responding || self.hearing,
                    speaking: self.talking(),
                    pending_announcements: self.pending_announcements.len(),
                    running_tasks: self.tasks.running().iter().map(|t| t.request.clone()).collect(),
                });
            }
        }
    }

    fn resume(&mut self) {
        if self.active {
            return;
        }
        self.active = true;
        if let Some(mic) = &self.mic {
            if let Err(e) = mic.set_open(true) {
                log::error!("{e:#}");
            }
        }
        self.vad.reset();
        self.say(if self.cfg.voice { "🎙  Harold is listening.\n" } else { "⌨  Harold is active: type to him.\n" });
    }

    fn pause(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        if let Some(mic) = &self.mic {
            if let Err(e) = mic.set_open(false) {
                log::error!("{e:#}");
            }
        }
        if self.user_speaking || self.vad.speaking || self.hearing {
            self.asr.discard();
        }
        self.vad.reset();
        self.user_speaking = false;
        self.hearing = false;
        if self.responding {
            self.dropping = true; // Claude finishes the reply, but nobody hears it
        }
        self.sentences.reset();
        self.speech.cancel();
        self.speaker.flush();
        self.say("⏸  Harold is paused.\n");
    }

    // ------------------------------------------------------------ input

    fn on_mic(&mut self, frame: Frame) {
        if !self.active {
            return;
        }
        // half-duplex: ignore the mic while Harold thinks or talks, so he can't hear himself
        if self.responding || self.hearing || self.talking() {
            if self.vad.speaking || self.user_speaking {
                self.vad.reset();
                self.user_speaking = false;
                self.asr.discard();
            }
            return;
        }
        match self.vad.feed(frame) {
            VadEvent::None => {}
            VadEvent::Start(frames) => {
                self.user_speaking = true;
                self.asr.begin();
                for f in &frames {
                    self.asr.feed(f);
                }
            }
            VadEvent::Speech(f) => self.asr.feed(&f),
            VadEvent::End => {
                let now = Instant::now();
                self.user_speaking = false;
                self.hearing = true;
                self.observe(Observed::TurnEnded { at: now });
                self.asr.end(now);
            }
        }
    }

    async fn on_heard(&mut self, h: Heard) {
        if !self.hearing {
            return; // discarded meanwhile
        }
        self.hearing = false;
        log::info!("asr: {:?} ready {:.2}s after the turn ended", h.text, (h.done - h.turn_end).as_secs_f32());
        if h.text.is_empty() {
            return; // a noise: nothing to answer
        }
        self.say(&format!("👤 {}\n", h.text));
        conversation_log(&self.cfg.log_dir, "you", &h.text);
        self.observe(Observed::Transcript(h.text.clone()));
        if asks_to_cancel(&h.text) {
            if let Some(id) = self.tasks.best_match(&h.text) {
                self.cancel_task(id);
            }
        }
        self.ask(&h.text, Kind::Reply, h.turn_end).await;
    }

    async fn try_text(&mut self) {
        if !self.active || !self.idle() {
            return;
        }
        if let Some(line) = self.pending_text.pop_front() {
            conversation_log(&self.cfg.log_dir, "you", &line);
            self.ask(&line, Kind::Reply, Instant::now()).await;
        }
    }

    /// Send a message to Claude, with the running requests in front so it can answer "how's it going?".
    async fn ask(&mut self, text: &str, kind: Kind, since: Instant) {
        let running = self.tasks.running();
        let msg = if running.is_empty() {
            text.to_string()
        } else {
            let list: Vec<String> = running
                .iter()
                .map(|t| format!("{}. \"{}\" ({} s so far)", t.id, t.request, t.elapsed()))
                .collect();
            format!("[Running: {}]\n{text}", list.join("; "))
        };
        self.responding = true;
        self.dropping = false;
        self.urgent_while_paused = false;
        self.kind = kind;
        self.t_request = since;
        self.t_first_text = None;
        self.said.clear();
        self.actions.reset();
        self.sentences.reset();
        if let Err(e) = self.brain.send(&msg).await {
            log::error!("brain: {e:#}");
            self.responding = false;
        }
    }

    // ------------------------------------------------------------ output

    fn audible(&self) -> bool {
        !self.dropping && (self.active || self.urgent_while_paused)
    }

    fn on_brain(&mut self, ev: BrainEvent) {
        if self.warming {
            // the hidden warm-up exchange (Claude answers messages in order, so a real turn waits behind it)
            match ev {
                BrainEvent::Done { .. } => {
                    self.warming = false;
                    log::info!("brain ready {:.1}s after start", self.brain.started.map_or(0.0, |t| t.elapsed().as_secs_f32()));
                }
                BrainEvent::Exited => self.warming = false,
                BrainEvent::Text(_) => {}
            }
            return;
        }
        match ev {
            BrainEvent::Text(delta) => {
                if !self.responding {
                    return;
                }
                self.t_first_text.get_or_insert_with(Instant::now);
                self.said.push_str(&delta);
                let speakable = self.actions.push(&delta);
                if self.dropping {
                    return;
                }
                if !self.text_open {
                    self.say("🤖 ");
                    self.text_open = true;
                }
                self.say(&speakable);
                if self.audible() {
                    for s in self.sentences.push(&speakable) {
                        self.speech.say(s);
                    }
                }
            }
            BrainEvent::Done { output_tokens, ttft_ms, error } => {
                if let Some(e) = error {
                    log::error!("brain: {e}");
                }
                self.reply_done(output_tokens, ttft_ms);
            }
            BrainEvent::Exited => {
                log::error!("the brain process exited");
                if self.responding {
                    self.reply_done(None, None);
                }
            }
        }
    }

    fn reply_done(&mut self, output_tokens: Option<u64>, ttft_ms: Option<u64>) {
        if self.text_open {
            self.say("\n");
            self.text_open = false;
        }
        let rest = self.actions.finish();
        let actions = std::mem::take(&mut self.actions.actions);
        let spoken = strip_actions(&self.said);
        let audible = self.audible();
        if audible {
            for s in self.sentences.push(&rest) {
                self.speech.say(s);
            }
            if let Some(s) = self.sentences.finish() {
                self.speech.say(s);
            }
        }
        if !spoken.is_empty() {
            conversation_log(&self.cfg.log_dir, "harold", &spoken);
        }

        // what Claude asked for
        let mut started = false;
        for a in &actions {
            match a {
                Action::LookInto(request) => {
                    self.observe(Observed::ToolCall { name: "look_into".into(), args: request.clone(), forced: false });
                    if let Some(t) = self.tasks.duplicate_of(request) {
                        log::info!("look_into repeats task {}; not starting it again", t.id);
                    } else {
                        let id = self.tasks.start(request.clone());
                        self.say(&format!("🔧 look_into #{id}: {request}\n"));
                        self.observe(Observed::TaskStarted);
                        started = true;
                    }
                }
                Action::NeverMind(n) => {
                    self.observe(Observed::ToolCall { name: "never_mind".into(), args: format!("{n:?}"), forced: false });
                    let id = n.or_else(|| self.tasks.running().last().map(|t| t.id));
                    if let Some(id) = id {
                        self.cancel_task(id);
                    }
                }
            }
        }
        // a lookup without a word first: Harold acknowledges it himself
        if started && spoken.is_empty() && audible {
            self.acks += 1;
            let ack = ACKS[self.acks % ACKS.len()];
            self.say(&format!("🤖 {ack}\n"));
            self.speech.say(ack.to_string());
        }
        if audible {
            self.speech.end(self.t_request, self.kind.as_str());
        }

        let now = Instant::now();
        let mut parts = vec![format!("kind={}", self.kind.as_str()), format!("wall={:.1}s", (now - self.t_request).as_secs_f32())];
        if let Some(t) = self.t_first_text {
            parts.push(format!("first_text={:.2}s", (t - self.t_request).as_secs_f32()));
        }
        if let Some(n) = output_tokens {
            parts.push(format!("tokens={n}"));
        }
        if let Some(ms) = ttft_ms {
            parts.push(format!("api_ttft={:.2}s", ms as f32 / 1000.0));
        }
        log::info!("reply: {}", parts.join(" "));
        self.observe(Observed::Response(ResponseReport {
            kind: self.kind,
            t_first_audio: None,
            t_done: now,
            audio_s: 0.0,
            said: spoken,
            tokens: output_tokens,
        }));
        self.responding = false;
        self.dropping = false;
    }

    fn on_spoken(&mut self, s: Spoken) {
        let mut parts = vec![format!("audio={:.1}s", s.audio_s)];
        if let Some(t) = s.first_audio {
            parts.push(format!("first_audio={:.2}s", (t - s.since).as_secs_f32()));
            let gen = (s.done - t).as_secs_f32();
            if gen > 0.0 && s.audio_s > 0.0 {
                parts.push(format!("speed={:.2}x realtime", s.audio_s / gen));
            }
        }
        log::info!("speech: {}", parts.join(" "));
        self.observe(Observed::Spoken(s));
    }

    // ------------------------------------------------------------ tasks

    fn cancel_task(&mut self, id: u32) {
        let was_running = self.tasks.is_running(id);
        let msg = self.tasks.cancel(id);
        if was_running {
            self.say(&format!("🛑 {msg}\n"));
            let request = self.tasks.request(id).unwrap_or_default();
            self.observe(Observed::Cancelled { request });
        }
    }

    async fn on_task_finished(&mut self, f: Finished) {
        let Some(task) = self.tasks.finish(f) else { return };
        let msg = match task.status {
            agent::Status::Done => format!(
                "[Answer to request {} \"{}\": {}] Tell the user naturally, as if you found it yourself.",
                task.id, task.request, task.result
            ),
            agent::Status::Failed => format!(
                "[Answer to request {} \"{}\": it didn't work: {}] Tell the user briefly that you couldn't get it.",
                task.id, task.request, task.result
            ),
            _ => return,
        };
        let line = format!("📬 task {} {}\n", task.id, task.status.as_str());
        self.say(&line);
        self.pending_announcements.push_back(Announcement { msg, urgent: false });
        self.try_announce().await;
    }

    /// Have Claude tell the next answer or notification, when nobody is talking.
    async fn try_announce(&mut self) {
        if !self.idle() || self.talking() {
            return;
        }
        let Some(i) = self.pending_announcements.iter().position(|a| self.active || a.urgent) else { return };
        let a = self.pending_announcements.remove(i).unwrap();
        let urgent_while_paused = !self.active;
        self.ask(&a.msg, Kind::Announce, Instant::now()).await;
        self.urgent_while_paused = urgent_while_paused;
    }
}

/// The reply without its `[[actions]]`, trimmed.
fn strip_actions(said: &str) -> String {
    let mut f = ActionFilter::default();
    let mut s = f.push(said);
    s.push_str(&f.finish());
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips() {
        assert_eq!(strip_actions("Sure, one sec.\n[[look_into: weather]]"), "Sure, one sec.");
    }
}
