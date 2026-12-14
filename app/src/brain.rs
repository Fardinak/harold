//! Harold's brain in the cascade pipeline: one long-running `claude -p` session in stream-json
//! mode. Keeping it running costs ~140 MB but saves the CLI's ~2 s startup on every turn: after the
//! first turn the first words arrive in about a second.
//!
//! The session has no tools, so it only talks. Real work is asked for with an action written into
//! the reply (`[[look_into: ...]]`), which Harold runs as a background task (agent.rs).

use std::process::Stdio;
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

/// Worded for a voice: the reply is read aloud by Silencio-2, which knows the tags listed here.
pub const SYSTEM_PROMPT: &str = "You are Harold, a friendly voice assistant. The user talks to you by voice and your replies \
are read aloud, so talk like a person: one or two short sentences, no markdown, lists, emoji, URLs or symbols. \
Write numbers, dates and units the way they are spoken.

You can't look anything up or do anything yourself. For anything beyond small talk (facts, the date or time, news, \
weather, the web, the user's files), say a few casual words like \"Sure, one sec.\" and then write the request on its \
own line as [[look_into: the complete, self-contained request]]. The answer arrives later in a message starting with \
[Answer; tell it to the user naturally, as if you found it yourself. Never guess an answer before it arrives.

A message may start with [Running: ...], the requests still being worked on. Use it to answer questions about \
progress. To stop one the user no longer wants, write [[never_mind: its number]] and say you've stopped it.

What the user says comes from speech recognition and can be misheard: if a request seems garbled, ask.

You can add feeling with these tags, sparingly and only where it fits: <happy> <sad> <angry> <fear> <surprised> \
<whisper> at the start of a sentence (the tone holds until the next tag), and [laugh] [sigh] [gasp] [cough] \
[clear_throat] only at the very end of a sentence. Most replies need no tags.";

pub fn default_brain_cmd() -> Vec<String> {
    [
        "claude", "-p", "--model", "haiku",
        "--input-format", "stream-json", "--output-format", "stream-json",
        "--include-partial-messages", "--verbose",
        "--tools", "", "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "",
        "--system-prompt", SYSTEM_PROMPT,
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

#[derive(Debug)]
pub enum BrainEvent {
    /// A piece of the reply as it streams in.
    Text(String),
    /// The reply is complete.
    Done { output_tokens: Option<u64>, ttft_ms: Option<u64>, error: Option<String> },
    /// The process ended; the next `send` starts a new one (the conversation so far is lost).
    Exited,
}

pub struct Brain {
    cmd: Vec<String>,
    child: Option<(Child, ChildStdin)>,
    events: mpsc::UnboundedSender<BrainEvent>,
    pub started: Option<Instant>,
}

impl Brain {
    pub fn new(cmd: Vec<String>) -> (Self, mpsc::UnboundedReceiver<BrainEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self { cmd, child: None, events: tx, started: None }, rx)
    }

    /// Start the process and send a hidden first message: the first request of a session is
    /// slow (~4.5 s against ~1-3 s later), so the user's first turn shouldn't be it. The caller
    /// ignores the reply (up to its `Done`).
    pub async fn warm_up(&mut self) -> Result<()> {
        self.send("[Harold is starting up; nobody hears this reply. Reply with just: OK]").await
    }

    fn ensure(&mut self) -> Result<()> {
        if let Some((c, _)) = &mut self.child {
            if c.try_wait()?.is_none() {
                return Ok(());
            }
            log::warn!("the brain process had exited; starting a new one");
        }
        let mut child = Command::new(&self.cmd[0])
            .args(&self.cmd[1..])
            .current_dir(crate::config::home())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("starting {}", self.cmd[0]))?;
        let stdin = child.stdin.take().context("no stdin")?;
        let stdout = child.stdout.take().context("no stdout")?;
        let stderr = child.stderr.take().context("no stderr")?;
        let tx = self.events.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(ev) = serde_json::from_str::<Value>(&line) else { continue };
                match ev["type"].as_str().unwrap_or("") {
                    "stream_event" => {
                        let e = &ev["event"];
                        if e["type"] == "content_block_delta" {
                            if let Some(t) = e["delta"]["text"].as_str() {
                                let _ = tx.send(BrainEvent::Text(t.to_string()));
                            }
                        }
                    }
                    "result" => {
                        let error = (ev["is_error"] == true)
                            .then(|| ev["result"].as_str().unwrap_or("error").to_string());
                        let _ = tx.send(BrainEvent::Done {
                            output_tokens: ev["usage"]["output_tokens"].as_u64(),
                            ttft_ms: ev["ttft_ms"].as_u64(),
                            error,
                        });
                    }
                    _ => {}
                }
            }
            let _ = tx.send(BrainEvent::Exited);
        });
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                log::warn!("brain: {line}");
            }
        });
        self.started = Some(Instant::now());
        self.child = Some((child, stdin));
        Ok(())
    }

    /// Send a user message; the reply comes as events.
    pub async fn send(&mut self, text: &str) -> Result<()> {
        self.ensure()?;
        let msg = json!({"type": "user", "message": {"role": "user", "content": text}}).to_string() + "\n";
        let (_, stdin) = self.child.as_mut().unwrap();
        stdin.write_all(msg.as_bytes()).await?;
        stdin.flush().await?;
        Ok(())
    }
}

// ---------------------------------------------------------------- actions in the reply

/// What the reply asked Harold to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    LookInto(String),
    NeverMind(Option<u32>),
}

fn parse_action(inner: &str) -> Option<Action> {
    let (name, arg) = match inner.split_once(':') {
        Some((n, a)) => (n.trim(), a.trim()),
        None => (inner.trim(), ""),
    };
    match name {
        "look_into" if !arg.is_empty() => Some(Action::LookInto(arg.to_string())),
        "never_mind" => Some(Action::NeverMind(arg.trim_start_matches('#').parse().ok())),
        _ => None,
    }
}

/// Takes `[[action: ...]]` out of the streamed reply, passing the spoken text on. Holds back a
/// possible start of an action until it's resolved.
#[derive(Default)]
pub struct ActionFilter {
    buf: String,
    pub actions: Vec<Action>,
}

impl ActionFilter {
    /// Returns the text that is safe to speak so far.
    pub fn push(&mut self, delta: &str) -> String {
        self.buf.push_str(delta);
        let mut out = String::new();
        loop {
            match self.buf.find("[[") {
                Some(i) => {
                    out.push_str(&self.buf[..i]);
                    match self.buf[i..].find("]]") {
                        Some(j) => {
                            if let Some(a) = parse_action(&self.buf[i + 2..i + j]) {
                                self.actions.push(a);
                            }
                            self.buf.drain(..i + j + 2);
                        }
                        None => {
                            self.buf.drain(..i);
                            return out; // wait for the closing ]]
                        }
                    }
                }
                None => {
                    // a lone trailing "[" may become "[["
                    let keep = if self.buf.ends_with('[') { 1 } else { 0 };
                    let cut = self.buf.len() - keep;
                    out.push_str(&self.buf[..cut]);
                    self.buf.drain(..cut);
                    return out;
                }
            }
        }
    }

    /// The reply is complete: the rest (an unclosed action is dropped).
    pub fn finish(&mut self) -> String {
        let rest = std::mem::take(&mut self.buf);
        if rest.starts_with("[[") { String::new() } else { rest }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.actions.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actions() {
        let mut f = ActionFilter::default();
        assert_eq!(f.push("Sure, one sec.\n["), "Sure, one sec.\n");
        assert_eq!(f.push("[look_into: weather in Ber"), "");
        assert_eq!(f.push("lin tomorrow]] ok"), " ok");
        assert_eq!(f.finish(), "");
        assert_eq!(f.actions, vec![Action::LookInto("weather in Berlin tomorrow".into())]);
        f.reset();
        assert_eq!(f.push("Done. [[never_mind: 2]]"), "Done. ");
        assert_eq!(f.actions, vec![Action::NeverMind(Some(2))]);
        f.reset();
        assert_eq!(f.push("Ha! [laugh] Nice."), "Ha! [laugh] Nice.");
    }
}
