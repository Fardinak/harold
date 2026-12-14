//! Client for llama.cpp's OpenAI-style `/v1/realtime` WebSocket.
//!
//! Protocol notes (llama.cpp tools/server/server-realtime.cpp, build >= b11960):
//! - No server-side turn detection: the client decides when the user stopped talking
//!   and sends `response.create` (which also commits pending audio).
//! - `instructions`, `tools` and the output voice are fixed once the first audio or
//!   message has been sent.
//! - Audio in/out is base64 PCM16 mono. Input rate is set by us (server resamples),
//!   output rate is reported in `session.created` -> audio.output.format.rate.
//! - A `function_call_output` must be sent right after the response that made the
//!   call, before any new audio or message.
//!
//! Sending never blocks: messages go through a channel to a writer task, in order.

use anyhow::{bail, Context, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::Message;

pub type Events = mpsc::UnboundedReceiver<Value>;

pub struct Realtime {
    tx: mpsc::UnboundedSender<Message>,
    pub session: Value,
}

impl Realtime {
    /// Connect and wait for `session.created`. Returns the client and its incoming events;
    /// the event channel closes when the connection does.
    pub async fn connect(url: &str) -> Result<(Self, Events)> {
        let (ws, _) = tokio_tungstenite::connect_async(url)
            .await
            .with_context(|| format!("connecting to {url}"))?;
        let (mut sink, mut stream) = ws.split();

        let first: Value = loop {
            match stream.next().await {
                Some(Ok(Message::Text(t))) => break serde_json::from_str(&t)?,
                Some(Ok(_)) => continue,
                Some(Err(e)) => return Err(e.into()),
                None => bail!("connection closed before session.created"),
            }
        };
        if first["type"] != "session.created" {
            bail!("expected session.created, got {first}");
        }

        let (tx, mut out_rx) = mpsc::unbounded_channel::<Message>();
        tokio::spawn(async move {
            while let Some(m) = out_rx.recv().await {
                if sink.send(m).await.is_err() {
                    break;
                }
            }
            let _ = sink.close().await;
        });

        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Some(msg) = stream.next().await {
                match msg {
                    Ok(Message::Text(t)) => match serde_json::from_str::<Value>(&t) {
                        Ok(ev) => {
                            let kind = ev["type"].as_str().unwrap_or("");
                            if !matches!(
                                kind,
                                "response.output_audio.delta"
                                    | "response.output_text.delta"
                                    | "response.function_call_arguments.delta"
                            ) {
                                log::debug!("<< {}", clip(&t, 300));
                            }
                            if ev_tx.send(ev).is_err() {
                                break;
                            }
                        }
                        Err(e) => log::warn!("bad event from server: {e}"),
                    },
                    Ok(Message::Close(_)) => break,
                    Ok(_) => {}
                    Err(e) => {
                        log::error!("realtime connection: {e}");
                        break;
                    }
                }
            }
        });

        Ok((Self { tx, session: first["session"].clone() }, ev_rx))
    }

    pub fn output_rate(&self) -> u32 {
        self.session["audio"]["output"]["format"]["rate"].as_u64().unwrap_or(24000) as u32
    }

    /// Send `{"type": kind, ...fields}`. `fields` must be a JSON object (or null).
    pub fn send(&self, kind: &str, fields: Value) {
        let mut obj = match fields {
            Value::Object(m) => m,
            _ => Map::new(),
        };
        obj.insert("type".into(), kind.into());
        let text = Value::Object(obj).to_string();
        if kind != "input_audio_buffer.append" {
            log::debug!(">> {}", clip(&text, 300));
        }
        let _ = self.tx.send(Message::Text(text));
    }

    pub fn update_session(&self, session: Value) {
        self.send("session.update", json!({ "session": session }));
    }

    pub fn append_audio(&self, pcm: &[i16]) {
        let bytes: Vec<u8> = pcm.iter().flat_map(|s| s.to_le_bytes()).collect();
        self.send("input_audio_buffer.append", json!({ "audio": B64.encode(bytes) }));
    }

    pub fn user_text(&self, text: &str) {
        self.send(
            "conversation.item.create",
            json!({ "item": { "type": "message", "role": "user",
                              "content": [{ "type": "input_text", "text": text }] } }),
        );
    }

    pub fn tool_output(&self, call_id: &str, output: &str) {
        self.send(
            "conversation.item.create",
            json!({ "item": { "type": "function_call_output", "call_id": call_id, "output": output } }),
        );
    }

    pub fn create_response(&self, overrides: Option<Value>) {
        match overrides {
            Some(r) => self.send("response.create", json!({ "response": r })),
            None => self.send("response.create", Value::Null),
        }
    }
}

/// PCM16 samples from a `response.output_audio.delta` event.
pub fn decode_audio(ev: &Value) -> Vec<i16> {
    let Some(b64) = ev["delta"].as_str() else { return Vec::new() };
    match B64.decode(b64) {
        Ok(bytes) => bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(),
        Err(e) => {
            log::warn!("bad audio delta: {e}");
            Vec::new()
        }
    }
}

fn clip(s: &str, n: usize) -> &str {
    match s.char_indices().nth(n) {
        Some((i, _)) => &s[..i],
        None => s,
    }
}
