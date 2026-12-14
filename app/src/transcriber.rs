//! What the user actually said: a second realtime session on the same server, in transcription mode.
//!
//! The same LFM3-Audio model does the ASR (no second model). It needs its own server slot (`-np 2`).
//! The user's audio is held and transcribed after Harold has generated his reply, so the two never
//! compete for the CPU: the transcript arrives ~2-3 s after Harold's reply.

use std::time::Duration;

use anyhow::Result;
use regex::Regex;
use serde_json::json;

use crate::audio::MIC_RATE;
use crate::realtime::{Events, Realtime};

/// The user asking to drop something. Checked on the user's own words, so it works even when the
/// model says "OK, let's move on" without calling never_mind.
pub fn asks_to_cancel(transcript: &str) -> bool {
    static RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(never ?mind|forget (it|that|about)|don'?t bother|scratch that|call (it|that) off|cancel|stop (that|it|this|looking|searching|working|the))\b",
        )
        .unwrap()
    })
    .is_match(transcript)
}

pub struct Transcriber {
    rt: Realtime,
    buf: Vec<i16>, // the current utterance, held until commit
}

impl Transcriber {
    /// Open the transcription session, or explain why not (e.g. a server started with -np 1).
    pub async fn try_start(url: &str) -> Option<(Self, Events)> {
        let start = async {
            let (rt, events) = Realtime::connect(url).await?;
            rt.update_session(json!({
                "type": "transcription",
                "audio": { "input": { "format": { "type": "audio/pcm", "rate": MIC_RATE },
                                      "transcription": { "language": "en" } } },
            }));
            Ok::<_, anyhow::Error>((Self { rt, buf: Vec::new() }, events))
        };
        match tokio::time::timeout(Duration::from_secs(10), start).await {
            Ok(Ok(v)) => Some(v),
            Ok(Err(e)) => {
                log::warn!("no transcripts ({e:#}); the server needs two slots (-np 2)");
                None
            }
            Err(_) => {
                log::warn!("no transcripts (timed out); the server needs two slots (-np 2)");
                None
            }
        }
    }

    /// Held back instead of streamed: encoding it now would run alongside the conversation
    /// session's encoding while the user talks, and cost Harold ~1 s before his first word.
    pub fn append(&mut self, pcm: &[i16]) {
        self.buf.extend_from_slice(pcm);
    }

    /// Drop the held utterance (Harold was paused mid-turn).
    pub fn discard(&mut self) {
        self.buf.clear();
    }

    /// Send the held utterance and transcribe it (call once Harold's reply is generated).
    pub fn commit(&mut self) -> Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let audio = std::mem::take(&mut self.buf);
        for chunk in audio.chunks(MIC_RATE as usize) {
            self.rt.append_audio(chunk); // 1 s chunks
        }
        self.rt.send("input_audio_buffer.commit", serde_json::Value::Null);
        Ok(())
    }
}
