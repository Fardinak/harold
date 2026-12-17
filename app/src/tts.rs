//! Harold's own voice: Silencio-2 (a Pocket TTS fine-tune with emotion and sound tags) run with
//! tract, in pure Rust. LFM3 then only writes text; finished sentences are spoken here.
//!
//! The model comes as ONNX graphs exported by `eval/silencio2/scripts/export_onnx.py` (see
//! eval/silencio2/README.md): a text prefill, one flow-LM step per 80 ms audio frame, and the Mimi
//! decoder. The voice prompts are precomputed per voice, so no audio encoder is needed.
//!
//! `Speech` is the session's handle: it queues sentences for a worker thread that writes audio
//! straight into the speaker. Each sentence is generated afresh from the voice prompt, like the
//! Python package does with `copy_state=True`.

use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::time::Instant;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use tokio::sync::mpsc;
use tract_onnx::prelude::tract_ndarray::s;
use tract_onnx::prelude::*;

use crate::audio::Speaker;

type Plan = Arc<TypedRunnableModel>;

pub const SAMPLE_RATE: u32 = 24000;
const SOUNDS: [&str; 5] = ["laugh", "sigh", "gasp", "cough", "clear_throat"];
const EMOTIONS: [&str; 6] = ["happy", "sad", "angry", "fear", "surprised", "whisper"];
const MAX_TOKENS_PER_CHUNK: usize = 48; // as silencio2.tts: the generator's 50, minus the emotion tag

/// Voice ids picked by ear (eval/silencio2/README.md, "Selected voices").
pub fn voice_id(name: &str) -> &str {
    match name {
        "male" => "7127",
        "female" => "3575",
        id => id,
    }
}

struct Meta {
    s_max: usize,
    prefill_tokens: usize,
    layers: usize,
    heads: usize,
    head_dim: usize,
    frame_rate: f64,
    temp: f32,
    eos_threshold: f32,
    min_frames_before_eos: usize,
    tokens_per_second: f64,
    gen_seconds_padding: f64,
    mimi_layers: usize,
    mimi_heads: usize,
    mimi_head_dim: usize,
    mimi_window: usize,
    mimi_frames_per_latent: i64,
    mimi_states: Vec<Vec<usize>>,
}

impl Meta {
    fn load(dir: &Path) -> Result<Self> {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("meta.json"))?)?;
        let u = |v: &Value| v.as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("bad meta.json"));
        let f = |v: &Value| v.as_f64().ok_or_else(|| anyhow!("bad meta.json"));
        let m = &v["mimi"];
        let states = m["states"]
            .as_array()
            .ok_or_else(|| anyhow!("bad meta.json"))?
            .iter()
            .map(|s| s.as_array().map(|d| d.iter().filter_map(Value::as_u64).map(|x| x as usize).collect()))
            .collect::<Option<Vec<Vec<usize>>>>()
            .ok_or_else(|| anyhow!("bad meta.json"))?;
        Ok(Self {
            s_max: u(&v["s_max"])?,
            prefill_tokens: u(&v["prefill_tokens"])?,
            layers: u(&v["layers"])?,
            heads: u(&v["heads"])?,
            head_dim: u(&v["head_dim"])?,
            frame_rate: f(&v["frame_rate"])?,
            temp: f(&v["temp"])? as f32,
            eos_threshold: f(&v["eos_threshold"])? as f32,
            min_frames_before_eos: u(&v["min_frames_before_eos"])?,
            tokens_per_second: f(&v["tokens_per_second_estimate"])?,
            gen_seconds_padding: f(&v["gen_seconds_padding"])?,
            mimi_layers: u(&m["layers"])?,
            mimi_heads: u(&m["heads"])?,
            mimi_head_dim: u(&m["head_dim"])?,
            mimi_window: u(&m["window"])?,
            mimi_frames_per_latent: u(&m["frames_per_latent"])? as i64,
            mimi_states: states,
        })
    }
}

fn load_plan(path: &Path) -> Result<Plan> {
    tract_onnx::onnx()
        .model_for_path(path)
        .with_context(|| format!("loading {}", path.display()))?
        .into_optimized()?
        .into_runnable()
}

/// Flow-LM K/V after the voice prompt: [L,1,H,n,D] each.
struct Voice {
    k: Tensor,
    v: Tensor,
    n: usize,
}

fn load_voice(dir: &Path, id: &str) -> Result<Voice> {
    let path = dir.join("voices").join(format!("{id}.safetensors"));
    let bytes = std::fs::read(&path).with_context(|| format!("loading voice {}", path.display()))?;
    let hlen = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + hlen])?;
    let data = &bytes[8 + hlen..];
    let get = |name: &str| -> Result<Tensor> {
        let h = &header[name];
        if h["dtype"] != "F32" {
            bail!("{}: {name} is not F32", path.display());
        }
        let shape: Vec<usize> = h["shape"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|d| d as usize).collect();
        let off: Vec<usize> = h["data_offsets"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|d| d as usize).collect();
        let floats: Vec<f32> = data[off[0]..off[1]].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        Tensor::from_shape(&shape, &floats)
    };
    let k = get("k")?;
    let v = get("v")?;
    let n = k.shape()[3];
    Ok(Voice { k, v, n })
}

/// xorshift64* + Box-Muller: Gaussian noise without extra crates.
struct Rng(u64);
impl Rng {
    fn seeded() -> Self {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        Self(t.as_nanos() as u64 | 1)
    }
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
    }
}

struct Chunk {
    tokens: Vec<i64>,
    frames_after_eos: usize,
    text: String, // as shown under the orb: no tags
}

/// The loaded model and one voice.
pub struct Engine {
    meta: Meta,
    prefill: Plan,
    step: Plan,
    mimi: Plan,
    tok: tokenizers::Tokenizer,
    voice: Voice,
}

impl Engine {
    /// Load the graphs in `dir` and the voice `voice` ("male", "female" or a voice id).
    pub fn load(dir: &Path, voice: &str) -> Result<Self> {
        let t = Instant::now();
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("loading {}: {e}", dir.join("tokenizer.json").display()))?;
        let engine = Self {
            meta: Meta::load(dir).with_context(|| format!("loading {}", dir.join("meta.json").display()))?,
            prefill: load_plan(&dir.join("flow_prefill.onnx"))?,
            step: load_plan(&dir.join("flow_step.onnx"))?,
            mimi: load_plan(&dir.join("mimi_decode.onnx"))?,
            tok,
            voice: load_voice(dir, voice_id(voice))?,
        };
        log::info!("Silencio-2 loaded in {:.1}s (voice {})", t.elapsed().as_secs_f32(), voice_id(voice));
        Ok(engine)
    }

    fn encode(&self, text: &str) -> Result<Vec<i64>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().iter().map(|&i| i as i64).collect())
    }

    /// Text -> chunks, like Silencio2TTS.chunks(): an <emotion> holds until the next one and is put in
    /// front of every chunk; [sound] tags stay in the text. Tags the model doesn't know are dropped
    /// (the text comes from another model, so it can't be trusted to use only these).
    fn chunks(&self, text: &str) -> Result<Vec<Chunk>> {
        let mut out = vec![];
        let mut emotion: Option<&str> = None;
        let mut rest = text;
        loop {
            let (part, next) = match rest.find('<') {
                Some(i) => match rest[i..].find('>') {
                    Some(j) => (&rest[..i], Some((&rest[i + 1..i + j], &rest[i + j + 1..]))),
                    None => (&rest[..i], None), // unclosed: drop the rest
                },
                None => (rest, None),
            };
            let part = clean_sounds(part);
            if !part.trim().is_empty() {
                for sentences in self.pack_sentences(part.trim())? {
                    let text = crate::captions::display_words(&sentences).join(" ");
                    let full = match emotion {
                        Some(e) => format!("<{e}> {sentences}"),
                        None => sentences,
                    };
                    let (prepared, guess) = prepare_text_prompt(&full);
                    out.push(Chunk { tokens: self.encode(&prepared)?, frames_after_eos: guess + 2, text });
                }
            }
            match next {
                Some((tag, r)) => {
                    if let Some(e) = EMOTIONS.iter().find(|e| **e == tag.trim()) {
                        emotion = Some(e);
                    }
                    rest = r;
                }
                None => break,
            }
        }
        Ok(out)
    }

    /// Cut at sentence-final punctuation, then pack sentences into chunks of at most
    /// MAX_TOKENS_PER_CHUNK tokens (a longer sentence is cut at commas, then at words).
    fn pack_sentences(&self, text: &str) -> Result<Vec<String>> {
        let (prepared, _) = prepare_text_prompt(text);
        let mut pieces: Vec<(usize, String)> = vec![];
        for s in split_sentences(&prepared) {
            let n = self.encode(&s)?.len();
            if n <= MAX_TOKENS_PER_CHUNK {
                pieces.push((n, s));
                continue;
            }
            // too long for the prefill graph: split it into word runs that fit
            let mut cur = String::new();
            for w in s.split_whitespace() {
                let candidate = if cur.is_empty() { w.to_string() } else { format!("{cur} {w}") };
                if !cur.is_empty() && self.encode(&candidate)?.len() > MAX_TOKENS_PER_CHUNK {
                    pieces.push((self.encode(&cur)?.len(), std::mem::take(&mut cur)));
                    cur = w.to_string();
                } else {
                    cur = candidate;
                }
            }
            if !cur.is_empty() {
                pieces.push((self.encode(&cur)?.len(), cur));
            }
        }
        let mut chunks = vec![];
        let (mut acc, mut n) = (String::new(), 0);
        for (len, s) in pieces {
            if !acc.is_empty() && n + len > MAX_TOKENS_PER_CHUNK {
                chunks.push(std::mem::take(&mut acc));
                n = 0;
            }
            if !acc.is_empty() {
                acc.push(' ');
            }
            acc.push_str(&s);
            n += len;
        }
        if !acc.is_empty() {
            chunks.push(acc);
        }
        Ok(chunks)
    }

    /// Text to 24 kHz PCM16 with a fixed seed, for tests that need speech.
    #[cfg(test)]
    pub fn synthesize(&self, text: &str, seed: u64) -> Result<Vec<i16>> {
        let mut out = vec![];
        let mut rng = Rng(seed.wrapping_mul(2).wrapping_add(1)); // odd, and distinct per seed
        for c in self.chunks(text)? {
            self.speak(&c, &mut rng, &|| false, &mut |p| {
                out.extend(p.iter().map(|&s| (s.clamp(-1.0, 1.0) * 32767.0) as i16))
            })?;
        }
        Ok(out)
    }

    /// Speak one chunk; every decoded 80 ms block goes to `on_audio`. Returns false if `stop` said
    /// to stop. The flow LM runs on this thread, the Mimi decoder on a second one.
    fn speak(&self, chunk: &Chunk, rng: &mut Rng, stop: &dyn Fn() -> bool, on_audio: &mut dyn FnMut(&[f32])) -> Result<bool> {
        let m = &self.meta;
        let (lat_tx, lat_rx) = std_mpsc::channel::<Vec<f32>>();
        let (pcm_tx, pcm_rx) = std_mpsc::channel::<Result<Vec<f32>>>();
        let mimi = self.mimi.clone();
        let dims = (m.mimi_layers, m.mimi_heads, m.mimi_window, m.mimi_head_dim, m.mimi_frames_per_latent);
        let states = &m.mimi_states;
        std::thread::scope(|scope| -> Result<bool> {
            scope.spawn(move || {
                if let Err(e) = decoder_thread(&mimi, dims, states, lat_rx, &pcm_tx) {
                    let _ = pcm_tx.send(Err(e));
                }
            });
            let mut drain = |block: bool| -> Result<()> {
                loop {
                    let msg = if block { pcm_rx.recv().ok() } else { pcm_rx.try_recv().ok() };
                    match msg {
                        Some(pcm) => on_audio(&pcm?),
                        None => return Ok(()),
                    }
                }
            };

            // a fresh copy of the voice prompt's cache: one [1,H,S,D] tensor per layer for K, then for V
            let shape = [1, m.heads, m.s_max, m.head_dim];
            let mut caches: Vec<Option<TValue>> = Vec::with_capacity(2 * m.layers);
            for src in [&self.voice.k, &self.voice.v] {
                let src = src.to_plain_array_view::<f32>()?;
                for il in 0..m.layers {
                    let mut c = Tensor::zero::<f32>(&shape)?;
                    c.to_plain_array_view_mut::<f32>()?
                        .slice_mut(s![.., .., ..self.voice.n, ..])
                        .assign(&src.slice(s![il, .., .., .., ..]));
                    caches.push(Some(c.into_tvalue()));
                }
            }
            let mut n = self.voice.n;
            let t_tok = chunk.tokens.len();
            // the prefill graph takes a fixed number of tokens: pad, and keep the K/V of the real ones
            // only (attention is causal, so the padding never reaches them)
            if t_tok == 0 || t_tok > m.prefill_tokens {
                bail!("chunk of {t_tok} tokens, the prefill graph takes 1 to {}", m.prefill_tokens);
            }
            let mut padded = chunk.tokens.clone();
            padded.resize(m.prefill_tokens, *chunk.tokens.last().unwrap());
            let mut inputs = tvec![
                Tensor::from_shape(&[1, m.prefill_tokens], &padded)?.into_tvalue(),
                tensor1(&[n as i64]).into_tvalue()
            ];
            inputs.extend(caches.iter().map(|c| c.clone().unwrap()));
            let out = self.prefill.run(inputs)?;
            write_kv(&mut caches, &out[0], &out[1], n, t_tok)?;
            n += t_tok;

            let max_gen = ((t_tok as f64 / m.tokens_per_second + m.gen_seconds_padding) * m.frame_rate).ceil() as usize;
            let std = m.temp.sqrt();
            let mut latent = vec![0f32; 32];
            let mut bos = 1f32;
            let mut eos_step = None;
            let mut stopped = false;
            for step in 0..max_gen {
                if stop() {
                    return Ok(false); // dropping lat_tx ends the decoder
                }
                if n + 1 > m.s_max {
                    break;
                }
                let noise: Vec<f32> = (0..32).map(|_| rng.normal() * std).collect();
                let mut inputs = tvec![
                    Tensor::from_shape(&[1, 32], &latent)?.into_tvalue(),
                    tensor1(&[bos]).into_tvalue(),
                    Tensor::from_shape(&[1, 32], &noise)?.into_tvalue(),
                    tensor1(&[n as i64]).into_tvalue()
                ];
                inputs.extend(caches.iter().map(|c| c.clone().unwrap()));
                let out = self.step.run(inputs)?;
                write_kv(&mut caches, &out[2], &out[3], n, 1)?;
                n += 1;
                let eos = out[1].to_plain_array_view::<f32>()?.iter().next().copied().unwrap_or(f32::MIN) > m.eos_threshold;
                if eos && eos_step.is_none() && step >= m.min_frames_before_eos {
                    eos_step = Some(step);
                }
                if eos_step.is_some_and(|e| step >= e + chunk.frames_after_eos) {
                    stopped = true;
                    break;
                }
                latent = out[0].to_plain_array_view::<f32>()?.iter().copied().collect();
                bos = 0.0;
                lat_tx.send(latent.clone())?;
                drain(false)?;
            }
            if !stopped {
                log::warn!("Silencio-2 missed the end of a sentence; it was cut at the length limit");
            }
            drop(lat_tx);
            drain(true)?;
            Ok(true)
        })
    }
}

/// Keep known [sound] tags, drop other bracketed text.
fn clean_sounds(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while let Some(i) = rest.find('[') {
        out.push_str(&rest[..i]);
        match rest[i..].find(']') {
            Some(j) => {
                let tag = &rest[i + 1..i + j];
                if SOUNDS.contains(&tag.trim()) {
                    out.push_str(&rest[i..=i + j]);
                }
                rest = &rest[i + j + 1..];
            }
            None => {
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

/// Split after sentence-final punctuation followed by whitespace (or the end).
fn split_sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        cur.push(c);
        if ".!?\u{2026}".contains(c) && chars.peek().is_none_or(|n| n.is_whitespace()) && !cur.trim().is_empty() {
            out.push(cur.trim().to_string());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Write the first `len` positions of a call's new K and V ([L,1,H,T,D] each) into the per-layer
/// caches at position `n`, in place (once the plan has returned a cache isn't shared, so
/// `into_tensor` doesn't copy).
fn write_kv(caches: &mut [Option<TValue>], k_new: &TValue, v_new: &TValue, n: usize, len: usize) -> Result<()> {
    let layers = caches.len() / 2;
    for (half, new) in [k_new, v_new].into_iter().enumerate() {
        let new = new.to_plain_array_view::<f32>()?;
        for il in 0..layers {
            let slot = &mut caches[half * layers + il];
            let mut t = slot.take().unwrap().into_tensor();
            t.to_plain_array_view_mut::<f32>()?
                .slice_mut(s![.., .., n..n + len, ..])
                .assign(&new.slice(s![il, .., .., ..len, ..]));
            *slot = Some(t.into_tvalue());
        }
    }
    Ok(())
}

fn decoder_thread(plan: &Plan, (layers, heads, window, hd, fpl): (usize, usize, usize, usize, i64), states: &[Vec<usize>],
                  rx: std_mpsc::Receiver<Vec<f32>>, tx: &std_mpsc::Sender<Result<Vec<f32>>>) -> Result<()> {
    let mut state: TVec<TValue> = tvec![
        Tensor::zero::<f32>(&[layers, 1, heads, window, hd])?.into_tvalue(),
        Tensor::zero::<f32>(&[layers, 1, heads, window, hd])?.into_tvalue(),
        Tensor::from_shape(&[window], &vec![-1i64; window])?.into_tvalue()
    ];
    for s in states {
        state.push(Tensor::zero::<f32>(s)?.into_tvalue());
    }
    let fade = (SAMPLE_RATE / 200) as usize; // fade the first 5 ms in: a fresh decoder state clicks
    let mut j = 0i64;
    while let Ok(lat) = rx.recv() {
        let mut inputs: TVec<TValue> = tvec![Tensor::from_shape(&[1, 1, 32], &lat)?.into_tvalue()];
        inputs.extend(state[..3].iter().cloned());
        inputs.push(tensor1(&[j * fpl]).into_tvalue());
        inputs.extend(state[3..].iter().cloned());
        let mut out = plan.run(inputs)?;
        let mut pcm: Vec<f32> = out.remove(0).to_plain_array_view::<f32>()?.iter().copied().collect();
        if j == 0 {
            for (i, x) in pcm.iter_mut().take(fade).enumerate() {
                *x *= i as f32 / (fade - 1) as f32;
            }
        }
        state = out;
        j += 1;
        if tx.send(Ok(pcm)).is_err() {
            break;
        }
    }
    Ok(())
}

/// prepare_text_prompt from silencio2.core.models.text_chunking, with this model's settings.
/// Returns the text and the frames-after-EOS guess (3 for 4 words or fewer, else 1).
fn prepare_text_prompt(text: &str) -> (String, usize) {
    let t: String = text
        .trim()
        .chars()
        .map(|c| match c {
            '\u{2013}' | '\u{2014}' => ',',
            '\u{2019}' | '\u{2018}' => '\'',
            c => c,
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    // "Hi?, she said" -> "Hi? she said": keep only the sentence mark
    let cs: Vec<char> = t.chars().collect();
    let mut t = String::new();
    let mut i = 0;
    while i < cs.len() {
        t.push(cs[i]);
        if ".!?\u{2026}".contains(cs[i]) {
            let mut k = i + 1;
            while k < cs.len() && cs[k] == ' ' {
                k += 1;
            }
            if k < cs.len() && ",;:".contains(cs[k]) {
                i = k + 1;
                continue;
            }
        }
        i += 1;
    }
    let guess = if t.split_whitespace().count() <= 4 { 3 } else { 1 };
    if let Some(c) = t.chars().next() {
        if !c.is_uppercase() {
            t = c.to_uppercase().collect::<String>() + &t[c.len_utf8()..];
        }
    }
    // _ensure_terminal_punctuation
    let closers = "\"'\u{201d}\u{2019})]\u{bb}";
    let core = t.trim_end_matches(|c: char| closers.contains(c) || c == ' ').to_string();
    let tail = t[core.len()..].trim().to_string();
    let t = match core.chars().last() {
        None => t,
        Some(c) if ".!?\u{2026}".contains(c) => t,
        Some(c) if ",;:-".contains(c) => core.trim_end_matches(|c: char| ",;:- ".contains(c)).to_string() + "." + &tail,
        _ => t + ".",
    };
    (t, guess)
}

// ---------------------------------------------------------------- streaming text -> sentences

/// Collects a reply's streamed text and hands out whole sentences as soon as they're complete.
/// Everything from a `<tool_call>` on is dropped: it's the model's function call, not speech.
/// Silencio-2's tags survive the split: a `[sound]` right after a sentence stays with it, and an
/// `<emotion>` is repeated in front of the following sentences until the next one (each sentence
/// is generated on its own).
#[derive(Default)]
pub struct Sentences {
    buf: String,
    closed: bool,
    emotion: Option<String>,
}

const TOOL_CALL: &str = "<tool_call>";

impl Sentences {
    pub fn push(&mut self, delta: &str) -> Vec<String> {
        if self.closed {
            return vec![];
        }
        self.buf.push_str(delta);
        if let Some(i) = self.buf.find(TOOL_CALL) {
            self.buf.truncate(i);
            self.closed = true;
        }
        // hold back a possible start of "<tool_call>" until it's resolved
        let safe = match self.buf.rfind('<') {
            Some(i) if TOOL_CALL.starts_with(&self.buf[i..]) => i,
            _ => self.buf.len(),
        };
        let text = self.buf[..safe].to_string();
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut out = vec![];
        let mut start = 0;
        let mut k = 0;
        while k < chars.len() {
            let (i, c) = chars[k];
            k += 1;
            if !(".!?\u{2026}".contains(c) || c == '\n') {
                continue;
            }
            // the end is only certain once whitespace, then something other than a [sound], follows
            if !chars.get(k).is_some_and(|&(_, n)| n.is_whitespace()) {
                continue;
            }
            let mut j = k;
            while chars.get(j).is_some_and(|&(_, n)| n.is_whitespace()) {
                j += 1;
            }
            let mut end = i + c.len_utf8();
            match chars.get(j) {
                None => break, // wait for what follows
                Some(&(b, '[')) => match text[b..].find(']') {
                    Some(close) => {
                        end = b + close + 1;
                        while chars.get(k).is_some_and(|&(ci, _)| ci < end) {
                            k += 1;
                        }
                    }
                    None => break,
                },
                Some(_) => {}
            }
            if let Some(s) = self.emit(&text[start..end]) {
                out.push(s);
            }
            start = end;
        }
        self.buf.drain(..start);
        out
    }

    /// Tidy a sentence and carry the emotion over; None if there's nothing to say.
    fn emit(&mut self, s: &str) -> Option<String> {
        let s = s.trim();
        if !s.chars().any(char::is_alphanumeric) {
            return None;
        }
        let starts_with_emotion = s.starts_with('<') && s.find('>').is_some_and(|j| EMOTIONS.contains(&&s[1..j]));
        let out = match (&self.emotion, starts_with_emotion) {
            (Some(e), false) => format!("<{e}> {s}"),
            _ => s.to_string(),
        };
        // the last emotion tag in it holds for what follows
        let mut rest = s;
        while let Some(i) = rest.find('<') {
            let Some(j) = rest[i..].find('>') else { break };
            let tag = &rest[i + 1..i + j];
            if EMOTIONS.contains(&tag) {
                self.emotion = Some(tag.to_string());
            }
            rest = &rest[i + j + 1..];
        }
        Some(out)
    }

    /// The reply is complete: whatever is left.
    pub fn finish(&mut self) -> Option<String> {
        let rest = std::mem::take(&mut self.buf);
        let rest = match rest.find(TOOL_CALL) {
            Some(i) => rest[..i].to_string(),
            None => rest,
        };
        self.closed = false;
        let out = self.emit(&rest);
        self.emotion = None;
        out
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.closed = false;
        self.emotion = None;
    }
}

// ---------------------------------------------------------------- the worker

enum Job {
    Say { text: String, epoch: u64 },
    /// The response's text is complete: report on it once its last sentence has played.
    End { epoch: u64, since: Instant, kind: &'static str },
}

/// A response's speech, reported once all of it is generated.
#[derive(Debug, Clone)]
pub struct Spoken {
    pub kind: &'static str, // the session's response kind, e.g. "reply"
    pub since: Instant, // when the response was requested
    pub first_audio: Option<Instant>,
    pub done: Instant,
    pub audio_s: f32,
}

/// The session's handle on the speaking thread.
pub struct Speech {
    tx: std_mpsc::Sender<Job>,
    epoch: Arc<AtomicU64>,
    queued: Arc<AtomicUsize>, // jobs sent and not finished
}

impl Speech {
    /// Start the worker; it writes into `speaker` and reports finished responses on the channel.
    pub fn start(engine: Arc<Engine>, speaker: Speaker) -> (Self, mpsc::UnboundedReceiver<Spoken>) {
        let (tx, rx) = std_mpsc::channel::<Job>();
        let (ev_tx, ev_rx) = mpsc::unbounded_channel();
        let epoch = Arc::new(AtomicU64::new(0));
        let queued = Arc::new(AtomicUsize::new(0));
        let (ep, q) = (epoch.clone(), queued.clone());
        std::thread::Builder::new()
            .name("tts".into())
            .spawn(move || worker(engine, speaker, rx, ev_tx, ep, q))
            .expect("spawning the TTS thread");
        (Self { tx, epoch, queued }, ev_rx)
    }

    fn send(&self, job: Job) {
        self.queued.fetch_add(1, Ordering::SeqCst);
        if self.tx.send(job).is_err() {
            self.queued.fetch_sub(1, Ordering::SeqCst);
        }
    }

    pub fn say(&self, text: String) {
        self.send(Job::Say { text, epoch: self.epoch.load(Ordering::SeqCst) });
    }

    pub fn end(&self, since: Instant, kind: &'static str) {
        self.send(Job::End { epoch: self.epoch.load(Ordering::SeqCst), since, kind });
    }

    /// Drop everything queued or being spoken (flush the speaker too).
    pub fn cancel(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
    }

    /// Sentences are waiting or being generated.
    pub fn busy(&self) -> bool {
        self.queued.load(Ordering::SeqCst) > 0
    }
}

fn worker(engine: Arc<Engine>, speaker: Speaker, rx: std_mpsc::Receiver<Job>, events: mpsc::UnboundedSender<Spoken>,
          epoch: Arc<AtomicU64>, queued: Arc<AtomicUsize>) {
    let mut rng = Rng::seeded();
    let mut first_audio: Option<Instant> = None;
    let mut samples = 0usize;
    // warm up: the first run of a plan is slower
    if let Ok(chunks) = engine.chunks("Hi.") {
        let _ = engine.speak(&chunks[0], &mut rng, &|| false, &mut |_| {});
    }
    while let Ok(job) = rx.recv() {
        match job {
            Job::Say { text, epoch: e } => {
                let live = || epoch.load(Ordering::SeqCst) == e;
                if live() {
                    let t = Instant::now();
                    let result = engine.chunks(&text).and_then(|chunks| {
                        for c in &chunks {
                            let caption = speaker.caption_sentence(&c.text);
                            let mut write = |pcm: &[f32]| {
                                if !live() {
                                    return;
                                }
                                first_audio.get_or_insert_with(Instant::now);
                                samples += pcm.len();
                                let pcm: Vec<i16> = pcm.iter().map(|x| (x.clamp(-1.0, 1.0) * 32767.0) as i16).collect();
                                speaker.write(&pcm);
                            };
                            if !engine.speak(c, &mut rng, &|| !live(), &mut write)? {
                                // cancelled: a block written just before may have slipped past the session's flush
                                speaker.flush();
                                break;
                            }
                            if let Some(caption) = caption {
                                speaker.caption_ended(caption);
                            }
                        }
                        Ok(())
                    });
                    match result {
                        Ok(()) => log::debug!("tts: {text:?} in {:.2}s", t.elapsed().as_secs_f32()),
                        Err(e) => log::error!("tts: {e:#}"),
                    }
                }
            }
            Job::End { epoch: e, since, kind } => {
                if epoch.load(Ordering::SeqCst) == e {
                    let _ = events.send(Spoken {
                        kind,
                        since,
                        first_audio,
                        done: Instant::now(),
                        audio_s: samples as f32 / SAMPLE_RATE as f32,
                    });
                }
                first_audio = None;
                samples = 0;
            }
        }
        queued.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_stream() {
        let mut s = Sentences::default();
        assert!(s.push("Sure, one").is_empty());
        assert_eq!(s.push(" sec. Let me"), vec!["Sure, one sec."]);
        assert!(s.push(" check.\n").is_empty()); // what follows isn't known yet
        assert_eq!(s.finish().as_deref(), Some("Let me check."));
    }

    #[test]
    fn sentences_tags() {
        let mut s = Sentences::default();
        assert!(s.push("<happy> Great news! [la").is_empty());
        assert_eq!(s.push("ugh] It passed. And"), vec!["<happy> Great news! [laugh]", "<happy> It passed."]);
        assert_eq!(s.push(" <sad> the deploy failed. [sigh] Sorry."), vec!["<happy> And <sad> the deploy failed. [sigh]"]);
        assert_eq!(s.finish().as_deref(), Some("<sad> Sorry."));
    }

    #[test]
    fn sentences_tool_call() {
        let mut s = Sentences::default();
        assert!(s.push("On it. <tool").is_empty());
        assert!(s.push("_call>[look_into(request=\"x. y\")]").is_empty());
        assert_eq!(s.finish().as_deref(), Some("On it."));
        // "<" that isn't a tool call stays
        assert!(s.push("Two < three").is_empty());
        assert_eq!(s.finish().as_deref(), Some("Two < three"));
    }

    #[test]
    fn sentences_decimals() {
        let mut s = Sentences::default();
        assert!(s.push("It's 6.5 degrees").is_empty());
        assert_eq!(s.finish().as_deref(), Some("It's 6.5 degrees"));
    }

    #[test]
    fn tags() {
        assert_eq!(clean_sounds("Ha [laugh] and [link] x"), "Ha [laugh] and  x");
        assert_eq!(voice_id("male"), "7127");
        let (t, g) = prepare_text_prompt("sure thing");
        assert_eq!((t.as_str(), g), ("Sure thing.", 3));
    }

    /// Needs the exported model: SILENCIO_DIR=/path/to/silencio2 cargo test --release -- --ignored
    #[test]
    #[ignore]
    fn speaks() {
        let dir = std::env::var("SILENCIO_DIR").expect("SILENCIO_DIR");
        let engine = Engine::load(Path::new(&dir), "male").unwrap();
        let chunks = engine.chunks("Sure, one sec. Let me check the weather for you.").unwrap();
        assert_eq!(chunks.len(), 1);
        let mut n = 0;
        let done = engine.speak(&chunks[0], &mut Rng(7), &|| false, &mut |p| n += p.len()).unwrap();
        assert!(done);
        assert!(n > SAMPLE_RATE as usize, "only {n} samples");
    }
}
