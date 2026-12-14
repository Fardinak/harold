//! Silencio-2 TTS on tract, from the graphs written by `scripts/export_onnx.py`.
//!
//!   silencio2-tract parity <onnx dir> <parity dump dir>      compare with the PyTorch reference
//!   silencio2-tract say <onnx dir> <voice> <out.wav> <text>  speak one text
//!   silencio2-tract bench <onnx dir> <voice> [reps]          speed, first audio, CPU, RAM
//!
//! Generation runs like the Python package: the flow LM on the calling thread, the Mimi decoder on a
//! second thread, latents handed over a channel, each text chunk starting afresh from the voice prompt.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use tract_onnx::prelude::tract_ndarray::{s, ArrayViewD, IxDyn};
use tract_onnx::prelude::*;

type Plan = std::sync::Arc<TypedRunnableModel>;

const SOUNDS: [&str; 5] = ["laugh", "sigh", "gasp", "cough", "clear_throat"];
const EMOTIONS: [&str; 6] = ["happy", "sad", "angry", "fear", "surprised", "whisper"];
const MAX_TOKENS_PER_CHUNK: usize = 48; // as silencio2.tts: the generator's 50, minus the emotion tag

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
        let u = |v: &Value| v.as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("bad meta"));
        let f = |v: &Value| v.as_f64().ok_or_else(|| anyhow!("bad meta"));
        let m = &v["mimi"];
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
            mimi_states: m["states"]
                .as_array()
                .ok_or_else(|| anyhow!("bad meta"))?
                .iter()
                .map(|s| s.as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect())
                .collect(),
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

/// Flow LM K/V after the voice prompt: [L,1,H,n,D] each, read from the safetensors file.
struct Voice {
    k: Tensor,
    v: Tensor,
    n: usize,
}

fn load_voice(dir: &Path, id: &str) -> Result<Voice> {
    let bytes = std::fs::read(dir.join("voices").join(format!("{id}.safetensors")))?;
    let hlen = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + hlen])?;
    let data = &bytes[8 + hlen..];
    let get = |name: &str| -> Result<Tensor> {
        let h = &header[name];
        if h["dtype"] != "F32" {
            bail!("{name}: expected F32");
        }
        let shape: Vec<usize> = h["shape"].as_array().unwrap().iter().map(|d| d.as_u64().unwrap() as usize).collect();
        let off = h["data_offsets"].as_array().unwrap();
        let (a, b) = (off[0].as_u64().unwrap() as usize, off[1].as_u64().unwrap() as usize);
        let floats: Vec<f32> = data[a..b].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        Ok(Tensor::from_shape(&shape, &floats)?)
    };
    let k = get("k")?;
    let v = get("v")?;
    let n = k.shape()[3];
    Ok(Voice { k, v, n })
}

/// xorshift64* + Box-Muller: reproducible Gaussian noise without extra crates.
struct Rng(u64);
impl Rng {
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

/// Where noise comes from: a seeded generator, or rows dumped by the Python reference (parity mode).
enum Noise {
    Rng(Rng),
    Rows(Vec<f32>, usize),
}
impl Noise {
    fn row(&mut self, step: usize) -> Vec<f32> {
        match self {
            Noise::Rng(r) => (0..32).map(|_| r.normal()).collect(),
            Noise::Rows(rows, off) => rows[(step + *off) * 32..(step + *off + 1) * 32].to_vec(),
        }
    }
}

struct Tts {
    meta: Meta,
    prefill: Plan,
    step: Plan,
    mimi: Plan, // loaded once: loading it per call cost ~300 ms of first-audio latency
    tok: tokenizers::Tokenizer,
}

struct Chunk {
    tokens: Vec<i64>,
    frames_after_eos: usize,
}

#[derive(Default, Debug)]
struct Stats {
    frames: usize,
    samples: usize,
    first_audio: Option<Duration>,
    eos_missed: usize,
    gen_time: Duration,
}

impl Tts {
    fn load(dir: &Path) -> Result<Self> {
        let tok = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("{e}"))?;
        Ok(Self {
            meta: Meta::load(dir)?,
            prefill: load_plan(&dir.join("flow_prefill.onnx"))?,
            step: load_plan(&dir.join("flow_step.onnx"))?,
            mimi: load_plan(&dir.join("mimi_decode.onnx"))?,
            tok,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<i64>> {
        Ok(self.tok.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().iter().map(|&i| i as i64).collect())
    }

    /// Text -> chunks, like Silencio2TTS.chunks() then generate_audio_stream(): an <emotion> holds until the
    /// next one and is put in front of every chunk; sound tags stay in the text.
    fn chunks(&self, text: &str) -> Result<Vec<Chunk>> {
        let mut out = vec![];
        let mut emotion: Option<String> = None;
        let mut rest = text;
        loop {
            let (part, next) = match rest.find('<') {
                Some(i) => {
                    let j = rest[i..].find('>').ok_or_else(|| anyhow!("unclosed <"))? + i;
                    (&rest[..i], Some((&rest[i + 1..j], &rest[j + 1..])))
                }
                None => (rest, None),
            };
            if !part.trim().is_empty() {
                for sentence_chunk in self.split_sentences(part.trim())? {
                    let full = match &emotion {
                        Some(e) => format!("<{e}> {sentence_chunk}"),
                        None => sentence_chunk.clone(),
                    };
                    let (prepared, guess) = prepare_text_prompt(&full);
                    out.push(Chunk { tokens: self.encode(&prepared)?, frames_after_eos: guess + 2 });
                }
            }
            match next {
                Some((tag, r)) => {
                    if !EMOTIONS.contains(&tag) {
                        bail!("unknown emotion <{tag}>");
                    }
                    emotion = Some(tag.to_string());
                    rest = r;
                }
                None => break,
            }
        }
        for t in text.split('[').skip(1) {
            let tag = t.split(']').next().unwrap_or("");
            if !SOUNDS.contains(&tag) {
                bail!("unknown sound [{tag}]");
            }
        }
        if out.is_empty() {
            bail!("no text to speak");
        }
        Ok(out)
    }

    /// split_into_best_sentences: cut at sentence-final punctuation, then pack sentences into chunks of at most
    /// MAX_TOKENS_PER_CHUNK tokens (decimal points and the comma fallback for very long sentences are left out).
    fn split_sentences(&self, text: &str) -> Result<Vec<String>> {
        let (prepared, _) = prepare_text_prompt(text);
        let mut sentences: Vec<(usize, String)> = vec![];
        let mut cur = String::new();
        let chars: Vec<char> = prepared.trim().chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            cur.push(c);
            let end = ".!?\u{2026}".contains(c) && chars.get(i + 1).map_or(true, |n| n.is_whitespace());
            if end {
                sentences.push((self.encode(cur.trim())?.len(), cur.trim().to_string()));
                cur.clear();
            }
        }
        if !cur.trim().is_empty() {
            sentences.push((self.encode(cur.trim())?.len(), cur.trim().to_string()));
        }
        let mut chunks = vec![];
        let (mut acc, mut n) = (String::new(), 0);
        for (len, s) in sentences {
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

    /// Speak `chunks`; every decoded 80 ms block goes to `on_audio` as soon as it is ready.
    fn generate(&self, voice: &Voice, chunks: &[Chunk], noise: &mut Noise, mut on_audio: impl FnMut(&[f32]))
        -> Result<Stats> {
        let m = &self.meta;
        let t0 = Instant::now();
        let mut stats = Stats::default();
        let (lat_tx, lat_rx) = mpsc::channel::<Option<Vec<f32>>>(); // None = end of a chunk
        let (pcm_tx, pcm_rx) = mpsc::channel::<Result<Vec<f32>>>();
        let mimi = self.mimi.clone();
        let mm = (m.mimi_layers, m.mimi_heads, m.mimi_window, m.mimi_head_dim, m.mimi_frames_per_latent);
        let states = m.mimi_states.clone();
        std::thread::scope(|scope| -> Result<()> {
            scope.spawn(move || {
                if let Err(e) = decoder_thread(&mimi, mm, &states, lat_rx, &pcm_tx) {
                    let _ = pcm_tx.send(Err(e));
                }
            });
            let mut drain = |stats: &mut Stats, block: bool| -> Result<bool> {
                loop {
                    let msg = if block { pcm_rx.recv().ok() } else { pcm_rx.try_recv().ok() };
                    match msg {
                        Some(pcm) => {
                            let pcm = pcm?;
                            if pcm.is_empty() {
                                return Ok(true); // the decoder finished a chunk
                            }
                            stats.first_audio.get_or_insert(t0.elapsed());
                            stats.samples += pcm.len();
                            on_audio(&pcm);
                        }
                        None => return Ok(false),
                    }
                }
            };
            for chunk in chunks {
                // a fresh copy of the voice prompt's cache for every chunk (copy_state=True in Python)
                // one [1,H,S,D] tensor per layer for K, then for V: the graphs take k0..k7, v0..v7
                let shape = [1, m.heads, m.s_max, m.head_dim];
                let mut caches: Vec<Option<TValue>> = Vec::with_capacity(2 * m.layers);
                for src in [&voice.k, &voice.v] {
                    let src = src.to_plain_array_view::<f32>()?;
                    for il in 0..m.layers {
                        let mut c = Tensor::zero::<f32>(&shape)?;
                        c.to_plain_array_view_mut::<f32>()?.slice_mut(s![.., .., ..voice.n, ..]).assign(&src.slice(s![il, .., .., .., ..]));
                        caches.push(Some(c.into_tvalue()));
                    }
                }
                let mut n = voice.n;
                let t_tok = chunk.tokens.len();
                let trace = std::env::var_os("SILENCIO_TRACE").is_some();
                let tp = Instant::now();
                if trace {
                    eprintln!("  cache copy done at {:?}", t0.elapsed());
                }
                // the prefill graph takes a fixed number of tokens: pad, and keep the K/V of the real ones only
                // (attention is causal, so the padding never reaches them)
                if t_tok > m.prefill_tokens {
                    bail!("chunk of {t_tok} tokens, the prefill graph takes at most {}", m.prefill_tokens);
                }
                let mut padded = chunk.tokens.clone();
                padded.resize(m.prefill_tokens, *chunk.tokens.last().unwrap());
                let toks = Tensor::from_shape(&[1, m.prefill_tokens], &padded)?;
                let mut inputs = tvec![toks.into_tvalue(), tensor1(&[n as i64]).into_tvalue()];
                inputs.extend(caches.iter().map(|c| c.clone().unwrap()));
                let out = self.prefill.run(inputs)?;
                write_kv(&mut caches, &out[0], &out[1], n, t_tok)?;
                n += t_tok;
                if trace {
                    eprintln!("  prefill of {t_tok} tokens took {:?}", tp.elapsed());
                }
                let _ = noise.row(0); // the prefill's own (discarded) sample draws noise in Python too
                let max_gen = ((t_tok as f64 / m.tokens_per_second + m.gen_seconds_padding) * m.frame_rate).ceil() as usize;
                let std = m.temp.sqrt();
                let mut latent = vec![0f32; 32];
                let mut bos = 1f32;
                let mut eos_step = None;
                let mut stopped = false;
                for step in 0..max_gen {
                    if n + 1 > m.s_max {
                        bail!("flow LM cache full ({} positions)", m.s_max);
                    }
                    let nz: Vec<f32> = noise.row(step + 1).iter().map(|x| x * std).collect();
                    let mut inputs = tvec![
                        Tensor::from_shape(&[1, 32], &latent)?.into_tvalue(),
                        tensor1(&[bos]).into_tvalue(),
                        Tensor::from_shape(&[1, 32], &nz)?.into_tvalue(),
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
                    if let Some(e) = eos_step {
                        if step >= e + chunk.frames_after_eos {
                            stopped = true;
                            break;
                        }
                    }
                    latent = out[0].to_plain_array_view::<f32>()?.iter().copied().collect();
                    bos = 0.0;
                    if trace && step < 3 {
                        eprintln!("  step {step} latent sent at {:?}", t0.elapsed());
                    }
                    lat_tx.send(Some(latent.clone()))?;
                    stats.frames += 1;
                    drain(&mut stats, false)?;
                }
                if !stopped {
                    stats.eos_missed += 1;
                }
                lat_tx.send(None)?;
                while !drain(&mut stats, true)? {}
            }
            drop(lat_tx);
            Ok(())
        })?;
        stats.gen_time = t0.elapsed();
        Ok(stats)
    }
}

/// Write the first `len` positions of a call's new K and V ([L,1,H,T,D] each) into the per-layer caches at
/// position `n`, in place (a cache is not shared once the plan has returned, so `into_tensor` does not copy).
fn write_kv(caches: &mut [Option<TValue>], k_new: &TValue, v_new: &TValue, n: usize, len: usize) -> Result<()> {
    let layers = caches.len() / 2;
    for (half, new) in [k_new, v_new].into_iter().enumerate() {
        let new = new.to_plain_array_view::<f32>()?;
        for il in 0..layers {
            let slot = &mut caches[half * layers + il];
            let mut t = slot.take().unwrap().into_tensor();
            t.to_plain_array_view_mut::<f32>()?.slice_mut(s![.., .., n..n + len, ..]).assign(&new.slice(s![il, .., .., ..len, ..]));
            *slot = Some(t.into_tvalue());
        }
    }
    Ok(())
}

fn decoder_thread(plan: &Plan, (layers, heads, window, hd, fpl): (usize, usize, usize, usize, i64), states: &[Vec<usize>],
                  rx: mpsc::Receiver<Option<Vec<f32>>>, tx: &mpsc::Sender<Result<Vec<f32>>>) -> Result<()> {
    let fresh = || -> Result<TVec<TValue>> {
        let mut st: TVec<TValue> = tvec![
            Tensor::zero::<f32>(&[layers, 1, heads, window, hd])?.into_tvalue(),
            Tensor::zero::<f32>(&[layers, 1, heads, window, hd])?.into_tvalue(),
            Tensor::from_shape(&[window], &vec![-1i64; window])?.into_tvalue()
        ];
        for s in states {
            st.push(Tensor::zero::<f32>(s)?.into_tvalue());
        }
        Ok(st)
    };
    let mut state = fresh()?;
    let mut j = 0i64;
    let fade = 24000 / 200; // Python fades the first 5 ms of every chunk in (fresh decoder state click)
    while let Ok(msg) = rx.recv() {
        let Some(lat) = msg else {
            // end of a chunk: the next one starts from a fresh decoder state
            state = fresh()?;
            j = 0;
            tx.send(Ok(vec![]))?;
            continue;
        };
        let mut inputs: TVec<TValue> = tvec![Tensor::from_shape(&[1, 1, 32], &lat)?.into_tvalue()];
        inputs.push(state[0].clone());
        inputs.push(state[1].clone());
        inputs.push(state[2].clone());
        inputs.push(tensor1(&[j * fpl]).into_tvalue());
        inputs.extend(state[3..].iter().cloned());
        let td = Instant::now();
        let mut out = plan.run(inputs)?;
        if j < 3 && std::env::var_os("SILENCIO_TRACE").is_some() {
            eprintln!("  decode {j} took {:?}", td.elapsed());
        }
        let mut pcm: Vec<f32> = out.remove(0).to_plain_array_view::<f32>()?.iter().copied().collect();
        if j == 0 {
            for (i, x) in pcm.iter_mut().take(fade).enumerate() {
                *x *= i as f32 / (fade - 1) as f32;
            }
        }
        state = out;
        j += 1;
        tx.send(Ok(pcm))?;
    }
    Ok(())
}

/// prepare_text_prompt from silencio2.core.models.text_chunking, with this model's settings.
fn prepare_text_prompt(text: &str) -> (String, usize) {
    let mut t: String = text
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
    let mut fixed = String::new();
    let cs: Vec<char> = t.chars().collect();
    let mut i = 0;
    while i < cs.len() {
        fixed.push(cs[i]);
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
    t = fixed;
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
    let last = core.chars().last();
    let t = match last {
        None => t,
        Some(c) if ".!?\u{2026}".contains(c) => t,
        Some(c) if ",;:-\u{2013}\u{2014}".contains(c) => {
            core.trim_end_matches(|c: char| ",;:-\u{2013}\u{2014} ".contains(c)).to_string() + "." + &tail
        }
        _ => t + ".",
    };
    (t, guess)
}

fn write_wav(path: &Path, pcm: &[f32], rate: u32) -> Result<()> {
    let mut b = Vec::with_capacity(44 + pcm.len() * 2);
    let data_len = (pcm.len() * 2) as u32;
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for x in pcm {
        b.extend_from_slice(&((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, b)?;
    Ok(())
}

/// (user+system CPU seconds of this process, peak RSS MB, current RSS MB)
fn proc_usage() -> (f64, f64, f64) {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let after = stat.rsplit(')').next().unwrap_or("");
    let f: Vec<&str> = after.split_whitespace().collect();
    let ticks = f.get(11).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0)
        + f.get(12).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |key: &str| {
        status.lines().find(|l| l.starts_with(key)).and_then(|l| l.split_whitespace().nth(1)).and_then(|x| x.parse::<f64>().ok())
            .unwrap_or(0.0) / 1024.0
    };
    (ticks / 100.0, kb("VmHWM:"), kb("VmRSS:"))
}

fn npy_read(path: &Path) -> Result<(Vec<usize>, Vec<u8>, String)> {
    let b = std::fs::read(path)?;
    let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
    let header = std::str::from_utf8(&b[10..10 + hlen])?;
    let descr = header.split("'descr': '").nth(1).and_then(|s| s.split('\'').next()).unwrap_or("").to_string();
    let shape_s = header.split("'shape': (").nth(1).and_then(|s| s.split(')').next()).unwrap_or("");
    let shape = shape_s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    Ok((shape, b[10 + hlen..].to_vec(), descr))
}

fn npy_f32(path: &Path) -> Result<Vec<f32>> {
    let (_, d, descr) = npy_read(path)?;
    if descr != "<f4" {
        bail!("{}: {descr}", path.display());
    }
    Ok(d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn npy_i64(path: &Path) -> Result<Vec<i64>> {
    let (_, d, descr) = npy_read(path)?;
    if descr != "<i8" {
        bail!("{}: {descr}", path.display());
    }
    Ok(d.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
}

fn parity(tts: &Tts, onnx: &Path, dump: &Path) -> Result<()> {
    for case in 0.. {
        let meta_path = dump.join(format!("case{case}.json"));
        if !meta_path.exists() {
            break;
        }
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(&meta_path)?)?;
        let voice = load_voice(onnx, meta["voice"].as_str().unwrap())?;
        let tokens = npy_i64(&dump.join(format!("case{case}_tokens.npy")))?;
        let my_tokens = tts.encode(meta["prepared"].as_str().unwrap())?;
        let noise = npy_f32(&dump.join(format!("case{case}_noise.npy")))?;
        let ref_audio = npy_f32(&dump.join(format!("case{case}_audio.npy")))?;
        let ref_lat = npy_f32(&dump.join(format!("case{case}_latents.npy")))?;
        let chunk = Chunk { tokens: tokens.clone(), frames_after_eos: meta["frames_after_eos"].as_u64().unwrap() as usize };
        let mut audio = vec![];
        let st = tts.generate(&voice, &[chunk], &mut Noise::Rows(noise, 0), |p| audio.extend_from_slice(p))?;
        let n = audio.len().min(ref_audio.len());
        let diff = audio[..n].iter().zip(&ref_audio[..n]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let first_frames = 20.min(st.frames) * 1920;
        let diff20 = audio[..first_frames].iter().zip(&ref_audio[..first_frames]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("case {case}: voice {} tokenizer {} | frames tract {} ref {} | audio max diff {diff:.5} (first 20 frames {diff20:.6}), ref peak {:.3}",
                 meta["voice"], if my_tokens == tokens { "identical" } else { "DIFFERENT" }, st.frames, ref_lat.len() / 32,
                 ref_audio.iter().fold(0f32, |m, x| m.max(x.abs())));
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("");
    let dir = PathBuf::from(args.get(2).ok_or_else(|| anyhow!("usage: see main.rs"))?);
    let (cpu0, _, rss0) = proc_usage();
    let t_load = Instant::now();
    let tts = Tts::load(&dir)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let (_, _, rss_loaded) = proc_usage();
    match cmd {
        "parity" => parity(&tts, &dir, Path::new(&args[3]))?,
        "say" => {
            let voice = load_voice(&dir, &args[3])?;
            let text = args[5..].join(" ");
            let chunks = tts.chunks(&text)?;
            let mut pcm = vec![];
            let st = tts.generate(&voice, &chunks, &mut Noise::Rng(Rng(7)), |p| pcm.extend_from_slice(p))?;
            write_wav(Path::new(&args[4]), &pcm, 24000)?;
            eprintln!("{} chunks, {:.2} s audio in {:.2} s, first audio {:?}, eos missed {}", chunks.len(),
                      pcm.len() as f64 / 24000.0, st.gen_time.as_secs_f64(), st.first_audio, st.eos_missed);
        }
        "bench" => {
            let voice = load_voice(&dir, &args[3])?;
            let reps: usize = args.get(4).map(|x| x.parse()).transpose()?.unwrap_or(3);
            let texts = [
                ("short", "Sure, give me a moment."),
                ("medium", "I looked into it. The weather in Berlin tomorrow is cloudy, with a high of six degrees."),
                ("long", "Here's what I found. The package was shipped on Monday and it's currently in Frankfurt. The carrier says it should arrive on Thursday afternoon, but they've had some delays this week, so Friday is possible too. I'll keep an eye on it if you like."),
                ("tagged", "<happy> Good news, the build passed! [laugh] <sad> Sadly, the deploy still failed. [sigh]"),
            ];
            let warm = tts.chunks("Warm up.")?;
            tts.generate(&voice, &warm, &mut Noise::Rng(Rng(1)), |_| {})?;
            let mut rows = vec![];
            for (name, text) in texts {
                let chunks = tts.chunks(text)?;
                for rep in 0..reps {
                    let (c0, _, _) = proc_usage();
                    let st = tts.generate(&voice, &chunks, &mut Noise::Rng(Rng(rep as u64 + 1)), |_| {})?;
                    let (c1, _, _) = proc_usage();
                    let audio = st.samples as f64 / 24000.0;
                    let wall = st.gen_time.as_secs_f64();
                    let row = serde_json::json!({"text": name, "rep": rep, "chunks": chunks.len(), "audio_s": audio,
                        "wall_s": wall, "x_realtime": audio / wall, "first_audio_ms": st.first_audio.map(|d| d.as_secs_f64() * 1000.0),
                        "cpu_s": c1 - c0, "avg_cores": (c1 - c0) / wall, "eos_missed": st.eos_missed});
                    println!("{row}");
                    rows.push(row);
                }
            }
            let (cpu1, peak, rss) = proc_usage();
            println!("{}", serde_json::json!({"summary": true, "voice": args[3], "load_s": load_s, "rss_start_mb": rss0,
                "rss_after_load_mb": rss_loaded, "rss_end_mb": rss, "peak_rss_mb": peak, "total_cpu_s": cpu1 - cpu0}));
        }
        _ => bail!("unknown command {cmd:?}"),
    }
    Ok(())
}

#[allow(dead_code)]
fn view_shape(a: &ArrayViewD<f32>) -> IxDyn {
    a.raw_dim()
}
