# Silencio-2 on Harold's CPU

An evaluation of [Silencio-2](https://huggingface.co/BlueRoseLabs/Silencio-2) (BlueRose Labs, a Pocket TTS fine-tune with emotion and sound tags) as Harold's TTS. Measured 2026-12-14 on the i5-1038NG7 (4 cores / 8 threads, 16 GB). The LFM3 `llama-server` was loaded but idle, and the system load was about 1.4.

## Verdict

- **Speed: more than enough.** About 6–7× faster than real time, with the first audio in about 50 ms, even on one thread.
- **Memory: about 0.9 GB peak**, almost all of it PyTorch.
- **Male voices: yes.** Judging by pitch, 4 of the 8 bundled voices are likely male.
- **Tags work, with one bug to avoid** (see "Runaway takes").
- **It does not run in Harold's current stack as is.** A Python sidecar or a llama.cpp patch would do it.
- **The ONNX path works.** The model is exported as stateless graphs and run by tract in Rust, the same engine Harold already uses for Silero. Its output matches PyTorch's and it needs no Python at run time, at about 0.23 GB peak RAM (against 0.9 GB) and 5.4–6.2× real time (against 6.6–7.0×). See "ONNX + tract (Rust)".

## Setup

```sh
cd eval/silencio2
git clone --depth 1 https://huggingface.co/BlueRoseLabs/Silencio-2 vendor   # no git-lfs here, so fetch the LFS files:
B=https://huggingface.co/BlueRoseLabs/Silencio-2/resolve/main
for f in model.safetensors tokenizer.model voices/{260,1320,2094,3575,5639,6930,7127,7729}.wav; do curl -sSL -o vendor/$f $B/$f; done
uv sync                                     # CPU-only torch 2.15 from the pytorch-cpu index
uv run python -I scripts/bench.py --threads 1 --out out/bench-fp32-t1.json
uv run python -I scripts/summarize.py
uv run python -I scripts/samples.py         # out/samples/*.wav, out/voices.json
uv run python -I scripts/eos_probe.py       # runaway-take probe
```

`model.safetensors` sha256: `c287646193537d3ca9c1fa536c0edf06b0b14bd0a5f8582caeb460a30f58fdc4` (matches the LFS pointer).

## Speed, CPU and RAM

Each configuration ran in its own process. The texts are a short line (1.7 s of audio), a medium one (about 6 s), a long one (about 13 s) and a tagged one (about 7 s), each 3 times after a warm-up. Raw runs are in `out/bench-*.json`.

| config | load s | RAM after load MB | peak RAM MB | × real time (short / long) | first audio ms (median / max) | avg cores | peak CPU % |
|---|---|---|---|---|---|---|---|
| fp32-t1 | 3.2 | 499 | 911 | 7.0 (6.7 / 7.0) | 47 / 56 | 1.73 | 190 |
| fp32-t2 | 3.3 | 499 | 911 | 6.5 (6.4 / 6.6) | 47 / 67 | 3.65 | 389 |
| fp32-t4 | 8.7* | 516 | 926 | 6.2 (6.1 / 6.5) | 56 / 69 | 3.17 | 468 |
| int8-t1 | 3.5 | 515 | 925 | 7.2 (7.2 / 7.5) | 44 / 51 | 1.67 | 190 |
| int8-t2 | 3.6 | 516 | 926 | 6.5 (6.3 / 6.9) | 45 / 60 | 3.59 | 389 |
| int8-t4 | 3.4 | 514 | 923 | 5.9 (5.9 / 5.9) | 54 / 93 | 2.84 | 419 |

\* first run, with a cold disk cache.

- **Use 1 thread.** More threads only add CPU use. The model works frame by frame on small matrices, so it is limited by latency, not by arithmetic.
- **"1 thread" still uses about 1.7 cores.** The package runs the generator and the Mimi audio decoder in two threads (`tts_model.py`), so set aside about 2 cores for TTS while Harold speaks.
- **int8 (`quantize=True`) gains nothing** in speed or RAM.
- **RAM:** importing PyTorch costs about 400 MB, the model about 100 MB, and caching a voice about 70 MB. Generating peaks at about 0.9 GB.
- **First audio:** about 50 ms after the call, once a voice is cached. Caching a new voice from its clip takes about 0.9 s, once.
- **Not measured:** contention with LFM3, Parakeet or Claude streaming running at the same time.

## Selected voices

Chosen by ear on 2026-12-14:

| gender | voice |
|---|---|
| **male** | **7127** |
| **female** | **3575** |

`scripts/samples_selected.py` writes more samples of both to `out/selected/<gender>_<voice>/`. It covers 8 everyday Harold lines (one take each) and 9 tagged lines (3 seeds each), 70 files in all, with no runaways. `out/selected/index.json` lists the texts.

## Voices

There are 8 bundled voices, and the card gives no genders. The table shows the median pitch of each reference clip and of a generated line (`out/voices.json`). The male/female call is a guess from pitch (adult male speech is typically about 85–155 Hz, female about 165–255 Hz), **not from listening**.

| voice | ref clip Hz | generated Hz | likely |
|---|---|---|---|
| 7729 | 93 | 129 | male (deepest) |
| 1320 | 119 | 136 | male |
| 7127 | 129 | 156 | male |
| 5639 | 134 | 156 | male |
| 260 | 172 | 194 | female (the default) |
| 6930 | 190 | 212 | female |
| 3575 | 195 | 211 | female |
| 2094 | 200 | 210 | female |

Generated speech is 10–35 Hz higher than its reference clip for every voice. Voice cloning from a short clip also works (`voice="clip.wav"`), so Harold could use any voice you have permission to use.

## Samples (`out/samples/`, seed 7, fp32)

- `voice_<id>.wav`: "Hi, I'm Harold. I looked into it: the weather in Berlin tomorrow is cloudy, with a high of six degrees. Not great, but it won't rain. [sigh]"
- `voice_<id>_tagged.wav`: "<happy> Good news, the build passed! [laugh] <sad> Sadly, the deploy still failed."
- `tags_<id>_sound_*.wav` and `tags_<id>_emotion_*.wav`: every tag, plus `emotion_none` for comparison, on the deepest voice (7729) and the highest (6930).
- `out/runaway/voice_5639_sigh_mid_sentence.wav`: an example of the bug below.

## Runaway takes (a sound tag followed by more text)

When a sound tag is followed by more text in the same chunk, the model often misses its end-of-speech point. It then pads to the length cap with near-silence, logging `Maximum generation length reached without EOS`. In the first sample run, 5 of 8 voices padded a 12 s line to 18 s.

`scripts/eos_probe.py` shows how many of 4 seeds ran away, per voice:

| text | 1320 | 260 | 5639 | 7127 |
|---|---|---|---|---|
| full line, `… six degrees. [sigh] Not great, but it won't rain.` | 3 | 1 | 4 | 4 |
| same line without the tag | 0 | 0 | 0 | 0 |
| `[sigh] Not great, but it won't rain.` | 1 | 3 | 2 | 1 |
| `Not great, but it won't rain. [sigh]` | 0 | 0 | 0 | 0 |
| `Hi, I'm Harold.` / the weather sentence alone | 0 | 0 | 0 | 0 |

After moving the tag to the end of the sentence, the whole sample set (16 voice lines and 24 tag lines) had no runaways. A tag followed by an emotion switch (`! [laugh] <sad> …`) was also fine, because the emotion starts a new chunk.

- **Mitigation:** tell Claude to put sound tags only at the end of a sentence. Also have Harold send one sentence per call and cut a call off after a long stretch of silence (about 1 s), as a safety net.
- **Not tested:** whether short opening tags such as `[gasp] You found it?` are safe in general. They were fine in the showcase, but that was one seed.

## Running it in Harold

Harold is now a Rust app: cpal audio, tract-onnx for Silero, and `llama-server` for the model. Silencio-2 ships as PyTorch code only.

1. **llama.cpp: no, not without a patch.** The installed `llama-cpp` 1.1.1 (build 12977, commit 1579b02545) supports Pocket TTS (`llama-tts`, and `/tts` and `/v1/audio/speech` in `llama-server`). Its converter (`conversion/pockettts.py`) turns Silencio-2 into `silencio2.gguf` (29 MB) and `mmproj-silencio2.gguf` (27 MB) without errors. Loading them fails, though: `mtmd_init_from_file: unable to find tensor a.gen.flow.time.0.freqs`. The reason:
   - llama.cpp implements only Pocket TTS's original LSD flow head, which takes two time inputs and computes `x + v(x, s, t)` (`tools/mtmd/models/pockettts-gen.cpp`).
   - Silencio-2 uses the "drifting" head (`config.yaml: flow.type: drifting`), which has no time inputs and outputs `v(x)` directly (`silencio2/core/models/flow_lm.py`).
   - A fix would be small: the converter writes the flow type, and the generator skips the time embedding and returns `v` when the type is drifting. It needs a llama.cpp source build, though, and nobody has done it upstream.
   - The tag tokens become CONTROL tokens in the GGUF. Whether llama.cpp's TTS path tokenizes `<happy>` and `[sigh]` as those tokens is untested.
2. **Python sidecar: works today.** A small local HTTP or stdin server around `Silencio2TTS.stream()` would stream 24 kHz float chunks that Harold plays through cpal. It costs a Python + PyTorch runtime (about 0.9 GB RAM, 1.1 GB for this venv) next to the Rust app.
3. **ONNX through tract (already a dependency): works.** See the next section.

## ONNX + tract (Rust)

```sh
uv run python -I scripts/export_onnx.py          # onnx/: 3 graphs, voices/<id>.safetensors, meta.json
uv run python -I scripts/export_tokenizer.py     # onnx/tokenizer.json, checked against SentencePiece
uv run python -I scripts/parity_onnx.py --dump onnx/parity   # onnxruntime vs PyTorch, same noise
cd rs && cargo build --release && cd ..
rs/target/release/silencio2-tract parity onnx onnx/parity    # tract vs PyTorch
rs/target/release/silencio2-tract say onnx 7127 out.wav "<happy> It works! [laugh]"
rs/target/release/silencio2-tract bench onnx 7127 3 > out/tract-bench-7127.jsonl
uv run python -I scripts/summarize_tract.py
```

### The graphs

The PyTorch code keeps its streaming state in dicts that it writes in place, with Python ints as cache offsets, so it can't be exported directly. `scripts/export_onnx.py` wraps the same weights in stateless modules, where every piece of state is an input and its update is an output:

| graph | inputs → outputs | size |
|---|---|---|
| `flow_prefill.onnx` | 64 tokens (padded), `n_past`, a K and V cache per layer (`k0..k7`, `v0..v7`, `[1,8,640,64]`) → new K/V | 53 MB |
| `flow_step.onnx` | previous latent, BOS flag, noise, `n_past`, the caches → next latent, EOS logit, new K/V | 52 MB |
| `mimi_decode.onnx` | 1 latent, the decoder's attention window (50 frames) and 9 conv states → 1920 samples (80 ms), new states | 11 MB |

- **The caller owns the flow LM cache.** It writes the returned K/V in place at `n_past`. The cache holds 640 positions: the voice prompt (220 for 7127, 100 for 3575), up to 64 text tokens, and the generated frames.
- **Voices are precomputed.** `voices/<id>.safetensors` holds the flow LM's K/V after the voice prompt (`get_state_for_audio_prompt`). Rust needs no Mimi encoder for the bundled voices. Cloning a new voice would mean exporting the encoder too, or computing the cache once in Python.
- **The "drifting" head is part of `flow_step`** (`flow_net(z, noise)`, one pass). This is the piece llama.cpp lacks.
- **Text handling is ported to Rust:** emotion tags, sentence chunking at 48 tokens, `prepare_text_prompt`, end-of-speech handling, and the 5 ms fade-in at each chunk start. The decimal-point and comma fallbacks of the Python chunker are left out.
- **Tokenizer:** `tokenizer.json`, converted from `tokenizer.model`. It gives identical IDs on 523 of 525 test strings. The 2 differences are strings that start with spaces, which `prepare_text_prompt` always strips.

### Parity (same tokens, same noise rows as PyTorch)

| case | frames tract / PyTorch | max audio diff, first 20 frames | max audio diff, whole take |
|---|---|---|---|
| 7127, `<happy> Good news, the build passed on the first try! [laugh]` | 38 / 38 | 0.0007 | 0.0007 |
| 3575, `I looked into it. Tomorrow in Berlin it's cloudy, …` | 62 / 62 | 0.00005 | 0.36 |

The second case drifts slowly, from about 1e-5 per frame early to visible differences late in the take, with no jump at any frame. That is float rounding amplified by the autoregressive sampler. onnxruntime drifts the same way, so the export is correct. Both runtimes stop at the same frame as PyTorch.

### Speed, CPU and RAM (`rs/target/release/silencio2-tract bench`)

The other T3 sessions' lint and typecheck jobs kept the load at 3–7 during these runs, so treat the numbers as lower bounds.

| run | load avg | × real time | first audio | avg cores | peak RAM |
|---|---|---|---|---|---|
| tract, stacked cache, dynamic prefill | ~3 | 5.8–5.9 | 59–61 ms | 1.47 | 245 MB |
| tract, per-layer cache, 64-token prefill (final) | ~5 | 5.4–6.2 | 75–84 ms | 1.54 | 218–231 MB |
| tract, final, both voices | 5–7 | 4.3–4.5 | 88–102 ms | 1.45 | 226–227 MB |
| PyTorch, 1 thread (same texts) | ~2–3 | 6.6–7.0 | 46–52 ms | 1.74 | 885–911 MB |

- **RAM:** about 200 MB after loading and about 230 MB peak, against 0.9 GB for PyTorch. The model loads in under 1 s, against 3–5 s.
- **Speed:** tract is about 10–20% slower per frame than PyTorch on 1 thread, but still 4–6× faster than real time while using fewer cores. The flow step takes about 14 ms per 80 ms frame, the decoder about 6 ms.
- **First audio:** 60–100 ms. Padding the prefill to 64 tokens costs about 25 ms of that, against the dynamic length. tract could not run the dynamic length with per-layer caches (`Undetermined symbol`), and the per-layer layout is what keeps each cache from being copied every step.
- **A rejected variant, "split" attention:** scoring the cache and the new keys separately, to avoid concatenating them, measured *slower* in tract (3.5× against 5.4–6.2× when interleaved). The final export uses `concat`. `export_onnx.py split <dir>` still builds the other one.
- **Not done:** see "Open: the speed gap to PyTorch" below.

### Open: the speed gap to PyTorch

tract runs Silencio-2 about 10–20% slower than PyTorch on one thread: 5.4–6.2× real time against 6.6–7.0×. That is enough for Harold, since anything above 1× plays without gaps. But the margin matters once LFM3, Parakeet and Silencio-2 share the CPU. Ideas, cheapest first:

1. **Fewer copies per step.** Each step clones the 16 cache tensors as inputs, and `write_kv` writes the new positions back in place. Profile whether tract copies them again inside the graph, for example at the `Concat`, and try passing only the filled part of the cache (`n` positions) instead of all 640.
2. **tract's multithreaded executor.** Not tried. PyTorch got nothing from more threads (one thread was fastest), so expect little, but the decoder and the flow step could each use their own cores.
3. **f16 or int8 weights.** Not tried in tract. In PyTorch, int8 gave nothing, but tract's matmul kernels behave differently.
4. **One flow backbone for prefill and step.** This saves about 50 MB of duplicated weights on disk and some RAM, and probably no speed.
5. **Dynamic prefill length.** Padding to 64 tokens costs about 25 ms of first audio. A dynamic length worked with the stacked cache (60 ms first audio) but not with per-layer caches (`Undetermined symbol`).

Measure each idea with `rs/target/release/silencio2-tract bench`, A/B-interleaved, because the machine's load varies (see above). Then measure the winner again inside Harold, with `harold bench --tts silencio`, while LFM3 runs.

### Samples from the Rust runner (`out/tract/<voice>/`, seed 7)

`result_weather.wav`, `tag_mixed.wav` and `long.wav` for 7127 and 3575 use the same texts as `out/selected/`, so the two can be compared by ear. All 6 ended on their own (no runaways).

## Caveats

- No samples have been listened to here: quality, tag strength and the gender guesses all need your ears. The card says tag delivery varies between takes (try seeds) and that `<whisper>` is the weakest tag.
- CC-BY-4.0 weights mean attribution is required. The code is MIT. The publisher is a small, unproven lab.
- One machine, one sitting, an idle LFM3 server alongside, and 3 reps per text.
