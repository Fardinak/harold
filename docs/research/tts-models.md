# Local TTS for Harold (VAD → Parakeet → Claude → TTS)

Researched 2026-12-14. Target machine: i5-1038NG7 (4C/8T Ice Lake, AVX-512), 16 GB RAM, Iris Plus G7, no NVIDIA GPU. Installed: `llama-server` / `llama-tts` 1.1.1-dev build 12977 (commit `1579b02`, checked locally).

**No source gives a CPU speed measured on Ice Lake or any other 4-core x86 laptop chip.** Every speed figure below comes from different hardware, which is named each time. Claims marked *(unverified)* were not confirmed in a primary source. Claims marked *(estimate)* are my own inference.

## 1. Recommendation

1. **Chatterbox Turbo (350M) or Chatterbox Nano (110M), Resemble AI, MIT.** This has the best tag set that runs on CPU. It has 19 bracket tags in the tokenizer, including `[laugh] [sigh] [gasp] [chuckle] [angry] [happy] [sarcastic] [whispering]`, which is the style Claude already writes. A male voice comes from cloning a ~10 s reference clip.
   - Turbo already runs in your installed llama.cpp (`/tts`). There is also an official ONNX export.
   - Nano is officially "3× real-time on CPU using 8 threads".
   - Risks: the repo has been "retired research" since Aug 2026, so it is unmaintained. Nobody has measured Turbo on a CPU.
2. **Supertonic 3 (99M, ONNX), Supertone, OpenRAIL-M.** This is the safe bet on speed. It is non-autoregressive, with an official RTF of 0.012–0.015 on an M4 Pro CPU. It has 5 built-in male voices (M1–M5) and runs on sherpa-onnx.
   - It has "10 inline tags", but only `<laugh>`, `<breath>` and `<sigh>` are documented.
   - Risks: it does not stream (it is fast enough that this probably doesn't matter), and the project was archived in Jul 2026.
3. **Silencio-2 (18M, a Pocket TTS fine-tune), CC-BY-4.0.** This is the experimental pick: tiny, streaming, and it has both sound tags and emotion tags, at an official ~20× real-time on 4 M4 threads.
   - Risks: a tiny, unproven publisher; PyTorch only; the genders of its voices are not documented (cloning works around that).

**The main trade-off:** the models with the richest tags (Orpheus, Maya1, Kitten-TTS-2 1.7B, Fish S1/S2, Higgs TTS 3, Dia) are all 0.5–4B autoregressive LMs. They are slower than real time on 4 cores, and several are non-commercial. The models that are certainly fast enough (Kokoro, Piper, Pocket TTS, Phonon) have no emotion control at all.
- Chatterbox Nano/Turbo sits at the boundary and needs a local benchmark.
- Supertonic 3 and Silencio-2 have fewer, thinner tags but plenty of speed headroom.
- Fallback with no expressiveness: Kokoro `am_michael` or Pocket TTS, both of which your llama.cpp already serves.

## 2. Comparison

CPU feasibility is rated for a 4-core Ice Lake and is an *estimate* built from the cited figures.

| Model | Date | Size | License | Emotion / tags | Male voice | Streaming | CPU feasibility | Runtimes |
|---|---|---|---|---|---|---|---|---|
| **Chatterbox Turbo** | 2025-12 | 350M (4 GB repo) | MIT | 19 `[tag]`s (full list below) | Cloning | Not in official code; llama-server `stream` | Unmeasured; plausible | PyTorch, official ONNX (fp32–q4), **llama.cpp (installed)** |
| **Chatterbox Nano** | 2026-04 | 110M | MIT | Same 19 tags | Cloning | No | Official 3× RT on 8 CPU threads | PyTorch; community ONNX/GGUF; not in llama.cpp |
| **Supertonic 3** | 2026-04 | 99M | OpenRAIL-M | 10 `<tag>`s (3 named) | M1–M5 | No (very fast) | Excellent | ONNX (many SDKs), sherpa-onnx |
| **Silencio-2** | 2026-10 | 18M (+Mimi enc.) | CC-BY-4.0 | 5 `[sound]` + 6 `<emotion>` | Cloning; preset genders unknown | Yes | Excellent (official 20× on 4 M4 threads) | PyTorch only |
| NeuTTS-2E | 2026-07 | 125M active / 236M | Apache-2.0 on HF vs "NeuTTS Open License" on GitHub | `emotion=` arg, 7 values | paul, steven *(inferred from names)* | GGUF only | Good ("real-time on laptop CPUs") | GGUF (llama-cpp-python), ONNX decoder |
| Kitten-TTS 2 (1.7B) | 2026-09 | 1.7B ternary | Stellon community (<$1M revenue) | 10 `[emotion]` + 10 `<event>` + `(((emph)))` | Many | No (cpp) | Poor (community RTF 1.38 on 4 M3U threads) | Forked llama.cpp + LibTorch |
| ZONOS3-Mini | 2026-11 | 800M MoE, ~100M active | Apache-2.0 | API steering (mood valence/arousal, whisper…), no inline tags | Cillian, Jett, Rupert, Thaddeus, Wyatt | Yes | Unknown; plausible | ggml server, **llama.cpp (installed)** |
| Qwen3-TTS 0.6B CustomVoice | 2026-01 | 0.6B | Apache-2.0 | `instruct="Very happy."` (0.6B support disputed) | Ryan, Aiden | Yes (GPU) | Unknown | PyTorch, audio.cpp; llama.cpp Base only |
| LFM3-Audio-2B (TTS mode) | 2026-09 | 2B | LFM Open (<$10M rev.) | None | `male` | Yes | Known on this box (current Harold) | **llama.cpp (installed)** |
| Pocket TTS | 2025-12/2026-01 | 100M | CC-BY-4.0 (gated) | None | george, paul, michael, charles… *(gender unverified)*; cloning | Yes, ~200 ms TTFA | Excellent | PyTorch, Rust, sherpa-onnx, **llama.cpp** |
| Phonon 31M | 2026-10 | 31M | Apache-2.0 | None | ~100 catalog voices | Yes | Excellent | Rust `ptts`, GGUF, Python; llama.cpp (newer build) |
| Kokoro-82M | 2025-01 | 82M | Apache-2.0 | None | am_michael, am_fenrir, am_puck, bm_george… | Sentence chunks | Excellent | PyTorch, ONNX, sherpa-onnx, **llama.cpp** |
| Piper | ongoing | ~20–60M | Engine GPL-3.0; per-voice | None | en_US joe/mike/sam/john/norman | Sentence | Excellent | ONNX, sherpa-onnx |
| Soprano 1.1 | 2026-01 | 80M | Apache-2.0 | None | Single voice, not male | Yes | Good | PyTorch, **llama.cpp** |
| NeuTTS Air / Nano | 2025-09 / 11 | 552M / 229M | Apache / NeuTTS Open | None | Cloning | GGUF | Good | GGUF, ONNX decoder |
| Kitten-TTS 2 Mini | 2026-11 | 82M | Apache-2.0 | Not documented | Otis, Vincent, Max, Danny | No | Excellent | ONNX |
| Libra-TTS | 2026-11 | 307M + 114M | Apache-2.0 | `style=` (12 styles) | omar, jon, bob, sam | Not documented | Unknown | ONNX, MLX |
| VelvetVoice | 2026-11 | 150–278 MB | CC-BY-4.0 | Per-voice `emotion=` (7) | `gender=male`, cloning | Yes | Likely good | PyTorch |
| VibeVoice-Realtime-0.5B | 2025-12 | ~1B total | MIT ("research") | None | Carter, Davis, Frank, Mike, Samuel | Yes | Unknown; CPU crash reported | PyTorch |
| MOSS-TTS-Nano-100M | 2026-04 | 100M | Apache-2.0 | None | Cloning | Yes | Borderline (community) | PyTorch, ONNX |
| CosyVoice 3 | 2025-12 | 0.5B | Apache-2.0 | `[laughter] [breath] [sigh]`… | Cloning | Yes | Poor (community RTF 1.3–2.2) | PyTorch, audio.cpp |
| OmniVoice | 2026-03 | 0.6B | **CC-BY-NC** | `[laughter] [sigh]` + vocalisations | `instruct="male…"` | No | Borderline | PyTorch, OpenVINO (community) |
| Orpheus 3B | 2025-03 | 3.8B | Apache tag, Llama base | `<laugh> <sigh>`… (8) | leo, dan, zac | Yes (GPU) | Poor | GGUF (orpheus-cpp), vLLM |
| Maya1 | 2025-10 | 3.3B | Apache-2.0 | 20 `<tag>`s + voice description | Described | Yes (GPU) | Poor | vLLM, community GGUF |
| Kani-TTS / Kani-TTS-2 | 2025-09 / 2026-02 | 370–400M | LFM Open (<$10M) | None | david, andrew, simon / cloning | — | Poor (official 20–60 s per 10 s) | PyTorch, vLLM |
| Dia / Dia2 | 2025-04 / 11 | 1.6B / 1–2B | Apache-2.0 | `(laughs)`… (Dia 1) | Cloning | Partial | Poor (GPU-tested) | PyTorch |
| Sesame CSM-1B | 2025-03 | 1.5B | Apache-2.0 | None | Context cloning | — | Poor | PyTorch |
| Kyutai TTS 1.6B / 0.75B | 2025-06/07 | 1.8B / 0.75B | CC-BY-4.0 | None (via voice prompt) | Voice embeddings | Yes | Poor *(unverified)* | PyTorch, Rust, MLX |
| Marvis 100M/250M | 2025-10 | 368–569M | Apache-2.0 | None | Cloning | Yes | "GPU recommended" | MLX, transformers |
| IndexTTS-2 / 2.5 | 2025 / 2026-08 | ~0.8B + parts | bilibili license | 8-dim emotion vector, emotion text | Cloning | No | Poor | PyTorch (GPU) |
| Spark-TTS 0.5B | 2025-02 | 0.5B | **CC-BY-NC-SA** | gender/pitch/speed | Yes | — | Unknown | PyTorch |
| Zonos v0.1 | 2025-02 | 1.6B | Apache-2.0 | 8-dim emotion vector | Cloning | — | Poor (README) | PyTorch |
| Fish S1-mini / S2-Pro / Drama-3 | 2025-05 / 2026-03 / 2026-10 | 0.5B / 4.6B / 35B | NC / NC / <$500k | Rich `(tag)` / `[tag]` | Cloning | Yes (GPU) | Poor / no / no | PyTorch, llama.cpp (S2, Drama) |
| Higgs Audio v2 / Higgs TTS 3 | 2025-07 / 2026-06 | 5.8B / 4B | Restricted / NC | `<\|sfx:laughter\|>`, 43 tags | Cloning | Yes (GPU) | No | GPU |
| OuteTTS 1.0 0.6B | 2025-05 | 0.6B | Apache-2.0 (1B: NC) | None | Clone only (default female) | — | Unknown | outetts lib; **removed from llama-tts** |
| Llasa-1B | 2025-01 | 1B | **CC-BY-NC** | None | Cloning | — | Poor *(estimate)* | PyTorch |
| VoxCPM2 | 2026-04 | 2B | Apache-2.0 | `(A calm male narrator)` prefix | Described/cloning | Yes | Poor (community RTF ~4.5 on 8-core Ryzen) | PyTorch, llama.cpp |
| MOSS-TTSD / MOSS-TTS | 2025-07 / 2026-02 | 1.7–8B | Apache-2.0 | Speaker tags, `[pause]` | Cloning | — | No | PyTorch, fork GGUF |

## 3. Per-model details

### Chatterbox Turbo and Chatterbox Nano (Resemble AI)

**Sizes and dates**
- Turbo: 350M, English, MIT ([card](https://huggingface.co/ResembleAI/chatterbox-turbo)). HF repo created 2025-12-02 ([HF API](https://huggingface.co/api/models/ResembleAI/chatterbox-turbo)).
- Nano: 110M, created 2026-04-14 ([HF API](https://huggingface.co/api/models/ResembleAI/chatterbox-nano)). Announced 2026-07-06 together with "Chatterbox Flash", a diffusion LLM aimed at GPU throughput ([blog](https://www.resemble.ai/resources/chatterbox-nano-and-flash-speed-at-the-edge-throughput-at-scale)).
- Family table, including Original 500M and Multilingual V3: [GitHub](https://github.com/resemble-ai/chatterbox).

**Status:** the GitHub README says that as of Aug 2026 Chatterbox is "retired research and is no longer maintained" ([GitHub](https://github.com/resemble-ai/chatterbox)).

**Tags**
- The cards name only `[cough] [laugh] [chuckle]` "and more" ([card](https://huggingface.co/ResembleAI/chatterbox-turbo)).
- The full set is the tokenizer's `added_tokens.json`, identical in Turbo and Nano: `[angry] [fear] [surprised] [whispering] [advertisement] [dramatic] [narration] [crying] [happy] [sarcastic] [sigh] [clear throat] [shush] [cough] [groan] [sniff] [gasp] [chuckle] [laugh]` ([Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo/raw/main/added_tokens.json), [Nano](https://huggingface.co/ResembleAI/chatterbox-nano/raw/main/added_tokens.json)).
- How well each tag works in practice is *unverified*. The cards demonstrate only laugh, chuckle and cough, and the Nano page adds sigh and gasp ([resemble.ai](https://www.resemble.ai/learn/models/chatterbox-nano)).
- `exaggeration` and `cfg_weight` are documented only for the original model, not Turbo ([GitHub](https://github.com/resemble-ai/chatterbox)).

**Voice:** a reference clip is required; the example uses about 10 s ([card](https://huggingface.co/ResembleAI/chatterbox-turbo)). The blog says 5 s is enough for Nano ([blog](https://www.resemble.ai/resources/chatterbox-nano-and-flash-speed-at-the-edge-throughput-at-scale)). A male voice therefore means a male reference clip. Turbo also ships a default `conds.pt` voice, whose gender is *unverified*.

**CPU speed**
- Nano: official "3× real-time on CPU using 8 threads" (CPU model not named) ([resemble.ai](https://www.resemble.ai/learn/models/chatterbox-nano)). It loads via `ChatterboxTurboTTS.from_pretrained(device="cpu", nano=True)` ([card](https://huggingface.co/ResembleAI/chatterbox-nano)).
- Turbo: no published CPU figure. I found none in the GitHub issues either.
- Turbo cuts the decoder from 10 steps to 1, but the `s3gen` decoder is still 1.06 GB of weights, and that is the likely CPU cost ([files](https://huggingface.co/ResembleAI/chatterbox-turbo/tree/main)) *(estimate)*.

**Runtimes**
- PyTorch: `pip install chatterbox-tts`.
- Official ONNX export of Turbo: 4 graphs, in fp32, fp16, q8, q4 and q4f16 ([ONNX](https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX)).
- Upstream llama.cpp supports Turbo and Multilingual V3, but not Nano. You convert from the raw checkpoint, including `added_tokens.json` ([llama.cpp tts.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md)). Whether llama.cpp keeps the bracket tags as single tokens is *unverified*, but the converter does read the file.

**Caveats:** the PerTh watermark is applied in the Python package ([GitHub](https://github.com/resemble-ai/chatterbox)). No official streaming.

### Supertonic 3 (Supertone)

**Size, license, languages:** 99M parameters, ONNX, 31 languages, 44.1 kHz. Released 2026-04-29 ([GitHub](https://github.com/supertone-oss-archive/supertonic)). Model under OpenRAIL-M, code under MIT ([card](https://huggingface.co/Supertone/supertonic-3)). OpenRAIL-M allows commercial use, with use restrictions in its Attachment A ([LICENSE](https://huggingface.co/Supertone/supertonic-3/blob/main/LICENSE)).

**Status:** the repo is archived; "Development and support have ended". The weights moved to [supertone-oss-archive/supertonic-3](https://huggingface.co/supertone-oss-archive/supertonic-3) ([GitHub](https://github.com/supertone-oss-archive/supertonic)).

**Tags:** "10 inline tags (e.g. `<laugh>`, `<breath>`, `<sigh>`)" ([GitHub](https://github.com/supertone-oss-archive/supertonic)). I could not find the other 7 in the README, the SDK source, `tts.json` or `config.json`. A third-party list (`<scream> <cough> <yawn> <surprise> <angry> <sad> <throatclear>`) is *unverified*.

**Voices:** M1–M5 are male, for example M2 "Deep, robust male voice; calm, composed" and M5 "Warm, soft-spoken" ([voices.md](https://github.com/supertone-oss-archive/supertonic-py/blob/main/docs/voices.md)). Custom voices only came from the Voice Builder service, which has shut down.

**Speed**
- Official (v1/v2 era): RTF 0.012–0.015 on an M4 Pro CPU with ONNX ([supertonic-py README](https://github.com/supertone-oss-archive/supertonic-py)).
- Community (audio.cpp, Ryzen 9 7900X at 8 threads, a **Debug** build): RTF 0.12 ([report](https://github.com/0xShug0/audio.cpp/blob/main/docs/reports/cpu_optimized_validation.md)).

**Runtimes**
- ONNX Runtime SDKs for Python, Rust, C++, Go and more.
- `supertonic serve` exposes an OpenAI-compatible `/v1/audio/speech` ([GitHub](https://github.com/supertone-oss-archive/supertonic)).
- sherpa-onnx supports Supertonic 3 ([example](https://github.com/k2-fsa/sherpa-onnx/blob/master/python-api-examples/supertonic-tts.py)).

### Silencio-2 (BlueRoseLabs)

- **Size:** 27.9M parameters in total, of which 18.2M generate speech and the rest is the Mimi encoder used for cloning. 112 MB. Fine-tuned from Pocket TTS ([card](https://huggingface.co/BlueRoseLabs/Silencio-2)). Created 2026-10-31.
- **License:** weights CC-BY-4.0, code MIT.
- **Tags:**
  - Sounds: `[laugh] [sigh] [gasp] [cough] [clear_throat]`, placed where they occur.
  - Emotions: `<happy> <sad> <angry> <fear> <surprised> <whisper>`, which apply until the next tag. Or set one for the whole text with `emotion=`.
  - An unknown tag raises an error.
  - The card says delivery varies between takes and `<whisper>` is the least reliable.
- **Voices:** 8 numeric IDs whose genders are not documented. Cloning from a short clip.
- **Streaming:** `tts.stream()`.
- **Speed:** about 20× real time on 4 Apple M4 CPU threads (official). `quantize=True` gives int8. English only. PyTorch only.
- **Provenance:** a small lab. Its "Show HN" post got almost no traction (HN item 50343715). Treat it as experimental.

### NeuTTS-2E (Neuphonic)

- **Size and date:** 125M active backbone (236M total), English, created 2026-07-21 ([card](https://huggingface.co/neuphonic/neutts-2e)).
- **Emotion:** `tts.infer(text, speaker=..., emotion="happy")` with angry, disgusted, fearful, happy, neutral, sad or surprised. Speakers are emily, paul, sophie and steven; the card gives no genders, so "paul and steven are male" is my inference.
- **License conflict:** the HF tag says Apache-2.0, but the GitHub table says "NeuTTS Open License 1.0" ([GitHub](https://github.com/neuphonic/neutts)). Check before you rely on it.
- **Speed:** "real-time or better-than-real-time generation on laptop-class CPUs", with no numbers ([card](https://huggingface.co/neuphonic/neutts-2e)).
- **Runtime:** Q4/Q8 GGUF via `pip install "neutts[llama]"`; streaming is GGUF-only ([GitHub](https://github.com/neuphonic/neutts)).
- **Watermark:** Perth.
- **Fit:** the emotion is per utterance rather than inline, but that maps well onto sentence-by-sentence synthesis.

### NeuTTS Air and Nano (Neuphonic)

- **Size and license:** Air has ~360M active parameters (552M with embeddings) and is Apache-2.0. Nano has ~120M active and uses the NeuTTS Open License.
- **Voice and emotion:** voices come from cloning a 3–15 s clip. No emotion control.
- **Speed (official, LM only, Q4_0):** Air 119 tok/s and Nano 221 tok/s on a Ryzen 9 HX 370 CPU ([GitHub](https://github.com/neuphonic/neutts)).
- **Air card:** [neuphonic/neutts-air](https://huggingface.co/neuphonic/neutts-air), created 2025-09-15.

### Kitten-TTS 2 (KittenML)

- **Size and date:** a 1.7B ternary LM plus the S3 decoder, created 2026-09-30 ([card](https://huggingface.co/KittenML/kitten-tts-2)).
- **Tags:** one leading `[angry|contemplative|excited|joyful|mundane|nervous|sad|stern|surprised|tender]`, plus inline `<gasp> <giggle> <growl> <gulp> <laugh> <pause> <scoff> <sigh> <sob> <um>` and `(((word)))` for emphasis ([card](https://huggingface.co/KittenML/kitten-tts-2)).
- **License:** the Stellon Labs Community License. Commercial use is free only under $1M revenue *and* under $1M funding ([LICENSE](https://huggingface.co/KittenML/kitten-tts-2/blob/main/LICENSE.md)).
- **CPU runtime:** a forked llama.cpp ([kitten-tts-2-cpp](https://github.com/KittenML/kitten-tts-2-cpp)). It is a batch CLI with no streaming.
- **Speed (community):** RTF 1.38 on 4 threads of an M3 Ultra ([terminalbytes](https://terminalbytes.com/kitten-tts-2-home-assistant-mini-pc/)), so too slow on your CPU.
- **Kitten-TTS 2 Mini:** 82M, Apache-2.0, ONNX. Male voices Otis, Vincent, Max and Danny. No documented tags ([card](https://huggingface.co/KittenML/kitten-tts-2-mini)). Community RTF 0.15 on a 7900X at 8 threads ([report](https://github.com/0xShug0/audio.cpp/blob/main/docs/reports/cpu_optimized_validation.md)).

### ZONOS3-Mini (Zyphra)

- **Size and license:** 800M total, about 100M active per token (MoE). Apache-2.0. 27 default voices ([card](https://huggingface.co/Zyphra/ZONOS3-Mini)).
- **Male English voices:** Cillian, Jett, Rupert, Thaddeus and Wyatt ([voices README](https://huggingface.co/Zyphra/ZONOS3-Mini/blob/main/gguf/voices/README.md)) *(from a sub-agent read, not re-checked)*.
- **Emotion:**
  - No inline tags.
  - The card documents loudness, f_max and speaking-rate controls.
  - The repo guide describes mood steering such as `"controls": {"mood.valence": 3.2, "mood.arousal": 3.2}` and `control_spans` ([guide](https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/guide.md)) *(not re-checked)*.
- **Speed:** only GPU or browser figures, with no x86 CPU number ([card](https://huggingface.co/Zyphra/ZONOS3-Mini)).
- **Runtime:** in upstream llama.cpp, and so in your build ([tts.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md)).

### Qwen3-TTS 0.6B CustomVoice

- **Size, license, voices:** about 2.5 GB, Apache-2.0. Male speakers are Ryan and Aiden. Emotion goes through `instruct="Very happy."` ([card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)).
- **Disputed emotion support:** the GitHub model table lists instruction control only for 1.7B ([GitHub](https://github.com/QwenLM/Qwen3-TTS)).
- **Speed:** no CPU numbers.
- **llama.cpp:** supports only Base, cloning only ([tts.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md)). audio.cpp supports CustomVoice with `--instruct` ([docs](https://github.com/0xShug0/audio.cpp/blob/main/docs/models/qwen3_tts.md)).

### LFM3-Audio-2B in TTS-only mode

- **Prompt and voice:** `Perform TTS in <language> using a <gender> voice.` No emotion control ([card](https://huggingface.co/LiquidAI/LFM3-Audio-2B)). llama.cpp has `--tts-voice male` ([tts.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md)).
- **License:** the LFM Open License, under $10M revenue.
- **Fit:** zero new dependencies, since the model is already on disk. But it is a 2B LM doing TTS only, with no expressiveness gain over what you have now.

### Fast baselines without emotion

**Pocket TTS (Kyutai)**
- 100M, CC-BY-4.0 and gated. About 200 ms to first chunk. About 6× real time on 2 cores of an M4, and 2.3–2.5× on a 4-vCPU x86 VM ([card](https://huggingface.co/kyutai/pocket-tts), [GitHub](https://github.com/kyutai-labs/pocket-tts)).
- 26 voices with genders not stated. Cloning from a WAV.
- `uvx pocket-tts generate`; `pocket-tts serve`.
- Runs on sherpa-onnx and llama.cpp.

**Phonon 31M (Gradium, a Kyutai spin-off)**
- Apache-2.0, streaming, about 100 voices ([card](https://huggingface.co/gradium/phonon-31m-en)).
- Speed: 26× real time on 1 core of an M5 Air, per a sub-agent read of the card; my own fetch found no numbers, so this is *unverified*.
- `uvx ptts --lang en --quant q8 "…"`.
- llama.cpp support is *unverified* for build 12977.

**Kokoro-82M**
- Apache-2.0, v1.0 from 2025-01-27 ([card](https://huggingface.co/hexgrad/Kokoro-82M)).
- Male voices graded C+ are am_michael, am_fenrir and am_puck; bm_george and bm_fable are graded C ([VOICES.md](https://huggingface.co/hexgrad/Kokoro-82M/blob/main/VOICES.md)).
- Runs in llama.cpp (`--tts-voice am_michael`) and sherpa-onnx.
- Community RTF 0.17–0.21 on a 7900X at 8 threads ([report](https://github.com/0xShug0/audio.cpp/blob/main/docs/reports/cpu_optimized_validation.md)).

**Piper (OHF-Voice/piper1-gpl)**
- The engine is GPL-3.0. Voices that are safe for commercial use include `en_US-joe/mike/sam/john/norman-medium` ([COMMERCIAL_USE.md](https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/COMMERCIAL_USE.md)).

**Soprano 1.1 (80M, Apache-2.0)**
- A single voice; no male voice was requested in [#55](https://github.com/ekwek1/soprano/issues/55). No emotion. Claims "up to 20× real-time on CPU" ([GitHub](https://github.com/ekwek1/soprano)).

**Libra-TTS (Ekam)**
- 307M talker, Apache-2.0. `style=` takes one of 12 styles; male voices are omar, jon, bob and sam ([card](https://huggingface.co/Ekam/Libra-TTS)).
- Official 2.4× real time with ONNX on an M5 Max CPU.

**VelvetVoice**
- A Pocket TTS derivative. Per-voice `emotion=` and `gender=male`, plus cloning and streaming ([card](https://huggingface.co/YatharthS/VelvetVoice)).

### Strong tags but too heavy or non-commercial for this CPU

**Orpheus 3B**
- Tags `<laugh> <chuckle> <sigh> <cough> <sniffle> <groan> <yawn> <gasp>`; male voices leo, dan and zac ([GitHub](https://github.com/canopyai/Orpheus-TTS)).
- The 1B, 400M and 150M sizes were never released ([#216](https://github.com/canopyai/Orpheus-TTS/issues/216)).
- CPU path: [orpheus-cpp](https://github.com/canopyai/Orpheus-TTS/blob/main/additional_inference_options/no_gpu/README.md). Real time needs about 85 tok/s from a 3B model *(estimate)*.

**Maya1 (3.3B, Apache-2.0)**
- Voice by description, `<description="Male, late 20s…"> text`, plus 20 tags ([card](https://huggingface.co/maya-research/maya1)).
- Maya2-native needs CUDA ([card](https://huggingface.co/maya-research/maya2-native)).

**Dia / Dia2**
- Dia 1 has 21 `(laughs)`-style tags and was GPU-tested only ([GitHub](https://github.com/nari-labs/dia)). Dia2 has no tag list and requires CUDA ([GitHub](https://github.com/nari-labs/dia2)).

**CosyVoice 3**
- `[breath] [laughter] [sigh] [cough] <strong>…</strong>` and more ([tokenizer.py](https://github.com/FunAudioLLM/CosyVoice/blob/main/cosyvoice/tokenizer/tokenizer.py)).
- Community CPU RTF of about 2.2 on 4 threads of a Xeon ([audio.cpp](https://github.com/0xShug0/audio.cpp/blob/main/docs/models/cosyvoice3.md)).

**OmniVoice**
- `[laughter] [sigh]` and others; CC-BY-NC ([GitHub](https://github.com/k2-fsa/OmniVoice)).
- Community OpenVINO int8 RTF 0.59 on an i7-14700 ([#152](https://github.com/k2-fsa/OmniVoice/issues/152)).

**Fish Audio**
- S1-mini has rich `(tag)`s but is CC-BY-NC-SA ([card](https://huggingface.co/fishaudio/openaudio-s1-mini)).
- S2-Pro (4.6B) is under a research license ([card](https://huggingface.co/fishaudio/s2-pro)).
- Drama-3 is a 35B MoE ([card](https://huggingface.co/fishaudio/drama-3)).

**Higgs TTS 3 (4B)**
- 43 `<|category:tag|>` tags, non-commercial ([PROMPTING.md](https://huggingface.co/bosonai/higgs-tts-3-4b/blob/main/PROMPTING.md)).

**Others**
- IndexTTS-2/2.5: emotion vectors, GPU-only ([GitHub](https://github.com/index-tts/index-tts)).
- Zonos v0.1: "CPU likely won't be sufficient" ([GitHub](https://github.com/Zyphra/Zonos)).
- VoxCPM2: community RTF of about 4.5 on CPU ([ONNX](https://huggingface.co/ai4all8/VoxCPM2-ONNX)).
- Kani-TTS-2: official "~20-60s for 10s of audio" on CPU ([GitHub](https://github.com/nineninesix-ai/kani-tts-2)).
- VibeVoice-Realtime: no tags; male voices Carter, Davis, Frank, Mike and Samuel; CPU streaming crash ([#312](https://github.com/microsoft/VibeVoice/issues/312)).
- Sesame CSM-1B: "CUDA-compatible GPU" ([GitHub](https://github.com/SesameAILabs/csm)).
- Kyutai DSM TTS 1.6B: GPU-oriented, no tags ([GitHub](https://github.com/kyutai-labs/delayed-streams-modeling)).
- Spark-TTS: CC-BY-NC-SA.
- Llasa-1B: CC-BY-NC.
- Marvis: "GPU recommended".
- MOSS-TTS-Nano: no tags; borderline on CPU ([#21](https://github.com/OpenMOSS/MOSS-TTS-Nano/issues/21)).
- OuteTTS 1.0: `llama-tts` only ever supported OuteTTS 0.2/0.3, and that code was removed *(sub-agent read of PR #26254, not re-checked)*.

### llama.cpp as the TTS server (already installed)

- **Supported models:** `llama-server` and `llama-tts` support Qwen3-TTS, Pocket TTS, Phonon, Soprano, LFM3-Audio, Chatterbox (Turbo and Multilingual V3), Drama 3, ZONOS3, Fish S2 Pro, Kokoro, tiny-voca and VoxCPM2 ([tts.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md)).
- **`POST /tts`:** takes `input`, `voice`, `speaker_ref` (multipart) or `speaker_ref_b64`, `stream: true`, and `response_format: pcm16`. There is also an OpenAI-compatible `/v1/audio/speech` ([server README](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md#post-tts-generate-speech-audio-from-text)).
- **Your build:** the local `llama-tts --help` shows `--tts-voice`, `--tts-lang`, `--tts-speaker-file` and `--tts-speaker-text`.
- **Conversion:** `convert_hf_to_gguf.py` is not in the Arch package, so converting needs a llama.cpp source checkout.

## 4. Next steps (local benchmarks)

Measure RTF and time to first audio on a typical Claude sentence (about 15 words, one tag) at 4 and 8 threads, with Harold's ASR idle.

1. **Chatterbox Nano, PyTorch CPU** ([card](https://huggingface.co/ResembleAI/chatterbox-nano)):
   ```sh
   uv venv && uv pip install chatterbox-tts
   # in Python, after torch.set_num_threads(4) (then 8):
   #   from chatterbox.tts_turbo import ChatterboxTurboTTS
   #   m = ChatterboxTurboTTS.from_pretrained(device="cpu", nano=True)
   #   wav = m.generate("Well [sigh] that took longer than I hoped. [chuckle] Anyway, it's done.", audio_prompt_path="male_ref_10s.wav")
   ```
   Repeat with `nano=False` for Turbo. Listen for whether `[sigh]`, `[whispering]` and `[sarcastic]` actually change the delivery.
2. **Chatterbox Turbo, llama.cpp** ([tts.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal/tts.md)): download `t3_turbo_v1.safetensors`, `s3gen_meanflow.safetensors`, `ve.safetensors`, `conds.pt` and the tokenizer files, then:
   ```sh
   python convert_hf_to_gguf.py cb-turbo --outfile chatterbox.gguf
   python convert_hf_to_gguf.py cb-turbo --mmproj --outfile mmproj-chatterbox.gguf
   llama-tts -m chatterbox.gguf -mm mmproj-chatterbox.gguf -p "Oh no [laugh] really?" --tts-speaker-file male_ref.wav -o out.wav
   ```
   Then test `llama-server` with `POST /tts` `{"input": …, "stream": true, "response_format": "pcm16"}`. Check that the tags are spoken as effects, not read aloud.
3. **Chatterbox Turbo, ONNX q4/q8:** run the official script on the [ONNX card](https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX).
4. **Supertonic 3** ([GitHub](https://github.com/supertone-oss-archive/supertonic)):
   ```sh
   git clone https://github.com/supertone-oss-archive/supertonic.git && cd supertonic
   hf download supertone-oss-archive/supertonic-3 --revision aafc6e32416a594460b32413efc49d7fe4ce6d46 --local-dir assets
   pip install -r py/requirements.txt && cd py
   python example_onnx.py --n-test 1 --text "Honestly <sigh> I expected that. <laugh>" --lang en
   ```
   Use voices M2, M3 and M5. Probe which other `<tag>`s are accepted, to recover the undocumented list.
5. **Silencio-2:** clone the HF repo, `pip install -r requirements.txt`, then call `Silencio2TTS.from_pretrained()`, `tts.stream("<happy>Great news! [laugh] …")`, and try all 8 voice IDs to find a male one ([card](https://huggingface.co/BlueRoseLabs/Silencio-2)).
6. **NeuTTS-2E:** `pip install "neutts[llama]"`, then `NeuTTS2E().infer(text, speaker="paul", emotion="happy")` ([card](https://huggingface.co/neuphonic/neutts-2e)).
7. **Baselines, with no new installs beyond weights:** `llama-tts` with Kokoro `--tts-voice am_michael`, Pocket TTS, and LFM3 `--tts-voice male`. Use these to calibrate this CPU against the published figures.
8. **ZONOS3-Mini via llama.cpp:** if the steering controls are reachable through `/tts` (*unverified*), it is a commercial-safe emotion option. Benchmark it the same way.

## Unverified / open

- No CPU speed figures exist for Chatterbox Turbo, Qwen3-TTS 0.6B or ZONOS3-Mini on any x86 CPU, and none exist for any candidate on Ice Lake.
- Supertonic 3's full list of 10 tags.
- Genders of the Silencio-2, Pocket TTS and Chatterbox default voices.
- Whether llama.cpp's Chatterbox path keeps the bracket tags as tokens.
- NeuTTS-2E's license (Apache-2.0 vs NeuTTS Open License).
- Whether Qwen3-TTS 0.6B CustomVoice supports `instruct`.
- Whether Phonon is in build 12977.
- The audio.cpp community RTFs come from a Debug build on a Ryzen 7900X, so they are only a relative guide.
