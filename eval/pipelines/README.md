# LFM3 vs the cascade pipeline: memory, CPU and speed

2026-12-14, i5-1038NG7 (4 cores, 8 threads), 16 GB. Both runs use the full `harold bench` scenario set (10 turns in 3 conversations), back to back, with load average 2–4 from other jobs.
- The agent is the bench's canned stand-in, so no `claude -p` tasks run in either pipeline.
- `sample_proc.py` sampled the bench's whole process tree every 0.5 s. Raw timelines are in `out-lfm3.json` and `out-cascade.json`.

| | LFM3 (original) | Cascade: Parakeet → Claude Haiku → Silencio-2 |
|---|---|---|
| Processes | `harold` + `llama-server` (LFM3-Audio-2B Q4_K_M) | `harold` (Parakeet, Silero, Silencio-2 in-process) + `claude` |
| Peak RAM | **2.7 GB** (llama-server 2.67 GB, harold 39 MB) | **1.6 GB** (harold 1.43 GB, claude 176 MB) |
| CPU over the run | 462 CPU-s, **3.0 cores** on average | 64 CPU-s, **0.33 cores** on average |
| Turns as expected | 10/10, but 5 only via the forced safety-net call | 10/10, none forced |
| Response (end of speech → first audio), median | **1.22 s** (p90 1.31 s) | **4.19 s** (p90 9.74 s); about 3.7 s without the 2 turns stuck behind warm-up |
| Speech speed | 1.23× real time | 8.3× real time |

`harold` in the cascade holds Parakeet Unified 0.6B Q8_0 (731 MB, memory-mapped), Silencio-2 (~230 MB) and their working buffers.

## Where the cascade's time goes (per turn, from the log)

| Step | Typical | Range |
|---|---|---|
| Parakeet: turn closed → transcript | 0.3 s | 0.21–0.52 s |
| Claude API: request → first token (`ttft_ms`) | ~2.4 s | 1.1–4.8 s (one announcement 10.7 s) |
| Claude CLI overhead before the request | 6–21 ms | |
| Silencio-2: first text → first audio | ~0.15 s | 0.1–0.45 s |

The cascade is slow because of Claude's time to first token. The local steps add about 0.5 s together.

**Warm-up.** The first request of a `claude` session is slower, about 4–5 s. So Harold sends a hidden "starting up" message as soon as he starts. That warm-up took 6–22 s in this run. The bench starts a fresh Harold per conversation, so 2 turns ("What time is it…", "Can you find out…") waited behind it: 9.0 s and 19.1 s. In normal use the warm-up happens once, at startup.

## Ideas for the latency

- Speak a local filler ("Hmm…", or the ack) the moment the transcript is ready, while Claude thinks. This hides 1–3 s, but the filler is always generic.
- Try `--model sonnet` or another provider for comparison. Every turn is network-bound, so measure at different times of day.
- Use a small local model for small talk and Claude only for real work. This is the old LFM3 split, but with text only.
