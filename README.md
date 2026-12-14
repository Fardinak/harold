# Harold

A local, live voice front end for a personal agent. Harold listens, chats, and hands real work to a
smarter agent (`claude -p --model haiku` by default), then tells you the result when it's done.

```
mic ─▶ VAD ─▶ llama-server /v1/realtime (LFM3-Audio-2B) ─▶ speaker
                    │ tool call: look_into(request)  ▲ result announced later
                    ▼                                │
              TaskManager ──▶ claude -p --model haiku ┘
```

- **Model:** [LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF), Q4_K_M + Q8_0 audio projector
  (about 1.4 GB). It takes speech in and gives speech + text out, with native tool calling.
- **Server:** llama.cpp `llama-server` (≥ b11960), realtime WebSocket API, on the **CPU** (see results below).
- **Turn-taking:** half-duplex. The client decides when you've stopped talking (energy VAD, the server
  has no turn detection), and the mic is ignored while Harold speaks so he can't hear himself.

## Setup

```sh
# system (once): llama.cpp with the Vulkan backend
sudo pacman -S llama-cpp ggml-vulkan

# models
mkdir -p models && cd models
B=https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/resolve/main
curl -LO $B/LFM3-Audio-2B-Q4_K_M.gguf
curl -LO $B/mmproj-LFM3-Audio-2B-Q8_0.gguf
cd ..

uv sync
```

## Run

```sh
./serve.sh                 # terminal 1: model server (CPU); DEVICE=gpu ./serve.sh for the iGPU
uv run harold              # terminal 2: talk
uv run harold --text       # or type, with spoken replies
uv run harold --text --no-speak   # text only, quickest way to check tool calling
```

Useful flags: `--prebuffer` (default 0.8 s; raise it if speech stutters, lower it for snappier
replies), `--vad-margin`
and `--vad-end-ms` to tune when your turn starts and ends, `-v` to log protocol events,
`--agent-cmd "..."` (or `HAROLD_AGENT_CMD`) to swap the agent. The agent command gets the
request on stdin and must print a short spoken answer on stdout.

## Transcripts and the conversation log

The same model also transcribes what you say, in a second session (`serve.sh` runs `-np 2`; the
weights are shared, only the context memory doubles). Your audio is held and transcribed **after**
Harold has generated his reply: run alongside him it cost ~1 s before his first word or halved his
speaking speed, run after him it costs nothing noticeable. The transcript shows as `👤 …` about
2-3 s after his reply, and is used to:

- log both sides to `logs/conversation-YYYY-MM-DD.log`, so you can check what Harold heard;
- catch "never mind", "forget it", "stop that", "cancel" in your own words and stop the
  best-matching running request.

`--no-transcript` turns it off. With an old `-np 1` server Harold warns and runs without it.

## Mic check

```sh
uv run harold --mic-check            # live level meter + when your turn would start/end
```

The MacBook's T2 internal mic is very quiet on Linux: about -83 dBFS in silence, only ~-65 when
shouting, with a constant DC offset on one channel. Harold captures float32, removes the DC and
adds `--mic-gain` (default **24 dB**; env `HAROLD_MIC_GAIN`) before the voice detector and the model
hear it. Use `--mic-gain 0` with a headset or USB mic. If speech doesn't reach the trigger, lower
`--vad-margin` (default 8 dB above the noise floor); if room noise triggers it, raise it.

## Benchmark without a mic

```sh
uv run scripts/bench.py --save-replies
```

Synthesizes test phrases with `llama-tts`, streams them to the server as if spoken, and prints
time to first audio, generation speed (× real time) and which tool the model picked. Tool calls
get canned results, so the real agent isn't called.

## Tools Harold has

| Tool | Does |
|---|---|
| `look_into(request)` | Starts a background agent task; returns at once, the answer is spoken when ready |
| `check_progress()` | Lists requests still being worked on |
| `never_mind(number?)` | Stops a request (the latest if no number) |

Tool names, descriptions and tool results are worded like normal speech on purpose: the 2B model
repeats what it sees ("let me delegate this to the main agent" when the tool was `delegate`).
After `look_into`, if Harold already said something ("I'll look that up."), the follow-up turn is
kept silent; if he didn't, he's prompted for a short "Sure, give me a moment.". Answers are
announced as `[The answer to "…" is: …]` so he relays them as his own.

## Results so far (2026-12-13, i5-1038NG7, 16 GB)

| | Iris Plus G7 (Vulkan) | CPU (4 threads) |
|---|---|---|
| First audio after you stop talking | ~10.8 s | **0.4–1.5 s** typical |
| Speech generation speed | 0.44× real time | **0.7–1.2×** real time |
| First turn of a session | +6.5 s (system prompt) | +~1 s |

Speeds dropped to 0.2× while ~45 headless Chrome processes were hogging the CPU, so close heavy
jobs while talking to Harold.

**Tool calling.** Out of the box the 2B model is unreliable: it says "let me check that" and then
doesn't call the tool (2/5 with a long persona prompt, ~5/9 with the trained tool phrase). Two
fixes got it to **9/9 on two runs in a row**:
1. The system prompt ends with LFM3's trained phrase `Respond with function calls, and interleaved
   text and audio.\n\nList of tools:` (see `INSTRUCTIONS` in `harold/session.py`).
2. **Safety net:** if Harold's spoken reply promises an action ("I'll check…", "let me delegate…",
   or a refusal like "I can't provide…") but has no tool call, the client sends a silent follow-up
   with `tool_choice: "required"`, which forces the call. The model still has your audio in
   context, so it fills in the request correctly.

## What the agent can do

Delegated tasks run `claude -p --model haiku` from your home folder with only the tools in
`AGENT_TOOLS` (`harold/agent.py`), pre-approved because nobody is there to click "allow" in `-p`
mode, and with `--strict-mcp-config` so your own MCP servers aren't loaded.

| Tool | Use |
|---|---|
| `WebSearch`, `WebFetch` | Current info: search, then read the best page |
| `Read`, `Glob`, `Grep` | Read and search your files under `~` |

Everything is **read-only**, so a misheard voice request can at worst read the wrong thing.
Secret locations are denied for the file tools (`SECRET_PATHS`: `~/.ssh`, `~/.gnupg`, password
stores, `~/.claude`, cloud/CLI credentials, browser profiles, `.env` files, keys). The agent is
also told the request came from speech and to say what it understood if it seems garbled.

## Known limits (prototype)

- No interrupting Harold mid-reply (planned: an interrupt action in the UI → `response.cancel`).
- Energy VAD: a loud room or keyboard can trigger it; raise `--vad-margin`.
- The delegated agent is read-only (see above): it can't write files or run commands yet.
- English only for voice chat (model limit).
- Harold's voice is the model's female voice: with tools offered, LFM3-Audio ignores the voice setting.
- **"Never mind" is unreliable.** The model rarely calls `never_mind`. If Harold *says* he stopped
  something ("I've stopped looking into the weather"), the client cancels the best-matching request
  itself; if he just says "OK, let's move on", the request keeps running and its answer still arrives.
  The transcript (below) catches it from your own words a few seconds later.
