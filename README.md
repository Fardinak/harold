<p align="center">
  <img src="assets/orb.png" alt="Harold's orb, a sphere of blue and pink dots, saying: Hey, I'm Harold!" width="420">
</p>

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
- **Turn-taking:** half-duplex. The client decides when you've stopped talking (Silero VAD, the server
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
curl -LO https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
cd ..

cd app && cargo build --release
```

On Arch, `packaging/PKGBUILD` builds the latest commit and installs it, with the systemd service and a
launcher entry that does `harold toggle`:

```sh
cd packaging && makepkg -si
systemctl --user enable --now harold
```

## Run

Harold is one program (`app/`): it starts `llama-server` itself (or uses one already on the
configured port), talks, and shows a floating animation while active (`overlay.style`: waves or an orb).

```sh
cd app && cargo build --release
./target/release/harold                    # talk (same as `harold run`)
./target/release/harold --text             # type, with spoken replies
./target/release/harold --text --no-speak  # text only, quickest way to check tool calling
```

Flags override the config for one run: `--paused`/`--active`, `--prebuffer`, `--vad silero|energy`, `--vad-margin`,
`--vad-end-ms`, `--mic-gain`, `--agent-cmd "..."`, `--overlay waves|orb|none`, `--no-server`,
`--gpu`, `-v` to log protocol events. `harold --help` lists them all.

### The orb

- **Drag** him anywhere on the screen. He stays there, remembered per screen in
  `~/.local/state/harold/orb.json`, and scatters in from the edges nearest to that spot.
- **Click** him while he's talking to interrupt (or `harold interrupt`). He stops and listens.

Clicks anywhere but on the orb pass through to what's underneath.

**Menu.** Right-click the orb:

- **Listen for "Hey Harold"** turns the [wake word](#wake-word-hey-harold-prototype) on or off. It's greyed out until you
  have recorded one.
- **Show text** turns the line of text under the orb on or off.

Both are saved to the config file (`wake.enabled`, `overlay.text`); the rest of the file stays as it
is. The menu closes on a click outside it or Esc; the arrow keys and Enter work too.

**Text.** What Harold says appears under the orb, word by word as he says it, one line at a time:
when a line is full it moves up and fades. If you cut him off, the words he never said don't show.
In the cascade pipeline your own words show too, dimmer, about a second behind you; LFM3 only
transcribes you after his reply, so there they're left out. The last line goes 3 seconds after he stops.

![Your words under the orb, dimmed, and then Harold's as he says them](assets/text.png)

The `waves` overlay has neither.

## Config

`~/.config/harold/config.toml` (`harold config path`). Every key is optional; `harold config show`
prints the effective config with all defaults. The schema is `app/config.schema.json`, generated
with `harold config schema > app/config.schema.json` whenever `app/src/config.rs` changes; a
`#:schema` line at the top of the config lets editors (Taplo / Even Better TOML) validate and
complete it. The minimum is the model:

```toml
#:schema /path/to/harold/app/config.schema.json
start_paused = true

[server]
model = "~/harold/models/LFM3-Audio-2B-Q4_K_M.gguf"
mmproj = "~/harold/models/mmproj-LFM3-Audio-2B-Q8_0.gguf"

[vad]
silero_model = "~/harold/models/silero_vad.onnx"
```

Logs (the conversation log and llama-server's output) go to `log_dir`, default
`~/.local/state/harold`.

## Service and shortcut

(With the Arch package, skip the first block: only `systemctl --user enable --now harold`.)

Harold runs as a systemd user service, started with the graphical session, and starts paused: the
mic is closed and nothing is drawn until you wake him.

```sh
ln -sfn "$PWD/app/target/release/harold" ~/.local/bin/harold
cp app/harold.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now harold
journalctl --user -u harold -f           # what he hears and says
```

After a rebuild, `systemctl --user restart harold` picks up the new binary. The service keeps the
model loaded (about 1.2 GB) so waking him is instant.

The shortcut, in `~/.config/hypr/custom/keybinds.lua`:

```lua
hl.bind("SUPER + Escape", hl.dsp.exec_cmd("harold toggle"), { description = "Harold: toggle listening" })
```

**Paused** means: the mic is closed (the system's mic indicator goes out), the overlay fades out,
and a reply in progress is cut off. Requests already handed to the agent keep running; their
answers, and normal notifications, are spoken when you wake him. Urgent notifications are spoken
right away, with the overlay showing only while he talks.

## Wake word: "Hey Harold" (prototype)

With the wake word on, saying "Hey Harold" wakes a paused Harold, like `harold toggle`. It uses
[Rustpotter](https://github.com/GiviMAD/rustpotter): a few recordings of **your** voice make a
"wakeword reference", and the live mic is compared against them (MFCCs + dynamic time warping).
There's no training and nothing leaves the machine. Because it matches your recordings, it
recognizes you saying it, on the mic you recorded with.

**The trade-off:** while paused, the mic stays **open** (the system's mic indicator stays on). Only
the wake word detector hears it: no turn detection, transcription or model. It's off by default.

Set it up once, sitting where you usually talk to Harold, with the mic he uses:

```sh
harold wake record            # say "Hey Harold" 8 times (--count N); clips go to wake.clips_dir
harold wake build             # build the reference (wake.reference) from those clips
harold wake test              # live score bar; ★ marks where he'd wake. Say it, and other things
```

Each clip is one voice-detector turn, trimmed to the speech and saved with the same mic chain
(DC removal, gain) Harold hears. Clips outside 0.25–2.5 s are rejected and asked for again. Listen to
them (`pw-play ~/.local/share/harold/wake/clips/wake_01.wav`), delete bad ones and run
`harold wake build` again. To start over, delete the clips folder. `harold wake test FILE.wav …`
runs the detector on recordings instead of the mic.

Then turn it on, from the orb's menu, in the config or with `--wake-word` (`--no-wake-word` for one run without it):

```toml
[wake]
enabled = true
threshold = 0.6   # raise if he wakes on other words, lower if he misses you
```

| Key | Default | |
|---|---|---|
| `enabled` | `false` | listen for the wake word while paused |
| `phrase` | `"Hey Harold"` | used in prompts and as the reference's name |
| `reference` | `~/.local/share/harold/wake/hey_harold.rpw` | built by `harold wake build` |
| `clips_dir` | `~/.local/share/harold/wake/clips` | where `record` writes and `build` reads |
| `threshold` | `0.6` | score (0..1) that counts as the wake word |
| `avg_threshold` | `0.2` | quick pre-check against the clips' average; 0 disables it |
| `min_scores` | `5` | scores above the threshold (10 ms apart) needed before waking |

How it behaves:

- He only listens for it while **paused**. Once awake, your turns go through the usual detector.
- It doesn't listen while he speaks (an urgent notification while paused), so he can't wake himself.
- After a detection it ignores the wake word for 2 s, so one "Hey Harold" wakes him once.
- **Pause after the wake word.** The detection lands ~0.3–0.5 s after you finish "Harold", so
  "Hey Harold, what's the weather" in one breath may lose the start of the question.
- In `--text` mode it's off (there's no mic).

If it becomes a nuisance, switch it off in the orb's menu (saved), or only until he restarts with:

```sh
harold wake off       # until Harold restarts; `harold wake on` / `harold wake toggle`
```

This works even with `enabled = false`, as long as the reference existed when he started. Off, the
mic closes while he's paused, as before.

## Control socket

Other programs drive Harold through a Unix socket at `$XDG_RUNTIME_DIR/harold.sock` (mode 0600),
one JSON object per line each way:

```text
{"cmd":"toggle"}   {"cmd":"pause"}   {"cmd":"resume"}   {"cmd":"interrupt"}   {"cmd":"status"}
{"cmd":"notify","text":"Your build finished","source":"CI","urgent":false}
{"cmd":"wake","on":false}   (the wake word until restart; without "on": toggle)
→ {"ok":true,"status":{"active":true,"listening":false,"responding":false,"speaking":false,
                       "pending_announcements":0,"running_tasks":[],"wake_word":false}}
→ {"ok":false,"error":"..."}
```

The CLI wraps it: `harold toggle|pause|resume|interrupt|status` and
`harold notify "Your build finished" --source CI [--urgent]`. A notification is phrased to the
model as `[A message from CI: …] Tell the user about it briefly and naturally.`, so Harold says it
in his own words. The socket also keeps a second Harold from starting.

## The cascade pipeline: Parakeet → Claude → Silencio-2

With `pipeline = "cascade"` (or `--pipeline cascade`), LFM3 and llama-server aren't used at all:

```
mic ─▶ Silero VAD ─▶ Parakeet (transcribe.cpp, in-process, streaming)
                         ─▶ claude -p --model haiku (one long-running stream-json session, no tools)
                         ─▶ Silencio-2 (in-process) ─▶ speaker
              [[look_into: …]] in Claude's reply ─▶ background claude -p task ─▶ answer told later
```

- **Hearing:** Parakeet Unified EN 0.6B, the same GGUF T3 Code uses, run with
  [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) (MIT, `transcribe-cpp` crate,
  built from source: needs CMake). It decodes while you talk, so the transcript is ready about
  0.3 s after your turn ends.
- **Thinking:** one `claude` Haiku session stays running for the whole conversation (`app/src/brain.rs`).
  - It has no tools, so it only talks, and its replies are worded for speech. Its prompt also
    lets it use Silencio-2's emotion and sound tags.
  - For real work it writes `[[look_into: request]]`, which Harold runs as a background task like
    before. If it writes no words first, Harold says a stock acknowledgement.
  - Each message is prefixed with `[Running: …]`, so it answers progress questions itself.
    `[[never_mind: n]]` cancels a request.
- **Speaking:** Silencio-2, as below. `tts.engine` is ignored: the cascade always uses Silencio-2.

```toml
pipeline = "cascade"

[asr]
model = "~/harold/models/parakeet-unified-en-0.6b-Q8_0.gguf"
threads = 4

[tts]
model_dir = "~/harold/models/silencio2"
voice = "male"
```

The pipelines compared, measured on the full bench (`eval/pipelines/README.md` has the details):

| | LFM3 | Cascade |
|---|---|---|
| Peak RAM | 2.7 GB | 1.6 GB |
| CPU, average over the run | 3.0 cores | 0.33 cores |
| Turns as expected | 10/10 (5 via the safety net) | 10/10 |
| End of speech → first audio, median | 1.2 s | ~3.7–4.2 s |

The cascade's delay is almost all Claude's time to first token (1.1–4.8 s per turn from here).
Parakeet and Silencio-2 add about 0.5 s together.

## Harold's voice: LFM3 or Silencio-2

By default LFM3-Audio speaks its replies itself, in its female voice; with tools offered it ignores
the voice setting. With `tts.engine = "silencio"`, LFM3 only writes text, and
[Silencio-2](https://huggingface.co/BlueRoseLabs/Silencio-2) speaks it in-process with tract
(`app/src/tts.rs`). Silencio-2 offers a male or female voice and emotion and sound tags. It runs
about 6× faster than real time and adds about 1.5 cores and 230 MB of RAM while Harold talks.

```toml
[tts]
engine = "silencio"                                  # or "lfm3" (default)
model_dir = "~/harold/models/silencio2"
voice = "male"                                       # "male" (7127), "female" (3575) or a voice id
```

`--tts silencio|lfm3` and `--tts-voice` override the config for one run, and also work with
`harold bench`. The model is an ONNX export made by `eval/silencio2/scripts/export_onnx.py`;
`eval/silencio2/README.md` has the steps, the measurements and the open speed work. Copy
`flow_prefill.onnx`, `flow_step.onnx`, `mimi_decode.onnx`, `tokenizer.json`, `meta.json` and
`voices/` into `model_dir`.

Replies are spoken sentence by sentence as LFM3 writes them. In text-only mode LFM3 behaves
differently from audio mode:
- It calls `look_into` straight away, so the forced safety-net call wasn't needed in the bench
  (0/10 against 5/10). But it no longer says anything first.
- Its follow-up turn after a tool call writes the call out again as text instead of speaking.

So with Silencio-2, Harold speaks for himself after tool calls: a stock acknowledgement ("Sure,
one sec.", "On it.", …) for a new request, and short lines for progress and cancels ("Still on it,
12 seconds so far.", "Okay, I've dropped it."). The tool result is then taken silently.

**Bench (2026-12-14, CPU, load ~3–5 from other jobs):**

| | LFM3 speaks | Silencio-2 (male) |
|---|---|---|
| Turns as expected | 10/10 (5 only via the safety net) | 9/10 (0 via the safety net) |
| Response median (end of speech to first audio) | 1.22 s | 1.73 s |
| First audio after the turn closed, median | 0.43 s | 1.00 s |
| Small talk, first audio after the turn closed | ~0.4 s | ~0.45 s |
| Speech speed | 1.25× real time | 6.05× real time |

- **Requests are slower to acknowledge.** The server sends a tool call only once LFM3 has
  generated all of it, so Harold's "Sure, one sec." can't start earlier. That is about 0.5 s later
  than LFM3's own "I'll look that up".
- **The miss:** "Hi Harold, tell me a little about yourself" became a `look_into` in text-only
  mode, in both runs.

## Benchmark

```sh
harold bench                                   # the built-in scenarios (app/bench/default.toml)
harold bench --label q8 --model other.gguf --mmproj other-mmproj.gguf
harold bench --only "small talk" --save-replies
harold bench --scenarios my.toml --server-arg --threads --server-arg 8
```

Test phrases are synthesized once with `llama-tts` (cached in `~/.cache/harold/phrases`, always
with the configured LFM3 model so runs stay comparable) and fed through the real conversation loop
as if spoken into the mic, in real time: same voice detection, rescue logic and transcription.
Harold speaks into a virtual speaker and the agent is a stand-in with a fixed answer. The bench
starts its own llama-server on port 8090, apart from the service's.

Per turn it prints whether Harold did what the scenario expects (`✓*` = only after the forced
follow-up call), the tools he called, what the transcript heard, what he said, the time from the
end of your turn to his first audio, and his speech speed. Everything goes to
`~/.local/state/harold/bench/<time>-<label>/results.json` (plus the reply audio with
`--save-replies`), so runs with different models or settings can be compared.

## Transcripts and the conversation log

The same model also transcribes what you say, in a second session (the server runs with `-np 2`; the
weights are shared, only the context memory doubles). Your audio is held and transcribed **after**
Harold has generated his reply: run alongside him it cost ~1 s before his first word or halved his
speaking speed, run after him it costs nothing noticeable. The transcript shows as `👤 …` about
2-3 s after his reply, and is used to:

- log both sides to `logs/conversation-YYYY-MM-DD.log`, so you can check what Harold heard;
- catch "never mind", "forget it", "stop that", "cancel" in your own words and stop the
  best-matching running request.

`--no-transcript` turns it off. With an old `-np 1` server Harold warns and runs without it.

## Turn detection

Harold decides when your turn starts and ends with [Silero VAD](https://github.com/snakers4/silero-vad),
a 2 MB neural voice detector run in-process with `tract` (pure Rust, no ONNX Runtime): about 1.2 ms
of CPU per 32 ms of audio. Every 32 ms it gives a speech probability; a turn opens after 200 ms
above `vad.threshold` (0.5) and closes after `vad.end_ms` (800) below it (0.15 lower while you
talk, so a soft syllable doesn't end your turn).

It tells speech from other sound: in `cargo test silero`, white noise and a steady tone both
opened a turn with the old loudness-based detector and didn't with Silero, while real speech opens
one with either. `vad.engine = "energy"` (or `--vad energy`) switches back to loudness above an
adaptive noise floor, which needs no model.

## Mic check

```sh
harold --mic-check            # live level, Silero's speech probability, and when your turn would start/end
```

The MacBook's T2 internal mic is very quiet on Linux: about -83 dBFS in silence, only ~-65 when
shouting, with a constant DC offset on one channel. Harold captures float32, removes the DC and
adds `audio.mic_gain_db` (default **24 dB**; `--mic-gain` for one run) before the voice detector and the model
hear it. Use `--mic-gain 0` with a headset or USB mic. With the energy detector, if speech doesn't
reach the trigger, lower `--vad-margin` (default 8 dB above the noise floor); if room noise triggers
it, raise it.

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
   text and audio.\n\nList of tools:` (see `INSTRUCTIONS` in `app/src/session.rs`).
2. **Safety net:** if Harold's spoken reply promises an action ("I'll check…", "let me delegate…",
   or a refusal like "I can't provide…") but has no tool call, the client sends a silent follow-up
   with `tool_choice: "required"`, which forces the call. The model still has your audio in
   context, so it fills in the request correctly.

**Rust benchmark (2026-12-14, CPU, Silero VAD):** 10/10 turns as expected; response (end of
speech to first audio) median 1.15 s, p90 1.34 s; speech 1.25× real time.
- Lookups still only happen through the safety net: the model says "I'll look up…" and stops
  without calling `look_into`. The forced call fills in the request correctly every time, and since
  it's silent you don't hear the difference; the task starts about a second later.
- Asked "how's it going?", the model answers from the conversation instead of calling
  `check_progress`. What it sees after `look_into` therefore says plainly that the answer isn't
  known yet: with "Started; the answer will arrive in a later message" it said "the tool returned
  that the answer will arrive in a later message", and with "I'll tell the user as soon as I know"
  it invented an answer ("France beat Germany 4-2 in 2018").
- When "I will continue to look into it" triggers the safety net, the forced call re-sends the
  running request; Harold now recognizes the repeat and doesn't start it twice.

## What the agent can do

Delegated tasks run `claude -p --model haiku` from your home folder with only the tools in
`AGENT_TOOLS` (`app/src/agent.rs`), pre-approved because nobody is there to click "allow" in `-p`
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

- You can't interrupt Harold by talking over him (the mic is ignored while he speaks): click the orb.
- Silero hears any voice as speech: a TV or someone else talking in the room opens a turn.
- The delegated agent is read-only (see above): it can't write files or run commands yet.
- The wake word (Rustpotter, matched to your recordings) is speaker- and mic-specific. In the
  first live tests, ordinary speech scored about as high as "Hey Harold" (0.51–0.57), so expect
  false wakes; `harold wake off` silences it. It can't interrupt Harold mid-reply.
- English only for voice chat (model limit).
- With `tts.engine = "lfm3"`, Harold's voice is the model's female voice: with tools offered, LFM3-Audio
  ignores the voice setting. Silencio-2 (above) has male and female voices.
- Silencio-2 isn't prompted to use its emotion and sound tags yet, so it speaks in a neutral tone.
- **"Never mind" is unreliable.** The model rarely calls `never_mind`. If Harold *says* he stopped
  something ("I've stopped looking into the weather"), the client cancels the best-matching request
  itself; if he just says "OK, let's move on", the request keeps running and its answer still arrives.
  The transcript (below) catches it from your own words a few seconds later.
