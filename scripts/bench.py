"""Benchmark Harold's model without a microphone.

Synthesizes each test phrase with `llama-tts` (cached in tests/audio/), streams it to the
realtime server as if spoken, and reports latency, generation speed and the tool calls made.
Tool calls get a canned result instead of running the real agent.

    uv run scripts/bench.py                 # all phrases
    uv run scripts/bench.py --save-replies  # also write Harold's spoken replies to tests/replies/
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harold.audio import FRAME_SAMPLES, MIC_RATE  # noqa: E402
from harold.realtime import RealtimeClient, decode_audio  # noqa: E402
from harold.session import (  # noqa: E402
    INSTRUCTIONS, RESCUE_NUDGE, SILENT_CLOSE, STARTED, STARTED_SAY_ACK, TOOLS, claims_stop, promises_action,
)


args_rescue = True
REPLY_STARTED = asyncio.Event()  # the reply began; Harold commits the transcription then

# (phrase, expected tool or None for small talk[, earlier phrases said first in the same session])
WEATHER = "What's the weather going to be like in Berlin tomorrow?"
CASES = [
    ("Hi Harold, how are you doing today?", None),
    ("What's the weather going to be like in Berlin tomorrow?", "look_into"),
    ("What is the origin of the name France?", "look_into"),
    ("Thanks, that's all for now.", None),
    ("How are you getting on with that?", ("check_progress", None), [WEATHER]),  # may answer from context
    ("What time is it right now?", "look_into"),
    ("Never mind the weather, stop that one.", "never_mind", [WEATHER]),
    ("Tell me a little about yourself.", None),
    ("Find the biggest files in my downloads folder.", "look_into"),
]

AUDIO_DIR = ROOT / "tests" / "audio"
REPLY_DIR = ROOT / "tests" / "replies"


def slug(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s.lower())[:40].strip("_")


def synth(text: str, model: str, mmproj: str) -> Path:
    out = AUDIO_DIR / f"{slug(text)}.wav"
    if not out.exists():
        AUDIO_DIR.mkdir(parents=True, exist_ok=True)
        cmd = ["llama-tts", "-m", model, "-mm", mmproj, "-p", text, "-o", str(out), "--tts-voice", "male"]
        subprocess.run(cmd, check=True, capture_output=True)
    return out


def load_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path)) as w:
        rate, ch, data = w.getframerate(), w.getnchannels(), w.readframes(w.getnframes())
    x = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != MIC_RATE:
        n = int(len(x) * MIC_RATE / rate)
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return x.astype(np.int16).tobytes()


async def stream(rt: RealtimeClient, wav: Path, realtime: bool) -> float:
    """Send a wav as if it came from the mic; returns its length in seconds."""
    pcm = load_pcm16_16k(wav)
    step = FRAME_SAMPLES * 2
    for i in range(0, len(pcm), step):
        await rt.append_audio(pcm[i:i + step])
        if realtime:
            await asyncio.sleep(0.02)
    return len(pcm) / 2 / MIC_RATE


async def converse(rt: RealtimeClient, label: str, save: bool) -> list[dict]:
    """One user turn the way Harold handles it: reply, safety net, tool results, silent close."""
    turns: list[dict] = []
    overrides: dict = {}
    rescued = False
    for turn in range(4):  # reply, optional forced call, follow-up after the tool result
        t0 = time.monotonic()
        await rt.create_response(**overrides)
        overrides = {}
        first_text = model_audio_at = None
        model_audio = bytearray()
        said, calls, status = "", [], None
        async for ev in rt.events():
            t = ev["type"]
            if t == "response.output_audio.delta":
                model_audio_at = model_audio_at or time.monotonic()
                model_audio += decode_audio(ev)
            elif t == "response.output_text.delta":
                first_text = first_text or time.monotonic()
                said += ev["delta"]
            elif t == "response.done":
                r = ev["response"]
                status = r["status"]
                calls = [o for o in r["output"] if o.get("type") == "function_call"]
                break
            elif t == "error":
                status = "error: " + ev["error"]["message"]
                break
        wall = time.monotonic() - t0
        audio, first_audio = bytes(model_audio), model_audio_at
        audio_s = len(audio) / 2 / rt.output_rate
        gen = time.monotonic() - (first_audio or t0)
        turns.append({
            "said": said.strip(),
            "tool_calls": [f"{c['name']}({c.get('arguments')})" for c in calls],
            "first_text_s": round(first_text - t0, 2) if first_text else None,
            "first_audio_s": round(first_audio - t0, 2) if first_audio else None,
            "audio_s": round(audio_s, 2),
            "wall_s": round(wall, 2),
            "speed_x_realtime": round(audio_s / gen, 2) if audio and gen > 0 else None,
            "status": status,
        })
        if save and audio:
            REPLY_DIR.mkdir(parents=True, exist_ok=True)
            with wave.open(str(REPLY_DIR / f"{slug(label)}-{turn}.wav"), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(rt.output_rate), w.writeframes(bytes(audio))
        if not calls:
            # same as Harold: "I've stopped that" without a call cancels the request client-side
            if args_rescue and turn == 0 and status == "completed" and claims_stop(said):
                turns[-1]["tool_calls"] = ["never_mind(auto: claimed stop)"]
                break
            # same safety net as Harold: a promised action without a call gets a forced call
            if args_rescue and turn == 0 and status == "completed" and promises_action(said):
                rescued = True
                turns[-1]["rescue"] = True
                await rt.user_text(RESCUE_NUDGE)
                overrides = {"tool_choice": "required", "output_modalities": ["text"]}
                continue
            break
        # same rule as Harold: after look_into, if he already said something, close silently
        acknowledged = rescued or bool(said.replace("<tool_call>", "").strip()) or bool(model_audio)
        if rescued or (acknowledged and all(c["name"] == "look_into" for c in calls)):
            overrides = dict(SILENT_CLOSE)
            silent_next = True
        else:
            silent_next = False
            if all(c["name"] == "look_into" for c in calls):
                overrides = {"tool_choice": "none"}  # just say "on it"; never start it twice
        for c in calls:
            canned = {
                "look_into": STARTED if acknowledged else STARTED_SAY_ACK,
                "check_progress": 'Still working on: #1 "the weather in Berlin tomorrow" (for 12 seconds so far).',
                "never_mind": 'Stopped working on "the weather in Berlin tomorrow".',
            }
            await rt.tool_output(c["call_id"], canned.get(c["name"], "ok"))
        if silent_next:
            # the closing turn is text-only and never heard; record it but don't count it as speech
            await rt.create_response(**overrides)
            async for ev in rt.events():
                if ev["type"] in ("response.done", "error"):
                    break
            turns.append({"said": "(silent close)", "tool_calls": [], "status": "completed"})
            break
    return turns


async def transcribe_parallel(url: str, wav: Path, realtime: bool, t_end: asyncio.Future,
                              go: asyncio.Event) -> dict:
    """What Harold's transcriber does: same audio, own session, commit once the reply has started."""
    tr = RealtimeClient(url)
    await tr.connect()
    await tr.update_session(type="transcription", audio={"input": {"format": {"type": "audio/pcm", "rate": MIC_RATE},
                                                                   "transcription": {"language": "en"}}})
    await go.wait()  # Harold holds the utterance and sends it once the reply has started
    await stream(tr, wav, False)
    await tr.send("input_audio_buffer.commit")
    async for ev in tr.events():
        if ev["type"] == "conversation.item.input_audio_transcription.completed":
            t0 = await t_end
            await tr.close()
            return {"transcript": ev["transcript"], "transcript_s": round(time.monotonic() - t0, 2)}
        if ev["type"] == "error":
            await tr.close()
            return {"transcript_error": ev["error"]["message"]}
    return {}


async def run_case(url: str, text: str, wav: Path, realtime: bool, save: bool, instructions: str,
                   tools: list[dict], setup: list[Path] = (), transcribe: bool = False) -> dict:
    rt = RealtimeClient(url)
    await rt.connect()
    await rt.update_session(instructions=instructions, tools=tools, output_modalities=["text", "audio"],
                            audio={"input": {"format": {"type": "audio/pcm", "rate": MIC_RATE}}})
    for s_wav in setup:  # earlier turns that give the tested phrase its context
        await stream(rt, s_wav, realtime)
        await converse(rt, s_wav.stem, False)
    t_end: asyncio.Future = asyncio.get_running_loop().create_future()
    global REPLY_STARTED
    REPLY_STARTED = asyncio.Event()
    tr_task = asyncio.create_task(transcribe_parallel(url, wav, realtime, t_end, REPLY_STARTED)) if transcribe else None
    secs = await stream(rt, wav, realtime)
    t_end.set_result(time.monotonic())  # the user stopped talking
    result = {"phrase": text, "input_s": round(secs, 2), "turns": await converse(rt, text, save)}
    REPLY_STARTED.set()  # like Harold: transcribe once the whole reply is generated
    if tr_task:
        result.update(await tr_task)
    await rt.close()
    return result


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8080/v1/realtime")
    ap.add_argument("--model", default=str(ROOT / "models/LFM3-Audio-2B-Q4_K_M.gguf"))
    ap.add_argument("--mmproj", default=str(ROOT / "models/mmproj-LFM3-Audio-2B-Q8_0.gguf"))
    ap.add_argument("--fast", action="store_true", help="send input audio at once instead of in real time")
    ap.add_argument("--save-replies", action="store_true")
    ap.add_argument("--only", type=int, nargs="+", help="run only these cases (0-based)")
    ap.add_argument("--instructions", type=Path, help="file overriding Harold's system prompt")
    ap.add_argument("--tools", nargs="+", help="only offer these tools (default: all of Harold's)")
    ap.add_argument("--transcribe", action="store_true",
                    help="also run Harold's transcription session (needs a server with -np 2)")
    ap.add_argument("--no-rescue", action="store_true", help="disable the forced-tool-call safety net")
    a = ap.parse_args()
    global args_rescue
    args_rescue = not a.no_rescue

    instructions = a.instructions.read_text() if a.instructions else INSTRUCTIONS
    tools = [t for t in TOOLS if not a.tools or t["name"] in a.tools]
    cases = [CASES[i] for i in a.only] if a.only else CASES
    # a case expecting a tool we don't offer should fall back to look_into
    names = {t["name"] for t in tools}
    ok = 0
    for text, expected, *rest in cases:
        if isinstance(expected, str) and expected not in names:
            expected = "look_into"
        wav = synth(text, a.model, a.mmproj)
        setup = [synth(t, a.model, a.mmproj) for t in (rest[0] if rest else [])]
        r = await run_case(a.url, text, wav, not a.fast, a.save_replies, instructions, tools, setup,
                           a.transcribe)
        if setup:
            r["after"] = rest[0]
        # right if the expected tool is called at any point (e.g. status check, then cancel)
        called = [c.split("(")[0] for t in r["turns"] for c in t["tool_calls"]]
        r["expected_tool"] = expected
        options = expected if isinstance(expected, tuple) else (expected,)
        r["tool_ok"] = any((o in called) if o else not called for o in options)
        ok += r["tool_ok"]
        print(json.dumps(r, indent=2), flush=True)
    print(f"\ntool choice correct: {ok}/{len(cases)}")


if __name__ == "__main__":
    asyncio.run(main())
