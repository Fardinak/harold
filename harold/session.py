"""Harold's conversation loop: mic -> VAD -> realtime model -> speaker, with tools for the agent."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from harold.agent import Task, TaskManager
from harold.audio import MIC_RATE, VAD, Mic, Speaker, VADConfig
from harold.realtime import RealtimeClient, decode_audio
from harold.transcriber import Transcriber, asks_to_cancel, try_start

log = logging.getLogger("harold")

# LFM3-Audio is trained on the exact phrase "Respond with function calls, and interleaved text and
# audio.\n\nList of tools:" right before the <tools> block. A persona prompt without it made the
# model promise to look things up without calling a tool (2/5 in scripts/bench.py); with it, 5/5.
# Keep the persona short: it's a 2B model.
# The model parrots whatever words it sees (it said "let me delegate this to the main agent" when the
# tool was called `delegate` and described a "main agent"), so nothing it sees mentions tools,
# tasks, agents or delegating, and tool names read like things a person would say.
INSTRUCTIONS = """You are Harold, a friendly voice assistant. Talk like a person, in one or two \
short sentences. Chat normally for small talk. For anything else, say a few casual words like \
"Sure, one sec." or "Let me find out." and call look_into with the request. Never mention tools, \
tasks or agents. When an answer arrives, tell it to the user naturally.

Respond with function calls, and interleaved text and audio.

List of tools:"""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "look_into",
        "description": "Find out or do what the user asked: questions, facts, the date or time, news, "
        "the web, their files. Returns at once; the answer arrives in a later message.",
        "parameters": {
            "type": "object",
            "properties": {
                "request": {"type": "string", "description": "What the user asked, complete and self-contained."}
            },
            "required": ["request"],
        },
    },
    {
        "type": "function",
        "name": "check_progress",
        "description": "See which of the user's requests are still being worked on.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "never_mind",
        "description": "Stop working on one of the user's requests.",
        "parameters": {
            "type": "object",
            "properties": {"number": {"type": "integer", "description": "Which request, counting from 1; "
                                      "leave out for the most recent one."}},
        },
    },
]

# What the model sees after look_into. When Harold already said something before the call, the
# follow-up turn is closed silently (SILENT_CLOSE); otherwise he says a short acknowledgement.
STARTED = "Started; the answer will arrive in a later message."
STARTED_SAY_ACK = STARTED + ' Tell the user you\'re on it in a few casual words, like "Sure, give me a moment."'


# The 2B model often *says* it will act ("Let me delegate that…") without emitting the call.
# When a reply announces an action like this but has no tool call, Harold forces one.
_PROMISE = re.compile(
    r"\b(let me|let'?s|i'?ll|i will|i'?m going to)\b(?! know)[^.!?]*\b("
    r"delegat\w*|check\w*|look\w*|find\w*|search\w*|get\w*|fetch\w*|ask\w*|pass\w*|hand\w*"
    r")\b|\bmain agent\b"
    # a refusal to a real request ("I can't provide the weather…") should have been a delegation too
    r"|\bi (can'?t|cannot|don'?t have)\b",
    re.IGNORECASE,
)

# "I've stopped looking into the weather" without calling never_mind: forcing a call doesn't work
# (the model re-sent the weather request instead), so Harold cancels the matching request himself.
_STOP = re.compile(r"\b(stopped|stopping|cancell?ed|cancell?ing|called off|i'?ll (stop|cancel)|i will (stop|cancel))\b",
                   re.IGNORECASE)


def claims_stop(said: str) -> bool:
    """A statement (not a question like "want me to stop it?") saying something was stopped."""
    sentences = re.findall(r"[^.!?]+[.!?]?", said)
    return any(_STOP.search(s) and not s.strip().endswith("?") for s in sentences)
RESCUE_NUDGE = "[System: you said you would act but did not call a tool. Call the right tool now.]"
# a follow-up turn that's kept out of the user's ears: text only, no more tools, short
SILENT_CLOSE = {"output_modalities": ["text"], "tool_choice": "none", "max_output_tokens": 32}
RESCUE_CLOSE = SILENT_CLOSE


def promises_action(said: str) -> bool:
    return bool(_PROMISE.search(said))


LOG_DIR = Path(__file__).resolve().parent.parent / "logs"


def conversation_log(who: str, text: str) -> None:
    """Append to logs/conversation-YYYY-MM-DD.log, so you can check later what Harold heard."""
    try:
        LOG_DIR.mkdir(exist_ok=True)
        now = datetime.now()
        with open(LOG_DIR / f"conversation-{now:%Y-%m-%d}.log", "a") as f:
            f.write(f"{now:%H:%M:%S} {who:>6}: {text}\n")
    except OSError as e:
        log.warning("couldn't write the conversation log: %s", e)


def say(prefix: str, text: str = "", end: str = "\n") -> None:
    sys.stdout.write(f"{prefix}{text}{end}")
    sys.stdout.flush()


class Harold:
    def __init__(self, url: str, agent_cmd: list[str], voice: bool, speak: bool,
                 vad_cfg: VADConfig, prebuffer: float, in_dev=None, out_dev=None, mic_gain: float = 0.0,
                 transcribe: bool = True):
        self.url = url
        self.rt = RealtimeClient(url)
        self.transcribe = transcribe  # also get the user's words from a transcription session
        self.transcriber: Transcriber | None = None
        self.tasks = TaskManager(agent_cmd, self._task_finished)
        self.voice = voice  # mic input
        self.speak = speak  # audio output
        self.vad = VAD(vad_cfg)
        self.prebuffer = prebuffer
        self.in_dev, self.out_dev = in_dev, out_dev
        self.mic_gain = mic_gain
        self.mic: Mic | None = None
        self.speaker: Speaker | None = None

        self.responding = False  # a response.create is in flight
        self.user_speaking = False
        self.pending_announcements: list[str] = []
        self._announce_retry = False
        self.idle = asyncio.Event()
        self.idle.set()

        # per-response metrics
        self._t_request = 0.0
        self._t_first_audio = 0.0
        self._audio_bytes = 0
        self._text_open = False
        self._said = ""  # text of the response being generated
        self._kind = "reply"  # what the current response is for, see _request_response
        self._transcript_due = False  # transcribe the user's turn once Harold's reply is generated

    # ---------------------------------------------------------------- setup

    async def run(self) -> None:
        session = await self.rt.connect()
        log.info("connected: model=%s output_rate=%s", session.get("model"), self.rt.output_rate)
        # With tools offered, LFM3-Audio ignores any voice setting and uses its female voice.
        modalities = ["text", "audio"] if self.speak else ["text"]
        await self.rt.update_session(
            instructions=INSTRUCTIONS,
            tools=TOOLS,
            tool_choice="auto",
            output_modalities=modalities,
            audio={"input": {"format": {"type": "audio/pcm", "rate": MIC_RATE}}},
        )
        if self.speak:
            self.speaker = Speaker(self.rt.output_rate, self.out_dev, self.prebuffer)
            self.speaker.start()

        loops = [self._event_loop()]
        if self.voice and self.transcribe:
            self.transcriber = await try_start(self.url, self._on_transcript)
            if self.transcriber:
                loops.append(self.transcriber.run())
        if self.voice:
            self.mic = Mic(asyncio.get_running_loop(), self.in_dev, self.mic_gain)
            self.mic.start()
            loops.append(self._mic_loop())
            say("🎙  Harold is listening. Ctrl+C to quit.")
        else:
            loops.append(self._text_loop())
            say("⌨  Text mode: type to Harold, Ctrl+D to quit.")
        try:
            await asyncio.gather(*loops)
        finally:
            for dev in (self.mic, self.speaker):
                if dev:
                    dev.stop()
            if self.transcriber:
                await self.transcriber.close()
            await self.rt.close()

    # ---------------------------------------------------------------- input

    async def _mic_loop(self) -> None:
        assert self.mic is not None
        while True:
            frame = await self.mic.queue.get()
            # half-duplex: ignore the mic while Harold talks (and briefly after) so he can't hear himself
            if self.responding or self._talking():
                if self.vad.speaking or self.user_speaking:
                    self.vad.reset()
                    self.user_speaking = False
                continue
            kind, frames = self.vad.feed(frame)
            if kind == "start":
                self.user_speaking = True
                self.idle.clear()
                if not self.transcriber:
                    say("👤 …")
            if kind in ("start", "speech"):
                for f in frames:
                    await self.rt.append_audio(f)
                    if self.transcriber:
                        await self.transcriber.append(f)
            elif kind == "end":
                self.user_speaking = False
                # transcribe once Harold has finished generating his reply: run alongside it, the
                # transcription cost ~1 s before his first word, or halved his speaking speed
                self._transcript_due = self.transcriber is not None
                await self._request_response()

    async def _on_transcript(self, text: str) -> None:
        """The user's words, about 2 s after they stopped talking (Harold may already be answering)."""
        say(f"👤 {text}")
        conversation_log("you", text)
        # catch "never mind" from the user's own words; the model rarely calls never_mind itself
        if asks_to_cancel(text) and self.tasks.running():
            task = self.tasks.best_match(text)
            say(f"🛑 {self.tasks.cancel(task.id)}")

    async def _text_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await self.idle.wait()
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                return
            if not line.strip():
                continue
            await self.idle.wait()
            conversation_log("you", line.strip())
            await self.rt.user_text(line.strip())
            await self._request_response()

    async def _request_response(self, kind: str = "reply", **overrides: Any) -> None:
        """kind: reply (answers the user; the only kind checked for empty promises), announce
        (a finished task), after_tool (follow-up to a tool result), forced (rescue call), close."""
        self.responding = True
        self.idle.clear()
        self._kind = kind
        self._t_request = time.monotonic()
        self._t_first_audio = 0.0
        self._audio_bytes = 0
        self._said = ""
        await self.rt.create_response(**overrides)

    # ---------------------------------------------------------------- output

    async def _event_loop(self) -> None:
        async for ev in self.rt.events():
            t = ev.get("type", "")
            if t == "response.created":
                if self.speaker:
                    self.speaker.begin()
            elif t == "response.output_audio.delta":
                pcm = decode_audio(ev)
                if not self._t_first_audio:
                    self._t_first_audio = time.monotonic()
                self._audio_bytes += len(pcm)
                if self.speaker:
                    self.speaker.write(pcm)
            elif t == "response.output_text.delta":
                self._said += ev.get("delta", "")
                if self._kind in ("forced", "close"):
                    continue  # internal bookkeeping turns, not for the user
                if not self._text_open:
                    say("🤖 ", end="")
                    self._text_open = True
                say(ev.get("delta", ""), end="")
            elif t == "response.output_text.done":
                if self._text_open:
                    say("")
                    self._text_open = False
            elif t == "response.done":
                await self._response_done(ev["response"])
            elif t == "error":
                log.error("server error: %s", ev.get("error", {}).get("message"))
                if self.responding:  # a failed response.create won't send response.done
                    self.responding = False
                    self._set_idle()

    def _talking(self) -> bool:
        """Audio still queued or just played (the speaker drains after response.done)."""
        return bool(self.speaker and self.speaker.busy())

    async def _commit_transcript(self) -> None:
        """Transcribe the user's turn once Harold has generated his reply: alongside generation it
        competes for the CPU (cost ~1 s before his first word, or halved his speaking speed)."""
        if self._transcript_due and self.transcriber:
            self._transcript_due = False
            await self.transcriber.commit()

    async def _response_done(self, response: dict[str, Any]) -> None:
        if self._text_open:
            say("")
            self._text_open = False
        if self._kind not in ("forced", "close") and self._said.strip() and "<tool_call>" not in self._said:
            conversation_log("harold", self._said.strip())
        if self.speaker:
            self.speaker.end()
        self._report_metrics(response)

        calls = [o for o in response.get("output", []) if o.get("type") == "function_call"]
        completed = response.get("status") == "completed"
        if calls and completed and self._kind != "close":
            # did Harold already say something ("Sure, one sec.") before calling?
            acknowledged = (self._kind == "forced" or bool(self._said.replace("<tool_call>", "").strip())
                            or self._audio_bytes > 0)
            # tool outputs must come right after the response that asked for them
            for call in calls:
                output = self._run_tool(call.get("name", ""), call.get("arguments") or "{}", acknowledged)
                say(f"🔧 {call.get('name')}({call.get('arguments')}) → {output}")
                await self.rt.tool_output(call.get("call_id", ""), output)
            only_started = all(c.get("name") == "look_into" for c in calls)
            if only_started and acknowledged:
                # nothing new to say until the answer arrives: take the tool result silently
                # (a spoken follow-up here was the robotic "I've started the task…")
                await self._request_response("close", **SILENT_CLOSE)
            elif only_started:
                # only say "on it": a follow-up allowed to call tools re-sent the same request
                await self._request_response("after_tool", tool_choice="none")
            else:
                await self._request_response("after_tool")
            return
        if completed and self._kind == "reply" and claims_stop(self._said) and self.tasks.running():
            task = self.tasks.best_match(self._said)
            say(f"🛑 {self.tasks.cancel(task.id)}")
        elif completed and self._kind == "reply" and promises_action(self._said):
            log.info("reply promised an action without a tool call; forcing one")
            await self.rt.user_text(RESCUE_NUDGE)
            await self._request_response("forced", tool_choice="required", output_modalities=["text"])
            return

        self.responding = False
        self._set_idle()
        # Harold is done generating: now the CPU is free to transcribe what the user said
        await self._commit_transcript()
        await self._announce_pending()

    def _report_metrics(self, response: dict[str, Any]) -> None:
        now = time.monotonic()
        audio_s = self._audio_bytes / 2 / self.rt.output_rate
        wall = now - self._t_request if self._t_request else 0
        parts = [f"kind={self._kind}", f"status={response.get('status')}", f"wall={wall:.1f}s"]
        if self._t_first_audio:
            parts.append(f"first_audio={self._t_first_audio - self._t_request:.2f}s")
        if audio_s:
            gen = now - (self._t_first_audio or self._t_request)
            parts.append(f"audio={audio_s:.1f}s")
            parts.append(f"speed={audio_s / gen:.2f}x realtime" if gen > 0 else "")
        usage = response.get("usage") or {}
        if usage:
            parts.append(f"tokens={usage.get('output_tokens')}")
        log.info("response: %s", " ".join(p for p in parts if p))

    def _set_idle(self) -> None:
        if not self.responding and not self.user_speaking:
            self.idle.set()

    # ---------------------------------------------------------------- tools

    def _run_tool(self, name: str, arguments: str, acknowledged: bool = True) -> str:
        try:
            args = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            return f"Error: arguments were not valid JSON: {arguments}"
        if name == "look_into":
            request = str(args.get("request", "")).strip()
            if not request:
                return "Error: empty request."
            self.tasks.start(request)
            return STARTED if acknowledged else STARTED_SAY_ACK
        if name == "check_progress":
            return self.tasks.spoken_summary()
        if name == "never_mind":
            if args.get("number") is None:  # the model rarely knows numbers: default to the latest
                running = self.tasks.running()
                return self.tasks.cancel(running[-1].id) if running else "Nothing is being worked on."
            try:
                return self.tasks.cancel(int(args.get("number")))
            except (TypeError, ValueError):
                return "Error: number must be a number."
        return f"Error: unknown tool {name}."

    async def _task_finished(self, task: Task) -> None:
        # worded so Harold relays it as his own answer, without "task 1 finished…"
        if task.status == "done":
            msg = (f'[The answer to "{task.request}" is: {task.result}] '
                   "Tell the user naturally, as if you found it yourself.")
        elif task.status == "failed":
            msg = (f'[Finding out "{task.request}" didn\'t work: {task.result}] '
                   "Tell the user briefly and naturally that you couldn't get it.")
        else:
            return
        say(f"📬 task {task.id} {task.status}")
        self.pending_announcements.append(msg)
        await self._announce_pending()

    async def _announce_pending(self) -> None:
        """Speak finished-task results, but only when nobody is talking."""
        if not self.pending_announcements or self._announce_retry:
            return
        if self.responding or self.user_speaking or self._talking():
            # retry shortly; the speaker may still be draining audio after response.done
            self._announce_retry = True

            def retry() -> None:
                self._announce_retry = False
                asyncio.ensure_future(self._announce_pending())

            asyncio.get_running_loop().call_later(0.5, retry)
            return
        msg = self.pending_announcements.pop(0)
        self.responding = True  # claim the turn before awaiting, so nothing else slips in
        self.idle.clear()
        await self.rt.user_text(msg)
        await self._request_response("announce")
