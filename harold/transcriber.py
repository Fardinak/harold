"""What the user actually said: a second realtime session on the same server, in transcription mode.

The same LFM3-Audio model does the ASR (no second model). It needs its own server slot
(`-np 2` in serve.sh). The user's audio is held and transcribed after Harold has generated his reply,
so the two never compete for the CPU: the transcript arrives ~2-3 s after Harold's reply.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Awaitable, Callable

from harold.audio import MIC_RATE
from harold.realtime import RealtimeClient

log = logging.getLogger("harold.asr")

# The user asking to drop something. Checked on the user's own words, so it works even when the
# model says "OK, let's move on" without calling never_mind.
_CANCEL = re.compile(
    r"\b(never ?mind|forget (it|that|about)|don'?t bother|scratch that|call (it|that) off|"
    r"cancel|stop (that|it|this|looking|searching|working|the))\b",
    re.IGNORECASE,
)


def asks_to_cancel(transcript: str) -> bool:
    return bool(_CANCEL.search(transcript))


class Transcriber:
    def __init__(self, url: str, on_transcript: Callable[[str], Awaitable[None]], language: str = "en"):
        self.rt = RealtimeClient(url)
        self.on_transcript = on_transcript
        self.language = language
        self.ready = False
        self._buf: list[bytes] = []  # the current utterance, held until commit

    async def start(self) -> None:
        await self.rt.connect()
        await self.rt.update_session(
            type="transcription",
            audio={"input": {"format": {"type": "audio/pcm", "rate": MIC_RATE},
                             "transcription": {"language": self.language}}},
        )
        self.ready = True

    async def append(self, pcm16: bytes) -> None:
        # held back instead of streamed: encoding it now would run alongside the conversation
        # session's encoding while the user talks, and cost Harold ~1 s before his first word
        if self.ready:
            self._buf.append(pcm16)

    async def commit(self) -> None:
        """Send the held utterance and transcribe it (Harold calls this once his reply is generated)."""
        if not self.ready or not self._buf:
            return
        audio, self._buf = b"".join(self._buf), []
        step = 32000  # 1 s chunks
        for i in range(0, len(audio), step):
            await self.rt.append_audio(audio[i:i + step])
        await self.rt.send("input_audio_buffer.commit")

    async def run(self) -> None:
        async for ev in self.rt.events():
            t = ev.get("type", "")
            if t == "conversation.item.input_audio_transcription.completed":
                text = (ev.get("transcript") or "").strip()
                if text:
                    await self.on_transcript(text)
            elif t == "error":
                log.error("transcription error: %s", ev.get("error", {}).get("message"))

    async def close(self) -> None:
        await self.rt.close()


async def try_start(url: str, on_transcript: Callable[[str], Awaitable[None]]) -> Transcriber | None:
    """Open the transcription session, or explain why not (e.g. a server started with -np 1)."""
    tr = Transcriber(url, on_transcript)
    try:
        await asyncio.wait_for(tr.start(), 10)
        return tr
    except Exception as e:  # noqa: BLE001 - transcripts are optional, Harold works without them
        log.warning("no transcripts (%s: %s); restart the server with ./serve.sh (needs -np 2)",
                    type(e).__name__, e)
        return None
