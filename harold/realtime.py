"""Thin async client for llama.cpp's OpenAI-style `/v1/realtime` WebSocket.

Protocol notes (llama.cpp tools/server/server-realtime.cpp, build >= b11960):
- No server-side turn detection: the client decides when the user stopped talking
  and sends `response.create` (which also commits pending audio).
- `instructions`, `tools` and the output voice are fixed once the first audio or
  message has been sent.
- Audio in/out is base64 PCM16 mono. Input rate is set by us (server resamples),
  output rate is reported in `session.created` -> audio.output.format.rate.
- A `function_call_output` must be sent right after the response that made the
  call, before any new audio or message.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, AsyncIterator

import websockets

log = logging.getLogger("harold.rt")


class RealtimeClient:
    def __init__(self, url: str):
        self.url = url
        self.ws: websockets.ClientConnection | None = None
        self.session: dict[str, Any] = {}
        self._send_lock = asyncio.Lock()

    async def connect(self) -> dict[str, Any]:
        self.ws = await websockets.connect(self.url, max_size=None, ping_interval=None)
        ev = json.loads(await self.ws.recv())
        if ev.get("type") != "session.created":
            raise RuntimeError(f"expected session.created, got {ev}")
        self.session = ev["session"]
        return self.session

    @property
    def output_rate(self) -> int:
        return int(self.session.get("audio", {}).get("output", {}).get("format", {}).get("rate") or 24000)

    async def send(self, type: str, **fields: Any) -> None:
        assert self.ws is not None
        if type != "input_audio_buffer.append":
            log.debug(">> %s %s", type, json.dumps(fields)[:300])
        async with self._send_lock:
            await self.ws.send(json.dumps({"type": type, **fields}))

    async def update_session(self, **session: Any) -> None:
        await self.send("session.update", session=session)

    async def append_audio(self, pcm16: bytes) -> None:
        await self.send("input_audio_buffer.append", audio=base64.b64encode(pcm16).decode())

    async def user_text(self, text: str) -> None:
        await self.send(
            "conversation.item.create",
            item={"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]},
        )

    async def tool_output(self, call_id: str, output: str) -> None:
        await self.send(
            "conversation.item.create",
            item={"type": "function_call_output", "call_id": call_id, "output": output},
        )

    async def create_response(self, **response: Any) -> None:
        if response:
            await self.send("response.create", response=response)
        else:
            await self.send("response.create")

    async def cancel_response(self) -> None:
        await self.send("response.cancel")

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        assert self.ws is not None
        async for raw in self.ws:
            ev = json.loads(raw)
            t = ev.get("type", "")
            if t not in ("response.output_audio.delta", "response.output_text.delta",
                         "response.function_call_arguments.delta"):
                log.debug("<< %s", json.dumps(ev)[:300])
            yield ev

    async def close(self) -> None:
        if self.ws is not None:
            await self.ws.close()


def decode_audio(ev: dict[str, Any]) -> bytes:
    return base64.b64decode(ev["delta"])
