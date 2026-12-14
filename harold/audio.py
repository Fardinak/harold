"""Microphone, speaker and a small energy-based voice activity detector."""

from __future__ import annotations

import asyncio
import collections
import threading
import time
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

MIC_RATE = 16000  # LFM3-Audio's encoder rate, so the server doesn't need to resample
FRAME_MS = 20
FRAME_SAMPLES = MIC_RATE * FRAME_MS // 1000


class Mic:
    """Pushes 20 ms PCM16 frames into an asyncio queue, DC-blocked and boosted by `gain_db`.

    Captures float32 so a very quiet mic keeps its detail: the T2 internal mic speaks at about
    -80..-65 dBFS, only a few steps of a 16-bit sample, so boosting after int16 would only
    amplify rounding noise. The gain is applied before the VAD and before the model hears it.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, device: str | int | None = None, gain_db: float = 0.0):
        self.queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=500)
        self._loop = loop
        self.gain = 10 ** (gain_db / 20)
        self._dc = 0.0  # running DC estimate (one-pole high-pass, ~5 Hz corner)
        self.clipped = 0  # frames that hit full scale after gain, for --mic-check

        def cb(indata, frames, t, status):  # runs on the PortAudio thread
            x = np.frombuffer(indata, dtype=np.float32).astype(np.float64)
            out = np.empty_like(x)
            dc, a = self._dc, 0.998
            for i, v in enumerate(x):  # 320 samples per frame, cheap enough in Python
                dc = a * dc + (1 - a) * v
                out[i] = v - dc
            self._dc = dc
            out *= self.gain
            if np.abs(out).max() >= 1.0:
                self.clipped += 1
            pcm = (np.clip(out, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            loop.call_soon_threadsafe(self._put, pcm)

        self.stream = sd.RawInputStream(
            samplerate=MIC_RATE, channels=1, dtype="float32", blocksize=FRAME_SAMPLES, device=device, callback=cb
        )

    def _put(self, data: bytes) -> None:
        if self.queue.full():
            self.queue.get_nowait()  # drop the oldest frame rather than block the audio thread
        self.queue.put_nowait(data)

    def start(self) -> None:
        self.stream.start()

    def stop(self) -> None:
        self.stream.stop()
        self.stream.close()


class Speaker:
    """Plays PCM16 mono pushed with `write`; `flush` drops whatever hasn't played yet."""

    def __init__(self, rate: int, device: str | int | None = None, prebuffer: float = 0.0):
        self.rate = rate
        self.prebuffer = prebuffer  # seconds to queue before playing, hides a model slower than real time
        self.holding = False
        self._buf = bytearray()
        self._lock = threading.Lock()
        self.last_sound = 0.0  # monotonic time of the last non-silent block played

        def cb(outdata, frames, t, status):
            n = frames * 2
            with self._lock:
                if self.holding:
                    chunk = b""
                else:
                    chunk = bytes(self._buf[:n])
                    del self._buf[:n]
            if chunk:
                self.last_sound = time.monotonic()
            outdata[: len(chunk)] = chunk
            if len(chunk) < n:
                outdata[len(chunk):] = b"\x00" * (n - len(chunk))

        self.stream = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16", device=device, callback=cb)

    def start(self) -> None:
        self.stream.start()

    def begin(self) -> None:
        """A new response starts: hold playback until `prebuffer` seconds are queued."""
        with self._lock:
            self.holding = self.prebuffer > 0

    def end(self) -> None:
        """The response is complete: play whatever is queued."""
        with self._lock:
            self.holding = False

    def write(self, pcm16: bytes) -> None:
        with self._lock:
            self._buf.extend(pcm16)
            if self.holding and len(self._buf) / 2 / self.rate >= self.prebuffer:
                self.holding = False

    def flush(self) -> None:
        with self._lock:
            self._buf.clear()
            self.holding = False

    def pending_seconds(self) -> float:
        with self._lock:
            return len(self._buf) / 2 / self.rate

    def busy(self, tail: float = 0.4) -> bool:
        """True while audio is queued or played within the last `tail` seconds (room echo)."""
        return self.pending_seconds() > 0 or (time.monotonic() - self.last_sound) < tail

    def stop(self) -> None:
        self.stream.stop()
        self.stream.close()


@dataclass
class VADConfig:
    margin_db: float = 8.0  # how far above the noise floor counts as speech
    min_db: float = -48.0  # never trigger below this level, even in a silent room
    start_ms: int = 200  # speech needed before a turn opens (filters clicks and coughs)
    end_ms: int = 800  # silence that closes the turn
    preroll_ms: int = 300  # audio kept from before the trigger, so first syllables aren't cut


class VAD:
    """Energy VAD with an adaptive noise floor.

    feed() returns ("start", [frames...]) when a turn opens (pre-roll included),
    ("speech", [frame]) while it lasts, ("end", []) when it closes, else (None, []).
    """

    def __init__(self, cfg: VADConfig | None = None):
        self.cfg = cfg or VADConfig()
        self.floor_db = -60.0
        self.speaking = False
        self._voiced = 0
        self._silent = 0
        n_pre = self.cfg.preroll_ms // FRAME_MS + self.cfg.start_ms // FRAME_MS
        self._pre: collections.deque[bytes] = collections.deque(maxlen=n_pre)
        self.level_db = -100.0

    @staticmethod
    def frame_db(frame: bytes) -> float:
        """Level of the frame in dBFS, ignoring DC offset (the T2 mic has a constant one at -43 dB
        that would otherwise read as permanent sound)."""
        x = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
        if not x.size:
            return -100.0
        x = x - x.mean()
        return 20 * np.log10(float(np.sqrt(np.mean(x * x))) + 1e-9)

    def reset(self) -> None:
        self.speaking = False
        self._voiced = self._silent = 0
        self._pre.clear()

    def feed(self, frame: bytes) -> tuple[str | None, list[bytes]]:
        db = self.level_db = self.frame_db(frame)
        voiced = db > max(self.floor_db + self.cfg.margin_db, self.cfg.min_db)

        if not self.speaking:
            # track the noise floor only while nobody talks: fast down, slow up
            a = 0.2 if db < self.floor_db else 0.01
            self.floor_db += a * (db - self.floor_db)
            self._pre.append(frame)
            self._voiced = self._voiced + 1 if voiced else max(0, self._voiced - 1)
            if self._voiced * FRAME_MS >= self.cfg.start_ms:
                self.speaking, self._silent = True, 0
                frames = list(self._pre)
                self._pre.clear()
                return "start", frames
            return None, []

        self._silent = 0 if voiced else self._silent + 1
        if self._silent * FRAME_MS >= self.cfg.end_ms:
            self.reset()
            return "end", []
        return "speech", [frame]
