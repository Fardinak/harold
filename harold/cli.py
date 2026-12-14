"""harold [--text] [--no-speak] ... — talk to Harold."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os

from harold.agent import TaskManager
from harold.audio import VADConfig
from harold.session import Harold


async def mic_check(cfg: VADConfig, device, gain_db: float) -> None:
    """Live meter: level, noise floor, and when the VAD would open/close your turn."""
    import sys

    from harold.audio import VAD, Mic

    mic = Mic(asyncio.get_running_loop(), device, gain_db)
    vad = VAD(cfg)
    mic.start()
    print("Talk and watch the bar. Speech should rise well above 'floor'; Ctrl+C to stop.")
    n = 0
    while True:
        kind, _ = vad.feed(await mic.queue.get())
        if kind in ("start", "end"):
            sys.stdout.write("\n" + ("▶ turn started" if kind == "start" else "■ turn ended") + "\n")
        n += 1
        if n % 5 == 0:  # ~10 updates a second
            level = vad.level_db
            bar = "█" * max(0, int((level + 90) / 2))
            thresh = max(vad.floor_db + cfg.margin_db, cfg.min_db)
            state = "SPEECH" if vad.speaking else "      "
            clip = f" CLIPPING x{mic.clipped}" if mic.clipped else ""
            sys.stdout.write(f"\r{level:6.1f} dB  floor {vad.floor_db:6.1f}  trigger >{thresh:6.1f}  {state} {bar:<45}{clip}")
            sys.stdout.flush()


def main() -> None:
    p = argparse.ArgumentParser(prog="harold", description="Live voice front end for your agent.")
    p.add_argument("--url", default=os.environ.get("HAROLD_URL", "ws://127.0.0.1:8080/v1/realtime"),
                   help="llama.cpp realtime endpoint (env HAROLD_URL)")
    p.add_argument("--text", action="store_true", help="type instead of talking (good for testing tools)")
    p.add_argument("--no-speak", action="store_true", help="text replies only, no audio output")
    p.add_argument("--agent-cmd", default=os.environ.get("HAROLD_AGENT_CMD"),
                   help="command that gets a request on stdin and prints the answer "
                        "(env HAROLD_AGENT_CMD; default: claude -p --model haiku ...)")
    p.add_argument("--no-transcript", action="store_true",
                   help="don't transcribe what you say (saves CPU; loses the log and 'never mind' detection)")
    p.add_argument("--prebuffer", type=float, default=0.8,
                   help="seconds of reply audio to queue before playing; raise it if speech stutters")
    p.add_argument("--vad-margin", type=float, default=8.0, help="dB above noise floor that counts as speech")
    p.add_argument("--vad-end-ms", type=int, default=800, help="silence that ends your turn")
    p.add_argument("--mic-gain", type=float, default=float(os.environ.get("HAROLD_MIC_GAIN", 24)),
                   help="dB of boost on the mic (env HAROLD_MIC_GAIN; default 24 for the very quiet T2 "
                        "internal mic, use ~0 for a normal mic or headset)")
    p.add_argument("--input-device", default=None, help="sounddevice input (name or index)")
    p.add_argument("--output-device", default=None, help="sounddevice output (name or index)")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--mic-check", action="store_true",
                   help="show the live mic level and what the voice detector does, no server needed")
    p.add_argument("-v", "--verbose", action="store_true", help="log protocol events")
    a = p.parse_args()

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("websockets").setLevel(logging.WARNING)

    if a.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    dev = lambda d: int(d) if d is not None and d.isdigit() else d  # noqa: E731
    vad_cfg = VADConfig(margin_db=a.vad_margin, end_ms=a.vad_end_ms)
    if a.mic_check:
        try:
            asyncio.run(mic_check(vad_cfg, dev(a.input_device), a.mic_gain))
        except KeyboardInterrupt:
            print()
        return

    harold = Harold(
        url=a.url,
        agent_cmd=TaskManager.parse_cmd(a.agent_cmd),
        voice=not a.text,
        speak=not a.no_speak,
        vad_cfg=vad_cfg,
        prebuffer=a.prebuffer,
        in_dev=dev(a.input_device),
        mic_gain=a.mic_gain,
        transcribe=not a.no_transcript,
        out_dev=dev(a.output_device),
    )
    try:
        asyncio.run(harold.run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
