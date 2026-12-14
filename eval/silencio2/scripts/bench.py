"""Benchmark Silencio-2 on this CPU: load cost, RAM, CPU use, time to first audio, speed.

Run one configuration per process so RAM numbers are clean:
    uv run python -I scripts/bench.py --threads 4 [--int8] --out out/bench-fp32-t4.json
"""
import argparse
import json
import os
import resource
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import psutil  # noqa: E402

PROC = psutil.Process()

# (name, text): short / medium / long replies, plus tagged lines like Claude would send
TEXTS = [
    ("short", "Sure, give me a moment."),
    ("medium", "I looked into it. The weather in Berlin tomorrow is cloudy, with a high of six degrees."),
    ("long", "Here's what I found. The package was shipped on Monday and it's currently in Frankfurt. "
             "The carrier says it should arrive on Thursday afternoon, but they've had some delays this week, "
             "so Friday is possible too. I'll keep an eye on it if you like."),
    ("tagged", "<happy> Good news, the build passed! [laugh] <sad> Sadly, the deploy still failed. [sigh]"),
]


def rss_mb():
    return PROC.memory_info().rss / 2**20


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def cpu_s():
    t = PROC.cpu_times()
    return t.user + t.system


class CpuSampler:
    """Samples this process's CPU% (100 = one core) every 100 ms."""

    def __init__(self):
        self.samples, self._stop = [], threading.Event()
        PROC.cpu_percent(None)
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(0.1):
            self.samples.append(PROC.cpu_percent(None))

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--voice", default="260")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    res = {"threads": a.threads, "int8": a.int8, "voice": a.voice, "cpu": psutil.cpu_count(),
           "loadavg_before": os.getloadavg(), "rss_python_mb": rss_mb()}

    t0, c0 = time.perf_counter(), cpu_s()
    import torch
    from silencio2 import Silencio2TTS
    res["rss_after_import_mb"] = rss_mb()
    tts = Silencio2TTS.from_pretrained(str(VENDOR), device="cpu", quantize=a.int8)
    torch.set_num_threads(a.threads)  # from_pretrained sets min(4, cpus); override after
    res["load_s"] = time.perf_counter() - t0
    res["load_cpu_s"] = cpu_s() - c0
    res["rss_after_load_mb"] = rss_mb()

    t0 = time.perf_counter()
    tts.voice(a.voice)
    res["voice_prompt_s"] = time.perf_counter() - t0
    res["rss_after_voice_mb"] = rss_mb()

    sr = tts.sample_rate
    list(tts.stream("Warm up.", voice=a.voice, seed=0))  # first call pays one-time costs

    runs = []
    for name, text in TEXTS:
        for rep in range(a.reps):
            n, first, chunks = 0, None, 0
            c0 = cpu_s()
            with CpuSampler() as cs:
                t0 = time.perf_counter()
                for chunk in tts.stream(text, voice=a.voice, seed=rep):
                    if first is None:
                        first = time.perf_counter() - t0
                    n += chunk.numel()
                    chunks += 1
                wall = time.perf_counter() - t0
            cpu = cpu_s() - c0
            audio = n / sr
            runs.append({
                "text": name, "rep": rep, "audio_s": round(audio, 3), "wall_s": round(wall, 3),
                "first_audio_s": round(first, 3), "chunks": chunks,
                "rtf": round(wall / audio, 4), "x_realtime": round(audio / wall, 2),
                "cpu_s": round(cpu, 3), "avg_cores": round(cpu / wall, 2),
                "peak_cpu_pct": max(cs.samples, default=0),
            })
            print(json.dumps(runs[-1]), flush=True)

    res["runs"] = runs
    res["rss_end_mb"] = rss_mb()
    res["peak_rss_mb"] = peak_rss_mb()
    res["loadavg_after"] = os.getloadavg()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
