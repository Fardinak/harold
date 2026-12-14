"""Which inputs make Silencio-2 miss end-of-speech and pad to the length cap? Counts runaway takes per variant."""
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import torch  # noqa: E402
from silencio2 import Silencio2TTS  # noqa: E402


class Count(logging.Handler):
    n = 0

    def emit(self, record):
        if "without EOS" in record.getMessage():
            Count.n += 1


logging.getLogger("silencio2.core.models.tts_model").addHandler(Count())

VARIANTS = {
    "full": "Hi, I'm Harold. I looked into it: the weather in Berlin tomorrow is cloudy, with a high of six degrees. [sigh] Not great, but it won't rain.",
    "no_tag": "Hi, I'm Harold. I looked into it: the weather in Berlin tomorrow is cloudy, with a high of six degrees. Not great, but it won't rain.",
    "no_colon": "Hi, I'm Harold. I looked into it. The weather in Berlin tomorrow is cloudy, with a high of six degrees. [sigh] Not great, but it won't rain.",
    "s1": "Hi, I'm Harold.",
    "s2": "I looked into it: the weather in Berlin tomorrow is cloudy, with a high of six degrees.",
    "s3": "[sigh] Not great, but it won't rain.",
    "s3_end": "Not great, but it won't rain. [sigh]",
}

torch.set_num_threads(1)
tts = Silencio2TTS.from_pretrained(str(VENDOR), device="cpu")
torch.set_num_threads(1)
voices = sys.argv[1:] or ["1320", "260", "5639", "7727" if False else "7127"]
SEEDS = range(4)
for name, text in VARIANTS.items():
    print(name, [c for _, c in tts.chunks(text)])
    row = []
    for v in voices:
        bad = 0
        for s in SEEDS:
            Count.n = 0
            wav = tts.generate(text, voice=v, seed=s, normalize=False)
            bad += Count.n > 0
        row.append(f"{v}:{bad}/{len(SEEDS)}")
    print(f"  runaway takes: {' '.join(row)}", flush=True)
