"""More samples with the selected voices: Harold-style lines, every tag, and a few seeds for the tagged ones.

    uv run python -I scripts/samples_selected.py   # -> out/selected/<gender>_<voice>/*.wav
"""
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from silencio2 import EMOTIONS, SOUNDS, Silencio2TTS  # noqa: E402

SELECTED = {"male": "7127", "female": "3575"}
OUT = HERE / "out" / "selected"

# what Harold actually says; sound tags only at the end of a sentence (see README, runaway takes)
LINES = {
    "ack": "Sure, give me a moment.",
    "ack_lookup": "Got it. I'll look into that and let you know.",
    "result_weather": "I looked into it. Tomorrow in Berlin it's cloudy, with a high of six degrees. Not great, but it won't rain.",
    "result_package": "Your package is in Frankfurt. It should arrive on Thursday afternoon, but Friday is possible too.",
    "progress": "I'm still working on two things: the flight prices, and the summary of that article.",
    "cancelled": "Okay, I've stopped looking into the train times.",
    "error": "Sorry, I couldn't reach that website. Do you want me to try a different source?",
    "long": ("Here's the short version. The meeting moved to Wednesday at three. Sarah can't make it, "
             "so she asked you to send her the notes afterwards. Also, the room changed: it's now on the second floor."),
    "tag_good_news": "<happy> Good news, the build passed on the first try! [laugh]",
    "tag_bad_news": "<sad> The deploy failed again. [sigh] I'll check the logs.",
    "tag_surprise": "<surprised> Wait, it's already done? That was fast. [gasp]",
    "tag_mixed": "<happy> The tests all pass! [laugh] <sad> But the benchmark got slower. [sigh]",
    "tag_whisper": "<whisper> It's late, so I'll keep this short.",
    "tag_angry": "<angry> That's the third time the server has crashed today.",
    "tag_fear": "<fear> Your disk is almost full. Only two gigabytes are left.",
    "tag_clear_throat": "Right, here's the summary. [clear_throat]",
    "tag_cough": "Sorry about that. [cough]",
}
SEEDS = (7, 11, 23)  # tagged lines: three takes, since delivery varies between takes


class Count(logging.Handler):
    n = 0

    def emit(self, record):
        if "without EOS" in record.getMessage():
            Count.n += 1


def main():
    logging.getLogger("silencio2.core.models.tts_model").addHandler(Count())
    tts = Silencio2TTS.from_pretrained(str(VENDOR), device="cpu")
    torch.set_num_threads(1)
    sr = tts.sample_rate
    report = {}
    for gender, voice in SELECTED.items():
        d = OUT / f"{gender}_{voice}"
        d.mkdir(parents=True, exist_ok=True)
        for name, text in LINES.items():
            for seed in (SEEDS if name.startswith("tag_") else SEEDS[:1]):
                Count.n = 0
                wav = tts.generate(text, voice=voice, seed=seed).numpy()
                f = d / f"{name}_s{seed}.wav"
                sf.write(f, wav, sr)
                report[str(f.relative_to(HERE))] = {"s": round(len(wav) / sr, 2), "runaway": Count.n > 0}
                print(f.name, report[str(f.relative_to(HERE))], flush=True)
    (OUT / "index.json").write_text(json.dumps({"selected": SELECTED, "lines": LINES, "files": report}, indent=1))
    print("runaways:", sum(r["runaway"] for r in report.values()), "of", len(report))


if __name__ == "__main__":
    assert set(SOUNDS) >= {"laugh", "sigh", "gasp", "cough", "clear_throat"} and "whisper" in EMOTIONS
    main()
