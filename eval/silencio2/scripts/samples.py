"""Write samples of every bundled voice, a tag showcase, and each voice's pitch (to guess male/female).

    uv run python -I scripts/samples.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from silencio2 import EMOTIONS, SOUNDS, Silencio2TTS  # noqa: E402

OUT = HERE / "out" / "samples"
SEED = 7

VOICE_LINE = ("Hi, I'm Harold. I looked into it: the weather in Berlin tomorrow is cloudy, "
              "with a high of six degrees. Not great, but it won't rain. [sigh]")
TAGGED_LINE = "<happy> Good news, the build passed! [laugh] <sad> Sadly, the deploy still failed."

SHOWCASE = {
    "sound_laugh": "That's the funniest thing I've heard all week. [laugh]",
    "sound_sigh": "What a long day. [sigh] Let's get this done.",
    "sound_gasp": "[gasp] You found it? Already?",
    "sound_cough": "Excuse me. [cough] Where was I?",
    "sound_clear_throat": "[clear_throat] Right. Here's the summary.",
    "emotion_none": "I checked your calendar, and you have three meetings tomorrow.",
    **{f"emotion_{e}": f"<{e}> I checked your calendar, and you have three meetings tomorrow." for e in EMOTIONS},
}


def median_f0(wav, sr, fmin=60, fmax=400):
    """Median pitch (Hz) of voiced 40 ms frames, by autocorrelation. Rough, but enough to split male/female."""
    n, hop = int(0.04 * sr), int(0.01 * sr)
    lo, hi = int(sr / fmax), int(sr / fmin)
    rms_all = np.sqrt(np.mean(wav ** 2))
    f0s = []
    for i in range(0, len(wav) - n, hop):
        x = wav[i:i + n] - wav[i:i + n].mean()
        if np.sqrt(np.mean(x ** 2)) < 0.5 * rms_all:
            continue
        ac = np.correlate(x, x, "full")[n - 1:]
        if ac[0] <= 0:
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.5:
            f0s.append(sr / lag)
    return float(np.median(f0s)) if f0s else float("nan")


def main():
    torch.set_num_threads(1)
    tts = Silencio2TTS.from_pretrained(str(VENDOR), device="cpu")
    torch.set_num_threads(1)
    sr = tts.sample_rate
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for v in tts.voices:
        ref, ref_sr = sf.read(VENDOR / "voices" / f"{v}.wav", dtype="float32")
        wav = tts.generate(VOICE_LINE, voice=v, seed=SEED).numpy()
        sf.write(OUT / f"voice_{v}.wav", wav, sr)
        sf.write(OUT / f"voice_{v}_tagged.wav", tts.generate(TAGGED_LINE, voice=v, seed=SEED).numpy(), sr)
        info[v] = {"ref_f0_hz": round(median_f0(ref, ref_sr)), "gen_f0_hz": round(median_f0(wav, sr)),
                   "ref_s": round(len(ref) / ref_sr, 1)}
        print(v, info[v], flush=True)
    # tag showcase on the lowest-pitched (most likely male) and highest-pitched voices
    by_pitch = sorted(info, key=lambda v: info[v]["gen_f0_hz"])
    for v in (by_pitch[0], by_pitch[-1]):
        for name, text in SHOWCASE.items():
            sf.write(OUT / f"tags_{v}_{name}.wav", tts.generate(text, voice=v, seed=SEED).numpy(), sr)
    (HERE / "out" / "voices.json").write_text(json.dumps(info, indent=1))
    print("showcase voices:", by_pitch[0], by_pitch[-1])


if __name__ == "__main__":
    assert set(SOUNDS) == {"laugh", "sigh", "gasp", "cough", "clear_throat"}
    main()
