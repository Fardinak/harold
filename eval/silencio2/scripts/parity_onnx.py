"""Check the ONNX graphs against the original PyTorch generator, with the same noise injected into both.

    uv run python -I scripts/parity_onnx.py [--dump DIR]

--dump writes the token ids, the noise and the reference latents/audio, for the Rust runner to compare against.
"""
import argparse
import json
import math
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
import torch  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402
from silencio2 import Silencio2TTS  # noqa: E402
from silencio2.core.models.text_chunking import prepare_text_prompt  # noqa: E402

ONNX = HERE / "onnx"
CASES = [
    ("7127", "<happy> Good news, the build passed on the first try! [laugh]"),
    ("3575", "I looked into it. Tomorrow in Berlin it's cloudy, with a high of six degrees."),
]


def reference(tts, voice, text, noise):
    """The original streaming generator, with its noise replaced by `noise` rows in order."""
    m = tts.model
    i = [0]
    real = torch.nn.init.normal_

    def fake(t, mean=0.0, std=1.0):
        t.copy_(torch.from_numpy(noise[i[0]]).view_as(t) * std)
        i[0] += 1
        return t

    torch.nn.init.normal_ = fake
    try:
        prepared, guess = prepare_text_prompt(text, m.pad_with_spaces_for_short_inputs, m.remove_semicolons,
                                              m.append_terminal_punctuation, m.capitalize_first_letter,
                                              m.replace_characters)
        latents = []
        audio = list(m._generate_audio_stream_short_text(
            model_state=tts.voice(voice), text_to_generate=prepared, frames_after_eos=guess + 2,
            copy_state=True, stop=threading.Event(), latents_out=latents))
    finally:
        torch.nn.init.normal_ = real
    return prepared, guess, torch.cat(latents, 1)[0].numpy(), torch.cat(audio).numpy()


def onnx_generate(sess, meta, tokens, voice_kv, noise, frames_after_eos):
    L, H, D, S = meta["layers"], meta["heads"], meta["head_dim"], meta["s_max"]
    kc = np.zeros((L, 1, H, S, D), np.float32)
    vc = np.zeros_like(kc)
    n = voice_kv["k"].shape[3]
    kc[:, :, :, :n] = voice_kv["k"]
    vc[:, :, :, :n] = voice_kv["v"]
    def cache_feeds():  # one input per layer: k0..k{L-1}, v0..v{L-1}
        return {**{f"k{i}": kc[i] for i in range(L)}, **{f"v{i}": vc[i] for i in range(L)}}

    T = tokens.shape[0]
    padded = np.full(meta["prefill_tokens"], tokens[-1], np.int64)  # fixed length; attention is causal, so
    padded[:T] = tokens                                               # the padding never reaches the real tokens
    k_new, v_new = sess["prefill"].run(None, {"tokens": padded[None], "n_past": np.array([n], np.int64), **cache_feeds()})
    k_new, v_new = k_new[:, :, :, :T], v_new[:, :, :, :T]
    kc[:, :, :, n:n + T] = k_new
    vc[:, :, :, n:n + T] = v_new
    n += T
    max_gen = math.ceil((T / meta["tokens_per_second_estimate"] + meta["gen_seconds_padding"]) * meta["frame_rate"])
    std = math.sqrt(meta["temp"])
    latent, bos = np.zeros((1, 32), np.float32), np.ones(1, np.float32)
    lat_out, eos_step = [], None
    for step in range(max_gen):
        nxt, eos, k_new, v_new = sess["step"].run(None, {
            "latent": latent, "is_bos": bos, "noise": (noise[step + 1] * std)[None]  # noise[0] goes to the text prefill's unused sample
            .astype(np.float32),
            "n_past": np.array([n], np.int64), **cache_feeds()})
        kc[:, :, :, n:n + 1] = k_new
        vc[:, :, :, n:n + 1] = v_new
        n += 1
        if eos[0, 0] > meta["eos_threshold"] and eos_step is None and step >= meta["min_frames_before_eos"]:
            eos_step = step
        if eos_step is not None and step >= eos_step + frames_after_eos:
            break
        lat_out.append(nxt)
        latent, bos = nxt, np.zeros(1, np.float32)
    # decode
    mm = meta["mimi"]
    kw = np.zeros((mm["layers"], 1, mm["heads"], mm["window"], mm["head_dim"]), np.float32)
    vw = np.zeros_like(kw)
    pw = np.full(mm["window"], -1, np.int64)
    states = [np.zeros(s, np.float32) for s in mm["states"]]
    names = [i.name for i in sess["mimi"].get_inputs()]
    audio = []
    for j, lat in enumerate(lat_out):
        feeds = {"latent": lat[None], "k_win": kw, "v_win": vw, "pos_win": pw,
                 "pos0": np.array([j * mm["frames_per_latent"]], np.int64)}
        feeds.update({k: s for k, s in zip(names[5:], states)})
        out = sess["mimi"].run(None, feeds)
        audio.append(out[0].reshape(-1))
        kw, vw, pw, states = out[1], out[2], out[3], out[4:]
    return np.concatenate(lat_out, 0), np.concatenate(audio)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path)
    a = ap.parse_args()
    meta = json.loads((ONNX / "meta.json").read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = {k: ort.InferenceSession(str(ONNX / f), so) for k, f in
            [("prefill", "flow_prefill.onnx"), ("step", "flow_step.onnx"), ("mimi", "mimi_decode.onnx")]}
    tts = Silencio2TTS.from_pretrained(str(VENDOR), device="cpu")
    torch.set_num_threads(1)
    for v, _ in CASES:
        tts.voice(v)  # cache the voice prompts first: computing one also draws noise
    sp = tts.model.flow_lm.conditioner.tokenizer.sp
    rng = np.random.default_rng(0)
    results = []
    for ci, (voice, raw) in enumerate(CASES):
        noise = rng.standard_normal((400, 32)).astype(np.float32)
        # the wrapper's stream() puts "<emotion> " in front of each chunk; do the same for case texts
        tag, body = (raw.split(" ", 1) if raw.startswith("<") else (None, raw))
        text = f"{tag} {body}" if tag else body
        prepared, guess, ref_lat, ref_audio = reference(tts, voice, text, noise)
        tokens = np.array(sp.encode(prepared, out_type=int), np.int64)
        lat, audio = onnx_generate(sess, meta, tokens, load_file(ONNX / "voices" / f"{voice}.safetensors"), noise, guess + 2)
        n = min(len(ref_lat), len(lat))
        r = {"voice": voice, "text": prepared, "tokens": len(tokens), "frames_ref": len(ref_lat), "frames_onnx": len(lat),
             "latent_max_abs_diff": float(np.abs(ref_lat[:n] - lat[:n]).max()),
             "audio_max_abs_diff": float(np.abs(ref_audio[:min(len(ref_audio), len(audio))] - audio[:min(len(ref_audio), len(audio))]).max()),
             "audio_ref_peak": float(np.abs(ref_audio).max()),
             "per_frame_diff": [round(float(d), 4) for d in np.abs(ref_lat[:n] - lat[:n]).max(1)]}
        results.append(r)
        print(json.dumps(r), flush=True)
        if a.dump:
            a.dump.mkdir(parents=True, exist_ok=True)
            np.save(a.dump / f"case{ci}_tokens.npy", tokens)
            np.save(a.dump / f"case{ci}_noise.npy", noise)
            np.save(a.dump / f"case{ci}_latents.npy", ref_lat)
            np.save(a.dump / f"case{ci}_audio.npy", ref_audio)
            (a.dump / f"case{ci}.json").write_text(json.dumps({"voice": voice, "prepared": prepared,
                                                                "frames_after_eos": guess + 2}))


if __name__ == "__main__":
    main()
