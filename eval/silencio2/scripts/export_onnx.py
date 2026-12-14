"""Export Silencio-2 as four stateless ONNX graphs plus precomputed voice caches, for tract (Rust).

    uv run python -I scripts/export_onnx.py      # -> onnx/

The PyTorch code keeps its streaming state in dicts it writes in place, with Python ints for cache offsets,
which does not export. These wrappers reuse the same weights but take every piece of state as an input and
return the new state as an output:

  flow_prefill.onnx  tokens[1,T] + KV cache[L,1,H,S,D] + n_past  -> new K/V for the T positions
  flow_step.onnx     latent[1,32] + is_bos + noise[1,32] + KV cache + n_past -> next latent, EOS logit, new K/V
  mimi_decode.onnx   latent[1,1,32] + conv states + attention window -> 1920 samples (80 ms) + new states
  voices/<id>.safetensors   the flow LM's KV cache after the voice prompt (so Rust needs no audio encoder)

The caller owns the flow LM cache: it writes the returned K/V at n_past and advances n_past.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor"
sys.path.insert(0, str(VENDOR))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from silencio2 import Silencio2TTS  # noqa: E402
from silencio2.core.modules.conv import StreamingConv1d, StreamingConvTranspose1d  # noqa: E402

# usage: export_onnx.py [concat|split] [out dir]: the flow LM attention style, and where to write
ATTN = sys.argv[1] if len(sys.argv) > 1 else "concat"
OUT = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE / "onnx"
S_MAX = 640  # flow LM cache: voice prompt (<= 220) + text (<= ~60) + generated frames
MIMI_WINDOW = 50  # the Mimi decoder transformer's attention context
PREFILL_T = 64  # prefill takes a fixed 64 tokens (tract could not run the symbolic length): pad, keep the first n
VOICES = ("7127", "3575")
OPSET = 18


def layer_forward(layer, x, pos_q, k_past, v_past, pos_k_past, context):
    """One StreamingTransformerLayer with explicit K/V. x [1,T,d]; k_past [1,H,P,D]; pos_* int64 (-1 = empty)."""
    sa = layer.self_attn
    h = layer.norm1(x)
    p = sa.in_proj(h)
    T = p.shape[1]
    H, D = sa.num_heads, sa.dim_per_head
    q = p[..., : sa.attn_dim].reshape(1, T, H, D)
    kv = p[..., sa.attn_dim:].reshape(1, T, 2, H, D)
    k, v = kv[:, :, 0], kv[:, :, 1]
    q, k = rope(q, k, pos_q)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    K = torch.cat([k_past, k], dim=2)
    V = torch.cat([v_past, v], dim=2)
    pos_k = torch.cat([pos_k_past, pos_q])
    delta = pos_q[:, None] - pos_k[None, :]
    mask = (pos_k[None, :] >= 0) & (delta >= 0)
    if context is not None:
        mask = mask & (delta < context)
    out = F.scaled_dot_product_attention(q, K, V, mask[None, None])
    out = sa.out_proj(out.transpose(1, 2).reshape(1, T, H * D))
    x = x + layer.layer_scale_1(out)
    x = layer._ff_block(x)
    return x, k, v


def rope(q, k, pos):
    """apply_rope from silencio2.core.modules.rope, with positions given as a tensor."""
    _, T, H, D = q.shape
    ds = torch.arange(D // 2, dtype=torch.float32)
    freqs = torch.exp(ds * (-torch.log(torch.tensor(10_000.0)) * 2 / D))
    ang = freqs * pos.to(torch.float32).view(-1, 1, 1)
    c, s = torch.cos(ang), torch.sin(ang)
    q = q.reshape(1, T, H, D // 2, 2)
    k = k.reshape(1, T, H, D // 2, 2)
    qr, qi, kr, ki = q[..., 0], q[..., 1], k[..., 0], k[..., 1]
    qo = torch.stack([qr * c - qi * s, qr * s + qi * c], dim=-1).reshape(1, T, H, D)
    ko = torch.stack([kr * c - ki * s, kr * s + ki * c], dim=-1).reshape(1, T, H, D)
    return qo, ko


def flow_layer_forward(layer, x, pos_q, k_past, v_past, past_valid):
    """Like layer_forward, for the flow LM's long cache: the cache is only read (no concat with the new keys,
    which copied the whole cache every layer and step). Scores against the cache and against the new keys are
    computed apart and softmaxed together. k_past [1,H,S,D]; past_valid bool [S]."""
    sa = layer.self_attn
    h = layer.norm1(x)
    p = sa.in_proj(h)
    T = p.shape[1]
    H, D = sa.num_heads, sa.dim_per_head
    q = p[..., : sa.attn_dim].reshape(1, T, H, D)
    kv = p[..., sa.attn_dim:].reshape(1, T, 2, H, D)
    k, v = kv[:, :, 0], kv[:, :, 1]
    q, k = rope(q, k, pos_q)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [1,H,T,D]
    scale = D ** -0.5
    neg = torch.tensor(float("-inf"))
    s_past = torch.matmul(q, k_past.transpose(-1, -2)) * scale  # [1,H,T,S]
    s_past = torch.where(past_valid[None, None, None, :], s_past, neg)
    s_new = torch.matmul(q, k.transpose(-1, -2)) * scale  # [1,H,T,T]
    causal = torch.arange(T)[:, None] >= torch.arange(T)[None, :]
    s_new = torch.where(causal[None, None], s_new, neg)
    S = k_past.shape[2]
    w = torch.softmax(torch.cat([s_past, s_new], dim=-1), dim=-1)  # small: [1,H,T,S+T]
    out = torch.matmul(w[..., :S], v_past) + torch.matmul(w[..., S:], v)
    out = sa.out_proj(out.transpose(1, 2).reshape(1, T, H * D))
    x = x + layer.layer_scale_1(out)
    x = layer._ff_block(x)
    return x, k, v


class FlowBackbone(torch.nn.Module):
    """The cache comes as one K and one V input per layer ([1,H,S,D] each), so no layer slices a big tensor."""

    def __init__(self, flm):
        super().__init__()
        self.flm = flm
        self.L = len(flm.transformer.layers)

    def run(self, x, caches, n_past):
        """x [1,T,512] -> (hidden of the last position [1,512] before out_norm, new K [L,1,H,T,D], new V)."""
        T = x.shape[1]
        ks_past, vs_past = caches[: self.L], caches[self.L:]
        S = ks_past[0].shape[2]
        idx = torch.arange(S)
        past_valid = idx < n_past
        pos_k_past = torch.where(past_valid, idx, torch.full_like(idx, -1))
        pos_q = n_past + torch.arange(T)
        ks, vs = [], []
        for il, layer in enumerate(self.flm.transformer.layers):
            if ATTN == "split":
                x, k, v = flow_layer_forward(layer, x, pos_q, ks_past[il], vs_past[il], past_valid)
            else:  # "concat": measured faster in tract (see README)
                x, k, v = layer_forward(layer, x, pos_q, ks_past[il], vs_past[il], pos_k_past, None)
            ks.append(k)
            vs.append(v)
        return x[:, -1], torch.stack(ks), torch.stack(vs)


# The 8 layers' caches are spelled out as arguments: torch.onnx turns a *caches tuple into a list, which
# torch.export then refuses to match against dynamic_shapes.
class FlowPrefill(FlowBackbone):
    def forward(self, tokens, n_past, k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7):
        caches = (k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7)
        x = self.flm.conditioner(tokens)
        _, k, v = self.run(x, caches, n_past[0])
        return k, v


class FlowStep(FlowBackbone):
    def forward(self, latent, is_bos, noise, n_past, k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7):
        caches = (k0, k1, k2, k3, k4, k5, k6, k7, v0, v1, v2, v3, v4, v5, v6, v7)
        flm = self.flm
        seq = is_bos[:, None] * flm.bos_emb[None, :] + (1 - is_bos[:, None]) * latent  # [1,32]
        x = flm.input_linear(seq)[:, None, :]
        h, k, v = self.run(x, caches, n_past[0])
        z = flm.z_proj(flm.out_norm(h))  # [1,64]
        eos = flm.out_eos(z)  # [1,1], EOS when > eos_threshold (-1.0)
        nxt = flm.flow_net(z, noise)  # "drifting": the head maps noise straight to the sample
        return nxt, eos, k, v


def conv_states(mimi):
    """(module name, module) of the decoder's streaming convs, in a fixed order."""
    names = []
    for name, mod in mimi.named_modules():
        if isinstance(mod, (StreamingConv1d, StreamingConvTranspose1d)) and (name.startswith("decoder") or name.startswith("upsample")):
            names.append((name, mod))
    return names


def state_shape(mod):
    if isinstance(mod, StreamingConv1d):
        return (1, mod.conv.in_channels, mod._effective_kernel_size - mod._stride)
    return (1, mod.convtr.out_channels, mod._kernel_size - mod._stride)


class MimiDecode(torch.nn.Module):
    def __init__(self, mimi, emb_std, emb_mean):
        super().__init__()
        self.mimi = mimi
        self.register_buffer("emb_std", emb_std.clone())
        self.register_buffer("emb_mean", emb_mean.clone())
        self.convs = conv_states(mimi)
        self.layers = mimi.decoder_transformer.transformer.layers
        # convs with kernel == stride keep no state: leave them out of the graph's inputs and outputs
        self.shapes = {n: state_shape(mod) for n, mod in self.convs}
        self.stateful = [n for n, _ in self.convs if self.shapes[n][-1] > 0]

    def forward(self, latent, k_win, v_win, pos_win, pos0, *states):
        """latent [1,1,32]; k_win/v_win [12,1,H,W,D]; pos_win int64 [W]; pos0 int64 [1]; states: one per stateful conv."""
        new_states = {}
        st = {n: torch.zeros(self.shapes[n]) for n, _ in self.convs}
        st.update(zip(self.stateful, states))

        def conv1d(mod, name, x):
            prev = st[name]
            x = torch.cat([prev, x], dim=-1) if prev.shape[-1] else x
            y = mod.conv(x)
            new_states[name] = x[..., -prev.shape[-1]:] if prev.shape[-1] else prev
            return y

        def convtr(mod, name, x):
            part = st[name]
            y = mod.convtr(x)
            PT = part.shape[-1]
            y = torch.cat([y[..., :PT] + part, y[..., PT:]], dim=-1)
            tail = y[..., -PT:]
            if mod.convtr.bias is not None:
                tail = tail - mod.convtr.bias[:, None]
            new_states[name] = tail
            return y[..., :-PT]

        # route the convs' forward through the functional versions above, then restore them
        saved = {}
        for name, mod in self.convs:
            saved[name] = mod.forward
            f = conv1d if isinstance(mod, StreamingConv1d) else convtr
            mod.forward = (lambda f, mod, name: (lambda x, _state: f(mod, name, x)))(f, mod, name)
        try:
            m = self.mimi
            lat = latent * self.emb_std + self.emb_mean
            emb = m.quantizer(lat.transpose(-1, -2))
            emb = m.upsample(emb, None)  # [1,128,16]
            pt = m.decoder_transformer
            x = emb.transpose(1, 2)
            if pt.input_proj is not None:
                x = pt.input_proj(x)
            T = x.shape[1]
            pos_q = pos0[0] + torch.arange(T)
            ks, vs = [], []
            for il, layer in enumerate(self.layers):
                x, k, v = layer_forward(layer, x, pos_q, k_win[il], v_win[il], pos_win, layer.self_attn.context)
                ks.append(k)
                vs.append(v)
            y = pt.output_projs[0](x).transpose(1, 2)
            audio = m.decoder(y, None)
        finally:
            for name, mod in self.convs:
                mod.forward = saved[name]
        W = k_win.shape[3]
        k_win = torch.cat([k_win, torch.stack(ks)], dim=3)[:, :, :, -W:]
        v_win = torch.cat([v_win, torch.stack(vs)], dim=3)[:, :, :, -W:]
        pos_win = torch.cat([pos_win, pos_q])[-W:]
        return (audio, k_win, v_win, pos_win) + tuple(new_states[n] for n in self.stateful)


def export(model, args, path, input_names, output_names, dynamic_shapes=None):
    torch.onnx.export(model, args, str(path), input_names=input_names, output_names=output_names,
                      opset_version=OPSET, dynamo=True, dynamic_shapes=dynamic_shapes, external_data=False,
                      optimize=True, verify=False)
    print("wrote", path.name, f"{path.stat().st_size / 2**20:.1f} MB", flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    tts = Silencio2TTS.from_pretrained(str(VENDOR), device="cpu")
    m = tts.model.eval()
    flm, mimi = m.flow_lm, m.mimi
    L = len(flm.transformer.layers)
    H = flm.transformer.layers[0].self_attn.num_heads
    D = flm.transformer.layers[0].self_attn.dim_per_head
    ml = mimi.decoder_transformer.transformer.layers
    MH, MD = ml[0].self_attn.num_heads, ml[0].self_attn.dim_per_head

    # distinct tensors per input: the exporter merges inputs that are the same object
    caches = [torch.zeros(1, H, S_MAX, D) for _ in range(2 * L)]
    cache_names = [f"k{i}" for i in range(L)] + [f"v{i}" for i in range(L)]
    with torch.no_grad():
        prefill = FlowPrefill(flm).eval()
        export(prefill, (torch.ones(1, PREFILL_T, dtype=torch.long), torch.tensor([5]), *caches),
               OUT / "flow_prefill.onnx", ["tokens", "n_past", *cache_names], ["k_new", "v_new"],
               )

        step = FlowStep(flm).eval()
        export(step, (torch.zeros(1, 32), torch.ones(1), torch.zeros(1, 32), torch.tensor([5]), *caches),
               OUT / "flow_step.onnx", ["latent", "is_bos", "noise", "n_past", *cache_names],
               ["next_latent", "eos_logit", "k_new", "v_new"])

        dec = MimiDecode(mimi, flm.emb_std, flm.emb_mean).eval()
        st = [torch.zeros(dec.shapes[n]) for n in dec.stateful]
        kw = torch.zeros(len(ml), 1, MH, MIMI_WINDOW, MD)
        pw = torch.full((MIMI_WINDOW,), -1, dtype=torch.long)
        state_names = [f"s{i}" for i in range(len(st))]
        export(dec, (torch.zeros(1, 1, 32), kw, kw.clone(), pw, torch.tensor([0]), *st),
               OUT / "mimi_decode.onnx", ["latent", "k_win", "v_win", "pos_win", "pos0", *state_names],
               ["audio", "k_win_out", "v_win_out", "pos_win_out", *[f"{n}_out" for n in state_names]])

        (OUT / "voices").mkdir(exist_ok=True)
        for vid in VOICES:
            state = tts.voice(vid)
            caches = [state[f"transformer.layers.{i}.self_attn"] for i in range(L)]
            n = int(caches[0]["offset"].item())
            k = torch.stack([c["cache"][0, :, :n].permute(0, 2, 1, 3) for c in caches]).contiguous()  # [L,1,H,n,D]
            v = torch.stack([c["cache"][1, :, :n].permute(0, 2, 1, 3) for c in caches]).contiguous()
            save_file({"k": k, "v": v}, OUT / "voices" / f"{vid}.safetensors")
            print("voice", vid, "positions", n)

    meta = {
        "sample_rate": m.sample_rate, "frame_rate": mimi.frame_rate, "samples_per_latent": 1920,
        "s_max": S_MAX, "layers": L, "heads": H, "head_dim": D,
        "mimi": {"layers": len(ml), "heads": MH, "head_dim": MD, "window": MIMI_WINDOW, "frames_per_latent": 16,
                 "states": [list(t.shape) for t in st]},
        "temp": m.temp, "eos_threshold": m.eos_threshold, "min_frames_before_eos": m._MIN_FRAMES_BEFORE_EOS,
        "tokens_per_second_estimate": m._TOKENS_PER_SECOND_ESTIMATE, "gen_seconds_padding": m._GEN_SECONDS_PADDING,
        "voices": list(VOICES), "opset": OPSET, "prefill_tokens": PREFILL_T, "attention": ATTN,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
