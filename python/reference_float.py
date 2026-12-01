#!/usr/bin/env python3
"""Float reference for OLMoE, streaming the checkpoint one layer at a time.

Diagnostic only: run a prompt in float and print the next-token candidates, so the
integer engine (`run_integer.py`) can be compared against it.

    .venv/bin/python python/reference_float.py --prompt "The capital of France is"
"""

import argparse
import json
import math
import os
import struct

import numpy as np

DTYPES = {"F32": np.float32, "F16": np.float16, "BF16": np.uint16}


class Shards:
    """Lazy reader: `get(name)` returns one tensor as float32, reading only its bytes."""

    def __init__(self, folder: str):
        with open(os.path.join(folder, "model.safetensors.index.json")) as f:
            index = json.load(f)["weight_map"]
        self.folder = folder
        self.where = index
        self.open = {}

    def _file(self, path):
        if path not in self.open:
            f = open(path, "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
            self.open[path] = (f, header, 8 + n)
        return self.open[path]

    def get(self, name):
        path = os.path.join(self.folder, self.where[name])
        f, header, base = self._file(path)
        info = header[name]
        start, end = info["data_offsets"]
        f.seek(base + start)
        raw = f.read(end - start)
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        return np.frombuffer(raw, dtype=DTYPES[dtype]).astype(np.float32).reshape(shape)


def rmsnorm(x, gamma, eps):
    v = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return v * gamma


def rope_tables(L, d, theta):
    """HF `rotate_half` layout: frequency j for element j and element j + d/2."""
    inv = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
    pos = np.arange(L, dtype=np.float64)[:, None]
    ang = pos * inv[None, :]                      # L x d/2
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x, cos, sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c = cos[:, None, :]
    s = sin[:, None, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def silu(x):
    return x / (1.0 + np.exp(-x))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="olmoe")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--qn", choices=["row", "head"], default="head",
                   help="q_norm/k_norm over the whole 2048 row, or per 128-wide head")
    p.add_argument("--dump", default=None, help="write the layer-0 cells to this .npz")
    args = p.parse_args()

    with open(os.path.join(args.dir, "config.json")) as f:
        cfg = json.load(f)
    hidden, layers = cfg["hidden_size"], cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    d = hidden // heads
    experts, active = cfg["num_experts"], cfg["num_experts_per_tok"]
    eps = cfg.get("rms_norm_eps", 1e-5)
    theta = cfg["rope_theta"]

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(args.dir, "tokenizer.json"))
    ids = tok.encode(args.prompt).ids
    L = len(ids)
    print(f"prompt tokens: {L}  {ids}")

    sh = Shards(args.dir)
    x = sh.get("model.embed_tokens.weight")[ids].copy()          # L x hidden
    dump = {"embedding": x.copy()}
    cos, sin = rope_tables(L, d, theta)
    mask = np.tril(np.ones((L, L), dtype=bool))

    for layer in range(layers):
        pre = f"model.layers.{layer}."
        h = rmsnorm(x, sh.get(pre + "input_layernorm.weight"), eps)

        q = h @ sh.get(pre + "self_attn.q_proj.weight").T
        k = h @ sh.get(pre + "self_attn.k_proj.weight").T
        v = h @ sh.get(pre + "self_attn.v_proj.weight").T

        qn = sh.get(pre + "self_attn.q_norm.weight")
        kn = sh.get(pre + "self_attn.k_norm.weight")
        if args.qn == "row":
            q = rmsnorm(q, qn, eps)
            k = rmsnorm(k, kn, eps)
        else:
            q = rmsnorm(q.reshape(L, heads, d), qn.reshape(heads, d), eps)
            k = rmsnorm(k.reshape(L, heads, d), kn.reshape(heads, d), eps)

        qr = apply_rope(q.reshape(L, heads, d), cos, sin)
        kr = apply_rope(k.reshape(L, heads, d), cos, sin)
        q, k = qr, kr
        v = v.reshape(L, heads, d)

        scores = np.einsum("lhd,thd->lht", q, k) / math.sqrt(d)
        scores = np.where(mask[:, None, :], scores, -np.inf)
        scores = scores - scores.max(axis=-1, keepdims=True)
        w = np.exp(scores)
        w = w / w.sum(axis=-1, keepdims=True)

        attn = np.einsum("lht,thd->lhd", w, v).reshape(L, hidden)
        attn_out = attn @ sh.get(pre + "self_attn.o_proj.weight").T
        if layer == 0:
            dump.update({"layer.0.norm_in": h, "layer.0.q_rot": qr.reshape(L, hidden),
                         "layer.0.attn_weights": w.reshape(L, heads * L),
                         "layer.0.attn_out": attn_out})
        x = x + attn_out
        if layer == 0:
            dump["layer.0.residual_1"] = x.copy()

        h = rmsnorm(x, sh.get(pre + "post_attention_layernorm.weight"), eps)
        logits = h @ sh.get(pre + "mlp.gate.weight").T                  # L x experts
        out = np.zeros_like(x)
        for pos in range(L):
            top = np.argsort(-logits[pos])[:active]
            sel = logits[pos][top]
            share = np.exp(sel - sel.max())
            share = share / share.sum()
            for wgt, e in zip(share, top):
                epre = pre + f"mlp.experts.{e}."
                g = h[pos] @ sh.get(epre + "gate_proj.weight").T
                u = h[pos] @ sh.get(epre + "up_proj.weight").T
                out[pos] += wgt * ((silu(g) * u) @ sh.get(epre + "down_proj.weight").T)
        if layer == 0:
            dump["layer.0.moe"] = out.copy()
        x = x + out
        if layer == 0:
            dump["layer.0.residual_2"] = x.copy()

    x = rmsnorm(x, sh.get("model.norm.weight"), eps)
    logits = x[-1] @ sh.get("lm_head.weight").T
    if args.dump:
        dump["logits"] = logits
        np.savez(args.dump, **dump)
        print(f"cells -> {args.dump}")
    order = np.argsort(-logits)[: args.top]
    print("next-token candidates:")
    for t in order:
        print(f"  {t:6d}  {tok.decode([int(t)])!r:20} logit {logits[t]:.3f}")


if __name__ == "__main__":
    main()
