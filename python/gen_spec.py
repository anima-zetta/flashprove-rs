#!/usr/bin/env python3
"""Generate the data-driven ModelSpec from config.json.

Emits the weight layout, the op graph, and the cell list. Every op that produces a
cell carries a requant shift taken from a *per-role* table shared by the prover,
the verifier and the reference engine (`python/calibrate.py` produces it).
"""

import argparse
import json
import math
import os
import sys

from run_integer import EXP_SHIFT, QK_RED, Q_STREAM, RECIP_Q, op_role

# The expert path can carry extra fractional bits (`act ⊙ up` multiplies two small values).
# Measured: +2 and +4 are both inside the noise (identical `moe` and `residual_2` once the
# silu table stopped clipping at `±2^15`). The product's resolution is not what limits the
# MoE — the router's selection is (6-7 of 8 experts agree with the float model).
EXPERT_LIFT = 0

# Starting shift for an uncalibrated matmul role (the old global constant).
SEED_MM = 4


def shift_from_scale(scale: float) -> int:
    """`-log2(scale)`: the right shift that keeps a matmul's output in Q(ACT_Q).

    The input is `x_real * 2^Q` and the weight `w_real / scale`, so the accumulator is
    `2^Q / scale` times the real product; dividing by `1/scale` puts it back at `2^Q`.
    """
    if not scale or scale <= 0:
        return 0
    return max(0, round(-math.log2(scale)))


def gen_spec(cfg: dict, shifts: dict, sparse_moe: bool = True,
             lm_shards: int = 8, store=None, q_shifts: bool = False) -> dict:
    hidden = cfg["hidden_size"]
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    head_dim = hidden // heads
    experts = cfg["num_experts"]
    active = cfg["num_experts_per_tok"]
    intermediate = cfg["intermediate_size"]
    vocab = cfg["vocab_size"]
    # The matrix-product claim addresses a weight table as `2^ln × 2^lm`, so a
    # vocabulary that is not a power of two (50304 = 2^7 · 393) is padded up. The
    # padding rows are zero, which also makes `head_max ≥ 0` for the row range check.
    vocab_pad = 1 << (vocab - 1).bit_length()
    theta = cfg["rope_theta"]

    dims = {
        "hidden": hidden,
        "vocab": vocab,
        "layers": layers,
        "heads": heads,
        "head_dim": head_dim,
        "experts": experts,
        "active": active,
        "intermediate": intermediate,
    }

    weights = []
    weights.append({"name": "embed_tokens", "rows": vocab_pad, "cols": hidden})
    # The output projection is committed in row shards: `logits = x · lm_headᵀ`, so a block
    # of weight rows is a block of vocabulary *columns*, and each block is produced by its
    # own op, cell and segment. That is what keeps one prover from having to hold the whole
    # vocabulary: its requant decompositions (tens of tables over the logits cell) are the
    # largest table in the model, and they shard with it.
    if vocab_pad % lm_shards != 0:
        sys.exit(f"vocabulary {vocab_pad} does not split into {lm_shards} shards")
    shard_rows = vocab_pad // lm_shards
    for k in range(lm_shards):
        weights.append({"name": f"lm_head#{k}", "rows": shard_rows, "cols": hidden})
    weights.append({"name": "norm", "rows": 1, "cols": hidden})

    for l in range(layers):
        p = f"layer.{l}"
        weights.append({"name": f"{p}.q_proj", "rows": hidden, "cols": hidden})
        weights.append({"name": f"{p}.k_proj", "rows": hidden, "cols": hidden})
        weights.append({"name": f"{p}.v_proj", "rows": hidden, "cols": hidden})
        weights.append({"name": f"{p}.o_proj", "rows": hidden, "cols": hidden})
        weights.append({"name": f"{p}.q_norm", "rows": 1, "cols": hidden})
        weights.append({"name": f"{p}.k_norm", "rows": 1, "cols": hidden})
        weights.append({"name": f"{p}.input_layernorm", "rows": 1, "cols": hidden})
        weights.append({"name": f"{p}.post_attention_layernorm", "rows": 1, "cols": hidden})
        weights.append({"name": f"{p}.router", "rows": experts, "cols": hidden})
        for e in range(experts):
            weights.append({"name": f"{p}.expert.{e}.gate_proj", "rows": intermediate, "cols": hidden})
            weights.append({"name": f"{p}.expert.{e}.up_proj", "rows": intermediate, "cols": hidden})
            weights.append({"name": f"{p}.expert.{e}.down_proj", "rows": hidden, "cols": intermediate})

    ops = []
    cells = []

    ops.append({"op": "embed", "weight": "embed_tokens", "output": "embedding"})
    cells.append("embedding")

    prev = "embedding"
    for l in range(layers):
        p = f"layer.{l}"
        ops.append({"op": "norm", "input": prev, "weight": f"{p}.input_layernorm",
                    "output": f"{p}.norm_in", "eps": 1e-6})
        cells.append(f"{p}.norm_in")

        # Attention (multi-head).
        for proj in ("q", "k", "v"):
            ops.append({"op": "matmul", "input": f"{p}.norm_in",
                        "weight": f"{p}.{proj}_proj", "output": f"{p}.{proj}"})
            cells.append(f"{p}.{proj}")
        ops.append({"op": "norm", "input": f"{p}.q", "weight": f"{p}.q_norm",
                    "output": f"{p}.q_normed", "eps": 1e-6})
        ops.append({"op": "norm", "input": f"{p}.k", "weight": f"{p}.k_norm",
                    "output": f"{p}.k_normed", "eps": 1e-6})
        cells += [f"{p}.q_normed", f"{p}.k_normed"]
        for proj in ("q_normed", "k_normed", "v"):
            ops.append({"op": "reshape", "input": f"{p}.{proj}",
                        "output": f"{p}.{proj}_heads", "shape": [-1, heads, head_dim]})
            cells.append(f"{p}.{proj}_heads")
        ops.append({"op": "rope", "input": f"{p}.q_normed_heads", "output": f"{p}.q_rot", "theta": theta})
        ops.append({"op": "rope", "input": f"{p}.k_normed_heads", "output": f"{p}.k_rot", "theta": theta})
        cells += [f"{p}.q_rot", f"{p}.k_rot"]
        ops.append({"op": "scores", "q": f"{p}.q_rot", "k": f"{p}.k_rot",
                    "output": f"{p}.scores", "scale": head_dim ** 0.5,
                    # The engine needs the QK-norm quantisation scales to express the
                    # score in real nats (see `run_integer.scores`), and — in one-Q mode —
                    # the number of fractional bits the two dot operands carry, which the
                    # product doubles.
                    "q_norm": f"{p}.q_norm", "k_norm": f"{p}.k_norm"})
        ops.append({"op": "causal_softmax", "input": f"{p}.scores", "output": f"{p}.attn_weights"})
        ops.append({"op": "weighted_v", "weights": f"{p}.attn_weights", "v": f"{p}.v_heads",
                    "output": f"{p}.attn_heads"})
        ops.append({"op": "reshape", "input": f"{p}.attn_heads",
                    "output": f"{p}.attn", "shape": [-1, hidden]})
        ops.append({"op": "matmul", "input": f"{p}.attn", "weight": f"{p}.o_proj",
                    "output": f"{p}.attn_out"})
        cells += [f"{p}.scores", f"{p}.attn_weights", f"{p}.attn_heads", f"{p}.attn", f"{p}.attn_out"]
        ops.append({"op": "add", "inputs": [prev, f"{p}.attn_out"], "output": f"{p}.residual_1"})
        cells.append(f"{p}.residual_1")

        # MoE.
        ops.append({"op": "norm", "input": f"{p}.residual_1",
                    "weight": f"{p}.post_attention_layernorm", "output": f"{p}.norm_moe", "eps": 1e-6})
        cells.append(f"{p}.norm_moe")
        ops.append({"op": "matmul", "input": f"{p}.norm_moe", "weight": f"{p}.router",
                    "output": f"{p}.router_logits"})
        ops.append({"op": "top_k", "input": f"{p}.router_logits", "output": f"{p}.router_logits",
                    "choice": f"{p}.expert_choice", "k": active,
                    # The routing weights: the router softmax over all experts, restricted
                    # to the selection by the combine.
                    "weights": f"{p}.expert_weight"})
        cells += [f"{p}.router_logits", f"{p}.expert_choice", f"{p}.expert_weight"]

        # Each expert runs only on the positions that selected it (`sparse_moe`), or on
        # every position (`weighted_sum` masks afterwards). The former is 8x less work
        # and 8x less committed data; the arithmetic per row is identical either way.
        terms = []
        for e in range(experts):
            e_ = f"{p}.expert.{e}"
            src = f"{p}.norm_moe"
            if sparse_moe:
                src = f"{e_}.in"
                ops.append({"op": "gather", "input": f"{p}.norm_moe",
                            "choice": f"{p}.expert_choice", "expert": e,
                            "output": src})
                cells.append(src)
            ops.append({"op": "matmul", "input": src,
                        "weight": f"{e_}.gate_proj", "output": f"{e_}.gate"})
            ops.append({"op": "matmul", "input": src,
                        "weight": f"{e_}.up_proj", "output": f"{e_}.up"})
            ops.append({"op": "silu", "input": f"{e_}.gate", "output": f"{e_}.act"})
            ops.append({"op": "mul", "a": f"{e_}.act", "b": f"{e_}.up", "output": f"{e_}.h"})
            ops.append({"op": "matmul", "input": f"{e_}.h", "weight": f"{e_}.down_proj",
                        "output": f"{e_}.down"})
            terms.append(f"{e_}.down")
            cells += [f"{e_}.gate", f"{e_}.up", f"{e_}.act", f"{e_}.h", f"{e_}.down"]
        combine = "moe_combine" if sparse_moe else "weighted_sum"
        ops.append({"op": combine, "choice": f"{p}.expert_choice",
                    "terms": terms, "output": f"{p}.moe",
                    "weights": f"{p}.expert_weight"})
        cells.append(f"{p}.moe")

        ops.append({"op": "add", "inputs": [f"{p}.residual_1", f"{p}.moe"],
                    "output": f"{p}.residual_2"})
        cells.append(f"{p}.residual_2")
        prev = f"{p}.residual_2"

    ops.append({"op": "norm", "input": prev, "weight": "norm", "output": "final_norm", "eps": 1e-6})
    cells.append("final_norm")
    for k in range(lm_shards):
        ops.append({"op": "matmul", "input": "final_norm", "weight": f"lm_head#{k}",
                    "output": f"logits#{k}"})
        cells.append(f"logits#{k}")
    # The head proof runs one claim per shard, in this order: the shards concatenate to
    # the whole vocabulary row, so the argmax is over them in sequence.
    head_cells = [f"logits#{k}" for k in range(lm_shards)]

    # Bind every op to its role's shift. An empty table is the calibration seed
    # (every matmul at `SEED_MM`); a *non-empty* table that misses a role is a typo.
    missing: list[str] = []
    for op in ops:
        role = op_role(op)
        kind = op["op"]
        if kind == "matmul":
            if role in shifts:
                op["shift"] = int(shifts[role])
            else:
                missing.append(role)
                op["shift"] = SEED_MM
        elif kind in ("mul", "add"):
            k = int(shifts.get(role, 0))
            op["shift"] = k if k > 0 else None
        elif kind == "scores":
            op["shift"] = int(shifts.get(role, RECIP_Q))

    if missing and shifts and store is None:
        sys.exit(f"no calibrated shift for {sorted(set(missing))}; re-run python/calibrate.py")

    # With the weights at hand, every shift is derived from its own tensor's quantisation
    # scale instead of calibrated for range: that keeps one Q across the whole stream.
    #
    # Off by default: `norm` still emits `gamma` units rather than Q, and its reciprocal
    # (`2^RECIP_Q / rms`) underflows once the stream is lifted to Q, so the whole stream
    # can only move to one Q once `Op::Norm` carries its own shift through the prover.
    # With the weights at hand every shift is derived, so that one fixed-point Q holds
    # across the residual stream: `embed` and every `norm` lift their output to
    # Q(Q_STREAM); each `matmul` divides by its own weight scale, which keeps the input's
    # Q; `mul` shifts by Q_STREAM because it multiplies two Q values; `add` adds exactly.
    # Without that, each op lands on its own power-of-two scale and any residual add mixes
    # mismatched magnitudes (a 4x error here is enough to lose the model).
    if store is not None:
        for op in ops:
            kind = op["op"]
            if kind in ("embed", "norm"):
                # `q_norm`/`k_norm` target the reduced q/k scale, not the stream's: they are
                # the last thing applied before `q·k`, and that product has to fit a cell.
                q_out = Q_STREAM
                if op["weight"].endswith(("q_norm", "k_norm")):
                    q_out = Q_STREAM - QK_RED
                # May be *negative*: a finer weight scale (a narrower step) needs fewer
                # fractional bits to land on Q, and clamping it at zero silently skips the
                # adjustment (that is what made a 15-bit run come out 64x too large).
                q_shift = round(math.log2(store.scale(op["weight"]) * (1 << q_out)))
                if kind == "embed" and q_shift < 0:
                    sys.exit(
                        f"{op['weight']}: the weight scale is finer than Q({Q_STREAM}) "
                        f"(q_shift {q_shift}); raise Q_STREAM"
                    )
                op["q_shift"] = q_shift
            elif kind == "matmul":
                sh = shift_from_scale(store.scale(op["weight"]))
                # q/k sit lower so `q·k` fits a committed cell; the score's multiplier
                # below accounts for it.
                if op["weight"].endswith(("q_proj", "k_proj")):
                    sh += QK_RED
                # The router's logits feed the exp table, whose unit is fixed at
                # 2^-EXP_SHIFT: give the router its own reduced Q so the softmax's
                # exponent arguments are in that unit whatever the stream's Q is.
                elif op["weight"].endswith(".router"):
                    sh += max(0, Q_STREAM - EXP_SHIFT)
                # The expert path keeps `EXPERT_LIFT` extra fractional bits from the
                # projections through to `down_proj`, which puts them back.
                elif op["weight"].endswith(("gate_proj", "up_proj")):
                    sh = max(0, sh - EXPERT_LIFT)
                elif op["weight"].endswith("down_proj"):
                    sh += EXPERT_LIFT
                op["shift"] = sh
            elif kind == "mul":
                op["shift"] = Q_STREAM + EXPERT_LIFT
            elif kind == "add":
                op["shift"] = None
            elif kind == "scores":
                op["shift"] = 0
                # `score = (dot >> dot_pre) * dot_mul >> dot_shift`, in 2^-EXP_SHIFT nats.
                #
                # Two bounds fix the constants. The score is at most ~32 nats = 2^17 units,
                # and the pre-shifted dot times the multiplier is a committed cell, so
                # `2^17 * dot_mul <= 2^30` — that caps `dot_shift`. And the multiplier has
                # to land on `c` with ~1% accuracy, so it needs ~7 bits: `c * 2^(pre+shift)
                # >= 2^7`. `dot_pre` exists only to keep the dot below 2^24 once a finer
                # weight scale has grown it; it is 0 at the current layout.
                c = (1 << EXP_SHIFT) / (
                    op["scale"] * (1 << (2 * (Q_STREAM - QK_RED)))
                )
                # The dot's size is set by the layout, not by `c`: its operands live at
                # `Q_STREAM - QK_RED`, so it can reach `2^(2*(Q_STREAM-QK_RED)+8)`. Keep the
                # *committed* dot at 2^24 with the pre-shift; at the current layout that is
                # `0` and the constants below are exactly the ones the proof already uses.
                pre = max(0, (2 * (Q_STREAM - QK_RED) + 8) - 24)
                op["dot_pre"] = pre
                op["dot_shift"] = 11
                op["dot_mul"] = max(1, round(c * (1 << (pre + op["dot_shift"]))))

    return {"dims": dims, "weights": weights, "ops": ops, "cells": cells,
            "head": head_cells}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="olmoe/config.json")
    parser.add_argument("--shifts", default="data/shifts.json")
    parser.add_argument("--out", default="data/olmoe.json")
    parser.add_argument("--dense-moe", action="store_true",
                        help="run every expert on every position (the pre-sparse layout)")
    parser.add_argument("--lm-shards", type=int, default=8,
                        help="how many row shards the output projection is split into")
    parser.add_argument("--weights", default=None,
                        help="weights file: derive every shift from its tensor's scale")
    parser.add_argument("--q-shifts", action="store_true", default=True,
                        help="one fixed-point Q for the whole stream (the default when "
                             "--weights is given)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    shifts = {}
    if os.path.exists(args.shifts):
        with open(args.shifts) as f:
            shifts = json.load(f)
    store = None
    if args.weights and os.path.exists(args.weights):
        from weights import WeightStore
        store = WeightStore(args.weights)
    spec = gen_spec(cfg, shifts, sparse_moe=not args.dense_moe, lm_shards=args.lm_shards,
                    store=store, q_shifts=False)
    with open(args.out, "w") as f:
        json.dump(spec, f, indent=1)
    print(f"wrote {args.out}: {len(spec['weights'])} weights, "
          f"{len(spec['ops'])} ops, {len(spec['cells'])} cells")


if __name__ == "__main__":
    main()
