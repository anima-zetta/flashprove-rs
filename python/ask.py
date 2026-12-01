#!/usr/bin/env python3
"""Turn yes/no questions into prove-ready request files.

One request = one window = one proof. The questions are *not* concatenated: attention
would then let earlier questions leak into later ones, and the window is a claim the
prover states. So each question gets its own directory:

    data/req/<i>/prompt.json    token ids of the templated question
    data/req/<i>/output.json    empty: the answer is the claim, not part of the window
    data/req/<i>/fill.json      padding ids (empty; the prover pads with zeros)
    data/req/<i>/trace.bin      the integer engine's trace for that window

plus `data/req/manifest.json`, which lists the questions, their answers and their
directories so a driver can loop over them.

    .venv/bin/python python/ask.py --spec data/olmoe.json --weights data/weights.json \\
        --questions questions.txt --out-dir data/req
"""

import argparse
import json
import os

import numpy as np

from run_integer import Q_STREAM, run, write_binary_trace
from weights import WeightStore

# Two worked examples are what make this base checkpoint answer at all (no instruct
# tuning, so a bare instruction gets a newline instead of `yes`/`no`).
TEMPLATE = (
    "Answer yes or no.\n"
    "Q: Is the sky blue? A: yes\n"
    "Q: Is fire cold? A: no\n"
    "Q: {question} A:"
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--spec", default="data/olmoe.json")
    p.add_argument("--weights", default="data/weights.bin")
    p.add_argument("--questions", required=True,
                   help="one question per line, or a JSON list")
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--out-dir", default="data/req")
    p.add_argument("--tokenizer", default="olmoe/tokenizer.json")
    args = p.parse_args()

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    with open(args.spec) as f:
        spec = json.load(f)
    weights = WeightStore(args.weights)

    if args.questions.endswith(".json"):
        with open(args.questions) as f:
            questions = json.load(f)
    else:
        with open(args.questions) as f:
            questions = [line.strip() for line in f if line.strip()]

    os.makedirs(args.out_dir, exist_ok=True)
    manifest = []
    for i, question in enumerate(questions):
        text = TEMPLATE.format(question=question)
        ids = tok.encode(text).ids
        if len(ids) > args.window:
            raise SystemExit(
                f"question {i} needs {len(ids)} tokens, the window is {args.window}"
            )
        # The engine runs the window the prover will claim: the prompt, zero padding.
        window = ids + [0] * (args.window - len(ids))
        trace = run(spec, weights, window, len(ids) - 1)
        answer = trace["segments"][0]["head_token"]

        d = os.path.join(args.out_dir, str(i))
        os.makedirs(d, exist_ok=True)
        json.dump(ids, open(os.path.join(d, "prompt.json"), "w"))
        # No generated token in the window: the model's next-token prediction is read at
        # the last prompt position, so the window is the prompt and zero padding. The
        # answer is the claim (`head_token`, taken from the trace), not part of the input.
        json.dump([], open(os.path.join(d, "output.json"), "w"))
        json.dump([], open(os.path.join(d, "fill.json"), "w"))
        write_binary_trace(trace, os.path.join(d, "trace.bin"))

        manifest.append({
            "index": i,
            "question": question,
            "tokens": len(ids),
            "answer_token": answer,
            "answer": tok.decode([answer]),
            "dir": d,
        })
        print(f"{i:2d} {len(ids):3d}t {tok.decode([answer])!r:10} {question}")

    json.dump(manifest, open(os.path.join(args.out_dir, "manifest.json"), "w"), indent=1)
    print(f"\n{len(manifest)} requests -> {args.out_dir}")


if __name__ == "__main__":
    main()
