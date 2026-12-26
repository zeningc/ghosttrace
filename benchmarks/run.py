"""Cross-validate one method under all telemetry conditions.

python -m benchmarks.run ghosttrace --seed 10
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from ghosttrace.metrics import Outcome, score_prediction
from ghosttrace.models import available, create
from ghosttrace.training import balance_weights

from .protocol import CONDITIONS, DRAWS, FOLDS, draws


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=available())
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument(
        "--complete-only", action="store_true", help="train without injected telemetry faults"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)

    index = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
    folds = np.array([t["fold"] for t in index])
    view = create(args.method).view
    with open(args.cache / f"{view}.pkl", "rb") as file:
        graphs = pickle.load(file)
    train, test = graphs["train"], graphs["test"]
    if args.complete_only:
        train = [variants[:1] for variants in train]

    shape = (len(index), DRAWS, len(Outcome._fields))
    results = {c: np.zeros(shape, np.float32) for c in CONDITIONS}
    started = time.time()
    for fold in range(FOLDS):
        fitted, held_out = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        scorer = create(args.method)
        if scorer.trainable:
            options = {}
            if args.method == "eigf-trace":
                options["validation"] = folds[fitted] == (fold + 1) % FOLDS
            scorer.fit(
                [train[i] for i in fitted],
                balance_weights([index[i]["dataset"] for i in fitted]),
                seed=100 * args.seed + fold,
                **options,
            )
        for condition in CONDITIONS:
            keys = [(i, r) for i in held_out for r in range(draws(condition))]
            batch = [test[i][condition][r] for i, r in keys]
            for (i, r), g, p in zip(keys, batch, scorer.predict(batch), strict=True):
                results[condition][i, r] = score_prediction(g, p)

    args.output.mkdir(parents=True, exist_ok=True)
    name = args.method + ("+complete-only" if args.complete_only else "")
    np.savez_compressed(args.output / f"{name}.{args.seed}.npz", **results)
    step, seconds = results["complete"][:, 0, 0].mean(), time.time() - started
    print(f"{name} seed {args.seed}: step {step:.1%} on complete traces, {seconds:.0f} s")


if __name__ == "__main__":
    main()
