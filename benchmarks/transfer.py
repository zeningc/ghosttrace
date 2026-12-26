"""Accuracy on benchmarks that were excluded from training, and the released checkpoint.

python -m benchmarks.transfer --cache cache                      # leave one benchmark out
python -m benchmarks.transfer --cache cache --release model.pt   # train on everything and save

The released model does not use the framework indicator, so that it treats unknown systems like
known ones.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ghosttrace import Localizer
from ghosttrace.metrics import score_prediction
from ghosttrace.models import create
from ghosttrace.training import balance_weights

from .datasets import SETS
from .protocol import FOLDS, SEEDS, draws

OPTIONS = {"exclude": ("framework",)}
CONDITIONS = ("complete", "random-30")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("tables/transfer.csv"))
    parser.add_argument("--release", type=Path, help="train on all traces and write a checkpoint")
    args = parser.parse_args()
    torch.set_num_threads(1)

    index = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
    with open(args.cache / "ghost.pkl", "rb") as file:
        graphs = pickle.load(file)
    train, test = graphs["train"], graphs["test"]
    dataset = np.array([t["dataset"] for t in index])

    if args.release:
        localizer = Localizer("ghosttrace", **OPTIONS)
        localizer.scorer.fit(train, balance_weights(list(dataset)), seed=0)
        localizer.save(args.release)
        print(f"wrote {args.release}")
        return

    folds = np.array([t["fold"] for t in index])
    groups = np.array([t["group"] for t in index])
    targets = {name: np.isin(dataset, members) for name, members in SETS.items()}
    collected = defaultdict(list)

    def run(setting: str, fitted: np.ndarray, held_out: np.ndarray, seed: int) -> None:
        ids = np.flatnonzero(fitted)
        scorer = create("ghosttrace", **OPTIONS)
        scorer.fit([train[i] for i in ids], balance_weights(list(dataset[ids])), seed=seed)
        for condition in CONDITIONS:
            keys = [(i, r) for i in np.flatnonzero(held_out) for r in range(draws(condition))]
            batch = [test[i][condition][r] for i, r in keys]
            for (i, _), g, p in zip(keys, batch, scorer.predict(batch), strict=True):
                name = next(n for n, mask in targets.items() if mask[i])
                collected[name, setting, condition].append(score_prediction(g, p)[:3])

    for seed in SEEDS:
        for fold in range(FOLDS):
            run("all benchmarks", folds != fold, folds == fold, 100 * seed + fold)
        for k, target in enumerate(targets.values()):
            # Tasks are shared between benchmarks. Runs of the target tasks are excluded as well.
            unseen = ~target & ~np.isin(groups, groups[target])
            run("other benchmarks", unseen, target, 100 * seed + k)
        print(f"seed {seed} done", flush=True)

    rows = [["target", "trained on", "condition", "step", "agent", "hit3"]]
    for (name, setting, condition), values in sorted(collected.items()):
        means = 100 * np.mean(values, 0)
        rows.append([name, setting, condition, *(round(float(m), 1) for m in means)])
        print(rows[-1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as out:
        csv.writer(out).writerows(rows)


if __name__ == "__main__":
    main()
