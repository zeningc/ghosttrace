"""Training time, size and single-core latency of the localizers, given the payload embeddings.

python -m benchmarks.efficiency --data data --cache cache
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

from ghosttrace import inject
from ghosttrace.content import ContentStore, SentenceEncoder
from ghosttrace.graph import build_graph
from ghosttrace.models import create
from ghosttrace.training import balance_weights

from .datasets import load_all
from .protocol import CONDITIONS

METHODS = (
    "mlp",
    "bilstm",
    "gat",
    "ghosttrace",
    "gat-ghost",
    "dcsem-trace",
    "eigf-trace",
    "stemp-trace",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("tables/efficiency.csv"))
    parser.add_argument("--methods", nargs="+", default=METHODS)
    args = parser.parse_args()
    torch.set_num_threads(1)

    index = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
    folds = np.array([t["fold"] for t in index])
    fitted = np.flatnonzero(folds != 0)
    weights = balance_weights([index[i]["dataset"] for i in fitted])
    traces = load_all(args.data)
    runs = [
        inject(traces[i], CONDITIONS[c], np.random.default_rng([9, i])).observed
        for i in np.flatnonzero(folds == 0)
        for c in ("complete", "random-30")
    ]
    store = ContentStore(SentenceEncoder())
    store.add(runs)
    for run in runs:  # fill the payload cache, so that the first method does not pay for it
        build_graph(run, store)

    rows = [["method", "parameters", "training s", "median ms", "p95 ms", "median ms > 25 spans"]]
    graphs, loaded = [], None
    for name in args.methods:
        scorer = create(name)
        if scorer.view != loaded:
            with open(args.cache / f"{scorer.view}.pkl", "rb") as file:
                graphs, loaded = pickle.load(file)["train"], scorer.view
        started = time.perf_counter()
        scorer.fit([graphs[i] for i in fitted], weights, seed=0)
        training = time.perf_counter() - started
        latency = []
        for run in runs:
            started = time.perf_counter()
            scorer.predict([build_graph(run, store, scorer.view)])
            latency.append(1000 * (time.perf_counter() - started))
        ms = np.array(latency)
        long = np.array([len(r) > 25 for r in runs])
        rows.append(
            [name, scorer.num_parameters, round(training, 1)]
            + [round(float(v), 2) for v in (np.median(ms), np.quantile(ms, 0.95))]
            + [round(float(np.median(ms[long])), 2)]
        )
        print(rows[-1], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as out:
        csv.writer(out).writerows(rows)


if __name__ == "__main__":
    main()
