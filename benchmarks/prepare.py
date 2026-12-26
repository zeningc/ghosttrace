"""Build all execution graphs of the study and cache them.

python -m benchmarks.prepare --data data --cache cache
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from ghosttrace import Telemetry, inject
from ghosttrace.content import ContentStore, SentenceEncoder
from ghosttrace.graph import build_graph
from ghosttrace.localizer import sample_faults

from .datasets import load_all
from .protocol import CONDITIONS, DATA_SEED, VARIANTS, assign_folds, branch_donors, draws

VIEWS = ("ghost", "contracted", "sequence")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    traces = load_all(args.data)
    folds = assign_folds(traces)
    donors = branch_donors(traces, folds)
    index = [
        {
            "id": t.id,
            "dataset": t.metadata["dataset"],
            "group": t.metadata["group"],
            "error_family": t.metadata.get("error_family", ""),
            "spans": len(t),
            "fold": int(f),
        }
        for t, f in zip(traces, folds, strict=True)
    ]
    (args.cache / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")

    train, test = [], []
    for i, (trace, fold) in enumerate(zip(traces, folds, strict=True)):
        pool = donors[trace.metadata["dataset"], int(fold)]
        variants = [Telemetry(trace)]
        for j in range(1, VARIANTS + 1):
            rng = np.random.default_rng([DATA_SEED, 1, i, j])
            variants.append(inject(trace, sample_faults(rng), rng, pool))
        train.append(variants)
        test.append(
            {
                name: [
                    inject(trace, config, np.random.default_rng([DATA_SEED, 2, i, c, r]), pool)
                    for r in range(draws(name))
                ]
                for c, (name, config) in enumerate(CONDITIONS.items())
            }
        )

    store = ContentStore(SentenceEncoder())
    print(f"encoding the payloads of {len(traces)} traces", flush=True)
    store.add(r.observed for variants in train for r in variants)
    store.add(r.observed for group in test for runs in group.values() for r in runs)
    print(f"{len(store.table.array) - 1} distinct payloads", flush=True)

    for view in VIEWS:
        graphs = {
            "train": [[build_graph(r, store, view).compact() for r in v] for v in train],
            "test": [
                {c: [build_graph(r, store, view).compact() for r in runs] for c, runs in g.items()}
                for g in test
            ],
        }
        with open(args.cache / f"{view}.pkl", "wb") as out:
            pickle.dump(graphs, out, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"wrote {view} graphs", flush=True)


if __name__ == "__main__":
    main()
