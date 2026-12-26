"""Evaluation protocol: telemetry conditions, task-disjoint folds and branch donors."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from ghosttrace import FaultConfig, Trace

SEEDS = (10, 11, 12, 13, 14)
FOLDS = 5
DRAWS = 3
VARIANTS = 7
DATA_SEED = 1

CONDITIONS: dict[str, FaultConfig] = {
    "complete": FaultConfig(),
    **{f"random-{p}": FaultConfig(loss=p / 100) for p in (10, 20, 30, 40, 50)},
    **{
        f"{mode}-{p}": FaultConfig(loss=p / 100, mode=mode)
        for mode in ("burst", "outage", "payload")
        for p in (10, 30, 50)
    },
    **{f"retry-{p}": FaultConfig(retry=p / 100) for p in (20, 40, 60)},
    **{f"fanout-{k}": FaultConfig(fan_out=k, shuffle=True) for k in (1, 2, 3)},
    "stress": FaultConfig(loss=0.3, retry=0.3, fan_out=2, shuffle=True),
}
FAMILIES: dict[str, tuple[str, ...]] = {
    "complete": ("complete",),
    "loss": tuple(c for c in CONDITIONS if c.startswith(("random", "burst", "outage", "payload"))),
    "retries": tuple(c for c in CONDITIONS if c.startswith("retry")),
    "fan-out": tuple(c for c in CONDITIONS if c.startswith("fanout")),
    "stress": ("stress",),
}
# Small sets first, so that the greedy assignment balances them best.
_ORDER = ("WW-HC", "TE-Mag", "TE-Cap", "TE-SWE", "WW-AG", "Pro-Mag", "Pro-Deb", "Pro-DyL")


def draws(condition: str) -> int:
    return 1 if condition == "complete" else DRAWS


def assign_folds(traces: Sequence[Trace], seed: int = DATA_SEED) -> np.ndarray:
    """Balanced folds in which every task occurs in one fold only, across all benchmarks."""
    rng = np.random.default_rng(seed)
    fold_of: dict[str, int] = {}
    load: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(FOLDS))
    for dataset in _ORDER:
        size = Counter(t.metadata["group"] for t in traces if t.metadata["dataset"] == dataset)
        groups = sorted(size)
        rng.shuffle(groups)
        for group in groups:
            if group not in fold_of:
                fold_of[group] = int(np.argmin(load[dataset] + rng.random(FOLDS) * 0.01))
            load[dataset][fold_of[group]] += size[group]
    return np.array([fold_of[t.metadata["group"]] for t in traces])


def branch_donors(traces: Sequence[Trace], folds: np.ndarray) -> dict[tuple[str, int], list[Trace]]:
    """Runs of the same system and fold that contain at least one benign span after the first."""
    donors: dict[tuple[str, int], list[Trace]] = defaultdict(list)
    for trace, fold in zip(traces, folds, strict=True):
        failed = set(trace.failure.spans)
        first = next(i for i, s in enumerate(trace.spans) if s.id in failed)
        if first >= 2:
            donors[trace.metadata["dataset"], int(fold)].append(trace)
    return donors
