"""Aggregate cross-validation runs into tables.

python -m benchmarks.summarize --runs runs --output benchmarks/results
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ghosttrace.metrics import Outcome, holm, paired_bootstrap

from .datasets import FAULT_INJECTED, HUMAN_ANNOTATED, SETS
from .protocol import CONDITIONS, FAMILIES, draws

REFERENCE = "ghosttrace"
METRICS = ("step", "agent", "hit3")
COLUMN = {name: i for i, name in enumerate(Outcome._fields)}
BASELINES = (
    "pagerank",
    "agenttrace",
    "lightgbm",
    "mlp",
    "bilstm",
    "gat",
    "stemp-trace",
    "dcsem-trace",
    "eigf-trace",
    "gat-ghost",
)


class Runs:
    """Per-trace outcomes of all methods, averaged over draws and seeds."""

    def __init__(self, folder: Path, index: list[dict]) -> None:
        self.files: dict[str, list[dict[str, np.ndarray]]] = defaultdict(list)
        for path in sorted(folder.glob("*.npz")):
            self.files[path.stem.rpartition(".")[0]].append(dict(np.load(path)))
        if not self.files:
            raise FileNotFoundError(f"no runs in {folder}")
        dataset = np.array([t["dataset"] for t in index])
        self.sets = {name: np.isin(dataset, members) for name, members in SETS.items()}
        self.groups = [t["group"] for t in index]

    def seeds(self, method: str, condition: str, metric: str) -> np.ndarray:
        """Shape (seeds, traces)."""
        k = COLUMN[metric]
        return np.stack(
            [run[condition][:, : draws(condition), k].mean(1) for run in self.files[method]]
        )

    def traces(self, method: str, family: str, metric: str) -> np.ndarray:
        return np.mean([self.seeds(method, c, metric).mean(0) for c in FAMILIES[family]], 0)

    def macro(self, values: np.ndarray) -> float:
        return float(np.mean([values[mask].mean() for mask in self.sets.values()]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("tables"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    index = json.loads((args.cache / "index.json").read_text(encoding="utf-8"))
    runs = Runs(args.runs, index)

    _write(args.output / "complete.csv", _complete(runs))
    _write(args.output / "families.csv", _families(runs))
    _write(args.output / "conditions.csv", _conditions(runs))
    _write(args.output / "lost_decisive_span.csv", _lost(runs))
    if REFERENCE in runs.files:
        _write(args.output / "paired_gain.csv", _paired(runs))
    for row in _families(runs):
        print("  ".join(f"{v:>9}" if i else f"{v:<28}" for i, v in enumerate(row[:10])))


def _complete(runs: Runs) -> list[list]:
    rows = [["method", "seeds", *(f"{s} {m}" for s in SETS for m in ("step", "agent"))]]
    rows[0] += ["macro step", "macro agent", "macro hit3", "macro step sd"]
    for method, files in runs.files.items():
        row: list = [method, len(files)]
        for mask in runs.sets.values():
            for metric in ("step", "agent"):
                row.append(_pct(runs.seeds(method, "complete", metric)[:, mask].mean()))
        row += [_pct(runs.macro(runs.traces(method, "complete", m))) for m in METRICS]
        spread = [runs.macro(seed) for seed in runs.seeds(method, "complete", "step")]
        row.append(_pct(np.std(spread, ddof=1)) if len(spread) > 1 else "")
        rows.append(row)
    return rows


def _families(runs: Runs) -> list[list]:
    rows = [["method", *(f"{f} {m}" for f in FAMILIES for m in METRICS)]]
    for method in runs.files:
        rows.append(
            [method]
            + [_pct(runs.macro(runs.traces(method, f, m))) for f in FAMILIES for m in METRICS]
        )
    return rows


def _conditions(runs: Runs) -> list[list]:
    rows = [["method", "condition", "metric", *SETS, "macro"]]
    for method in runs.files:
        for condition in CONDITIONS:
            for metric in METRICS:
                values = runs.seeds(method, condition, metric).mean(0)
                per_set = [_pct(values[mask].mean()) for mask in runs.sets.values()]
                rows.append([method, condition, metric, *per_set, _pct(runs.macro(values))])
    return rows


def _lost(runs: Runs) -> list[list]:
    """Hit@3 on traces whose decisive span was lost or kept, and the evidence-loss alarm."""
    from sklearn.metrics import roc_auc_score

    rows = [["method", "condition", "lost traces", "hit3 lost", "hit3 kept", "alarm auroc"]]
    for method, files in runs.files.items():
        for condition in CONDITIONS:
            if not condition.startswith(("random", "burst", "outage", "stress")):
                continue
            lost = files[0][condition][..., COLUMN["decisive_lost"]].astype(bool)
            hits = np.mean([f[condition][..., COLUMN["hit3"]] for f in files], 0)
            alarms = [f[condition][..., COLUMN["evidence_loss"]].ravel() for f in files]
            auroc = [roc_auc_score(lost.ravel(), a) for a in alarms if a.max() > 0]
            rows.append(
                [
                    method,
                    condition,
                    int(lost.sum()),
                    _pct(hits[lost].mean()),
                    _pct(hits[~lost].mean()),
                    round(float(np.mean(auroc)), 3) if auroc else "",
                ]
            )
    return rows


def _paired(runs: Runs) -> list[list]:
    strata = {
        "all": runs.sets,
        "human": {s: runs.sets[s] for s in HUMAN_ANNOTATED},
        "injected": {s: runs.sets[s] for s in FAULT_INJECTED},
    }
    rows = [["versus", "traces", "family", "metric", "gain", "low", "high", "p", "p holm"]]
    tested = {}
    for method in runs.files:
        if method == REFERENCE:
            continue
        for family in FAMILIES:
            for metric in METRICS:
                difference = runs.traces(REFERENCE, family, metric)
                difference = difference - runs.traces(method, family, metric)
                for name, sets in strata.items():
                    result = paired_bootstrap(difference, runs.groups, sets)
                    if name == "all" and metric == "step" and method in BASELINES:
                        tested[f"{method}|{family}"] = result.p_value
                    rows.append(
                        [
                            method,
                            name,
                            family,
                            metric,
                            *map(_pct, result[:3]),
                            round(result.p_value, 5),
                        ]
                    )
    adjusted = holm(tested)
    for row in rows[1:]:
        key = f"{row[0]}|{row[2]}"
        row.append(
            round(adjusted[key], 5) if row[1:4:2] == ["all", "step"] and key in adjusted else ""
        )
    return rows


def _pct(value: float) -> float:
    return round(100 * float(value), 2)


def _write(path: Path, rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as out:
        csv.writer(out).writerows(rows)


if __name__ == "__main__":
    main()
