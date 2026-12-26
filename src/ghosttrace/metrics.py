"""Localization metrics and task-level significance tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from .graph import ExecutionGraph


class Outcome(NamedTuple):
    """Result of one prediction. All values lie between zero and one."""

    step: float
    """The top-ranked span is decisive."""
    agent: float
    """The top-ranked agent is responsible."""
    hit3: float
    """A decisive span is among the top three."""
    reciprocal_rank: float
    evidence_loss: float
    """Probability mass on ghosts."""
    decisive_lost: float
    """The record of every decisive span is missing."""
    recoverable: float
    """A decisive span is among the candidates."""


def score_prediction(graph: ExecutionGraph, probability: np.ndarray) -> Outcome:
    """Compare a prediction with the annotation.

    A lost decisive span counts as found only if the corresponding ghost is ranked. If it cannot be
    recovered, the prediction is a miss.
    """
    if graph.decisive is None:
        raise ValueError(f"trace {graph.trace_id!r} has no annotated failure")
    order = np.argsort(-probability)
    agent = graph.agents[int(np.argmax(probability @ graph.identity))]
    rank = np.argsort(order)
    found = np.flatnonzero(graph.decisive)
    return Outcome(
        step=float(graph.decisive[int(np.argmax(probability))]),
        agent=float(agent in graph.responsible),
        hit3=float(graph.decisive[order[:3]].any()),
        reciprocal_rank=1 / (1 + rank[found].min()) if len(found) else 0.0,
        evidence_loss=float(probability[graph.ghost].sum()),
        decisive_lost=float(graph.decisive_lost),
        recoverable=float(len(found) > 0),
    )


class Interval(NamedTuple):
    mean: float
    low: float
    high: float
    p_value: float


def paired_bootstrap(
    difference: np.ndarray,
    clusters: Sequence[str],
    strata: Mapping[str, np.ndarray] | None = None,
    resamples: int = 4000,
    seed: int = 0,
) -> Interval:
    """Confidence interval of a paired difference, resampling whole clusters such as tasks.

    ``strata`` maps names to boolean masks. The statistic is the unweighted mean over strata.
    """
    difference = np.asarray(difference, float)
    masks = [np.ones(len(difference), bool)] if strata is None else list(strata.values())
    names, member = np.unique(np.asarray(clusters), return_inverse=True)
    rng = np.random.default_rng(seed)
    counts = np.stack(
        [
            np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))
            for _ in range(resamples)
        ]
    )
    weight = counts[:, member].astype(float)
    means = np.mean([weight[:, m] @ difference[m] / weight[:, m].sum(1) for m in masks], 0)
    tail = min((means <= 0).sum() + 1, (means >= 0).sum() + 1)
    return Interval(
        float(np.mean([difference[m].mean() for m in masks])),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
        float(min(1.0, 2 * tail / (resamples + 1))),
    )


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values for a family of comparisons."""
    adjusted, running = {}, 0.0
    for i, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, p * (len(p_values) - i)))
        adjusted[name] = running
    return adjusted
