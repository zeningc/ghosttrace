"""High-level interface: train, apply, save and load a localizer."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .content import ContentStore, Encoder, SentenceEncoder, make_encoder
from .faults import LOSS_MODES, FaultConfig, Telemetry, inject
from .graph import ExecutionGraph, build_graph
from .metrics import Outcome, score_prediction
from .models import Scorer, create
from .schema import Stamp, Trace
from .training import balance_weights

PRETRAINED = Path(__file__).parent / "weights" / "ghosttrace-base.pt"
_FORMAT = 1


@dataclass(frozen=True, slots=True)
class Suspect:
    """A candidate for the decisive span."""

    span_id: str
    probability: float
    missing: bool
    agent: str
    """The recorded agent, or the most likely one if the record is missing."""
    agent_confidence: float
    stamp: Stamp | None = None
    preview: str = ""


@dataclass(frozen=True, slots=True)
class Diagnosis:
    """Ranked explanation of a failed run."""

    trace_id: str
    spans: list[Suspect]
    agents: dict[str, float]
    evidence_loss: float
    """Share of the blame that falls on spans without a record."""
    path: list[str] = field(default_factory=list)
    """Most influential dependency chain from the top suspect to the end of the run."""

    @property
    def decisive(self) -> Suspect:
        return self.spans[0]

    @property
    def agent(self) -> str:
        return next(iter(self.agents))

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for span in out["spans"]:
            span["stamp"] = None if span["stamp"] is None else list(span["stamp"])
        return out

    def render(self, top: int = 3) -> str:
        """Plain-text report."""
        lines = [f"trace {self.trace_id}", "", "  suspect spans"]
        for rank, s in enumerate(self.spans[:top], 1):
            place = "" if s.stamp is None else f" lane {s.stamp.lane} hop {s.stamp.hop}"
            agent = f"{s.agent} ({s.agent_confidence:.0%})" if s.missing else s.agent
            note = "  [record missing]" if s.missing else ""
            lines.append(f"  {rank}. {s.probability:6.1%}  {s.span_id}{place}  {agent}{note}")
            if s.preview:
                lines.append(f"             {s.preview}")
        lines += ["", "  responsible agent"]
        lines += [f"     {p:6.1%}  {agent}" for agent, p in list(self.agents.items())[:top]]
        lines += ["", f"  evidence loss {self.evidence_loss:.1%}"]
        if len(self.path) > 1:
            lines.append("  propagation   " + " -> ".join(self.path))
        return "\n".join(lines)


class Localizer:
    """Finds the decisive span and the responsible agent of a failed run.

    >>> localizer = Localizer.pretrained()          # doctest: +SKIP
    >>> print(localizer.localize(trace).render())   # doctest: +SKIP

    ``method`` is any name listed by ``ghosttrace.models.available()``.
    """

    def __init__(
        self, method: str = "ghosttrace", encoder: Encoder | None = None, **options: Any
    ) -> None:
        self.method = method
        self.encoder = encoder or SentenceEncoder()
        self.scorer: Scorer = create(method, **options)

    # ---------------------------------------------------------------------------------- inference

    def localize(self, trace: Trace) -> Diagnosis:
        return self.localize_all([trace])[0]

    def localize_all(self, traces: Sequence[Trace]) -> list[Diagnosis]:
        store = ContentStore(self.encoder)
        store.add(traces)
        graphs = [build_graph(t, store, self.scorer.view) for t in traces]
        probabilities = self.scorer.predict(graphs)
        return [
            self._diagnose(t, g, p) for t, g, p in zip(traces, graphs, probabilities, strict=True)
        ]

    def _diagnose(self, trace: Trace, graph: ExecutionGraph, probability: np.ndarray) -> Diagnosis:
        spans = {s.id: s for s in trace.spans}
        stamps = {p.id: p.stamp for s in trace.spans for p in s.parents}
        suspects = []
        for i in np.argsort(-probability, kind="stable"):
            span_id = graph.span_ids[i]
            span = spans.get(span_id)
            best = int(graph.identity[i].argmax())
            suspects.append(
                Suspect(
                    span_id=span_id,
                    probability=float(probability[i]),
                    missing=span is None,
                    agent=graph.agents[best],
                    agent_confidence=float(graph.identity[i, best]),
                    stamp=span.stamp if span else stamps.get(span_id) or _parse_stamp(span_id),
                    preview=_preview(span.content) if span else "",
                )
            )
        blame = probability @ graph.identity
        order = np.argsort(-blame, kind="stable")
        influence = self.scorer.edge_weights(graph)
        path = [] if influence is None else strongest_path(influence, int(np.argmax(probability)))
        return Diagnosis(
            trace_id=trace.id,
            spans=suspects,
            agents={graph.agents[k]: float(blame[k]) for k in order},
            evidence_loss=float(probability[graph.ghost].sum()),
            path=[graph.span_ids[i] for i in path],
        )

    # ----------------------------------------------------------------------- training, evaluation

    def fit(
        self,
        traces: Sequence[Trace],
        *,
        variants: int = 7,
        seed: int = 0,
        balance: Callable[[Trace], str] | None = None,
    ) -> Localizer:
        """Train on annotated complete traces.

        Every trace is expanded into ``variants`` copies with sampled telemetry faults. ``balance``
        optionally maps a trace to a group. Groups are then weighted by the inverse square root of
        their size, so that a large source does not dominate a small one.
        """
        unlabeled = [t.id for t in traces if t.failure is None]
        if unlabeled:
            raise ValueError(f"{len(unlabeled)} traces have no annotated failure: {unlabeled[:3]}")
        runs = [
            [Telemetry(t), *augment(t, traces, variants, (seed, i))] for i, t in enumerate(traces)
        ]
        store = ContentStore(self.encoder)
        store.add(r.observed for group in runs for r in group)
        graphs = [[build_graph(r, store, self.scorer.view).compact() for r in g] for g in runs]
        weights = None if balance is None else balance_weights([balance(t) for t in traces])
        self.scorer.fit(graphs, weights, seed)
        return self

    def evaluate(
        self,
        traces: Sequence[Trace],
        faults: FaultConfig | None = None,
        *,
        donors: Sequence[Trace] = (),
        draws: int = 1,
        seed: int = 0,
    ) -> dict[str, float]:
        """Mean metrics on annotated complete traces, optionally after injecting faults.

        ``donors`` supplies concurrent branches and defaults to the evaluated traces.
        """
        faults = faults or FaultConfig()
        runs = [
            inject(t, faults, np.random.default_rng([seed, i, d]), _donors(t, donors or traces))
            for i, t in enumerate(traces)
            for d in range(draws)
        ]
        store = ContentStore(self.encoder)
        store.add(r.observed for r in runs)
        graphs = [build_graph(r, store, self.scorer.view) for r in runs]
        outcomes = [
            score_prediction(g, p) for g, p in zip(graphs, self.scorer.predict(graphs), strict=True)
        ]
        means = np.mean(outcomes, axis=0)
        return dict(zip(Outcome._fields, map(float, means), strict=True))

    # -------------------------------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        torch.save(
            {
                "format": _FORMAT,
                "method": self.method,
                "encoder": self.encoder.name,
                "scorer": self.scorer.state(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, encoder: Encoder | None = None) -> Localizer:
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != _FORMAT:
            raise ValueError(f"{path} is not a ghosttrace model")
        encoder = encoder or make_encoder(data["encoder"])
        if encoder.name != data["encoder"]:
            raise ValueError(f"model was trained with {data['encoder']!r}, got {encoder.name!r}")
        localizer = cls(data["method"], encoder)
        localizer.scorer.load_state(data["scorer"])
        return localizer

    @classmethod
    def pretrained(cls) -> Localizer:
        """The model shipped with the package."""
        return cls.load(PRETRAINED)


def sample_faults(rng: np.random.Generator) -> FaultConfig:
    """Draw a fault mix for training: loss, retries, fan-out or all of them."""
    kind = rng.integers(5)
    loss, mode, retry, fan_out = 0.0, "random", 0.0, 0
    if kind in (0, 1, 4):
        loss = float(rng.uniform(0.05, 0.5))
        mode = str(rng.choice(LOSS_MODES, p=[0.4, 0.2, 0.2, 0.2]))
    if kind in (2, 4):
        retry = float(rng.uniform(0.1, 0.6))
    if kind in (3, 4):
        fan_out = int(rng.integers(1, 4))
    return FaultConfig(loss, mode, retry, fan_out, shuffle=fan_out > 0)


def augment(
    trace: Trace, donors: Iterable[Trace], count: int, key: Sequence[int]
) -> list[Telemetry]:
    """Faulted copies of a trace. Branches come from other runs of the same framework."""
    donors = _donors(trace, donors)
    out = []
    for j in range(1, count + 1):
        rng = np.random.default_rng([*key, j])
        out.append(inject(trace, sample_faults(rng), rng, donors))
    return out


def _donors(trace: Trace, pool: Iterable[Trace]) -> list[Trace]:
    return [d for d in pool if d.id != trace.id and d.framework == trace.framework]


def strongest_path(influence: np.ndarray, start: int) -> list[int]:
    """Path from ``start`` to the last node with the largest product of edge weights.

    ``influence[child, parent]`` holds the weights. Nodes are in topological order.
    """
    n = len(influence)
    best = np.zeros(n)
    best[start] = 1.0
    previous = np.full(n, -1)
    for child in range(start + 1, n):
        value = influence[child, :child] * best[:child]
        k = int(np.argmax(value)) if child else 0
        if value[k] > 0:
            best[child], previous[child] = value[k], k
    if best[-1] == 0:
        return [start]
    path = [n - 1]
    while path[-1] != start:
        path.append(int(previous[path[-1]]))
    return path[::-1]


def _preview(text: str, width: int = 88) -> str:
    line = " ".join(text.split())
    return line if len(line) <= width else line[: width - 3] + "..."


def _parse_stamp(span_id: str) -> Stamp | None:
    head, *position = span_id.split(":")
    if head == "ghost" and len(position) == 2:
        return Stamp(int(position[0]), int(position[1]))
    return None
