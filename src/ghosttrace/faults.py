"""Controlled telemetry faults: missing records, lost payloads, retries and concurrent branches."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from .schema import Span, Stamp, Trace, stamp_spans

LOSS_MODES = ("random", "burst", "outage", "payload")

TRANSIENT_ERRORS = (
    "Error: HTTP 429 Too Many Requests. Retry after 20 seconds.",
    "TimeoutError: the request timed out after 60 s.",
    "ConnectionResetError: [Errno 104] Connection reset by peer",
    "openai.APIConnectionError: Connection error.",
    "HTTP 503 Service Unavailable: upstream connect error",
    "json.decoder.JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
    "exitcode: 1 (execution failed) Code output: Traceback (most recent call last): MemoryError",
    "playwright._impl._errors.TimeoutError: Page.goto: Timeout 30000ms exceeded.",
)


@dataclass(frozen=True, slots=True)
class FaultConfig:
    """Fault mix applied to a complete trace.

    loss: expected share of affected records.
    mode: ``random`` drops spans independently, ``burst`` drops contiguous runs, ``outage`` drops
        the records of one agent after another from a random onset, and ``payload`` keeps the record
        but removes its content.
    retry: probability that a worker or tool span is preceded by one to three failed attempts.
    fan_out: number of benign branches that run concurrently with the original one.
    shuffle: permute the recording order inside the layers of a layered run.
    """

    loss: float = 0.0
    mode: str = "random"
    retry: float = 0.0
    fan_out: int = 0
    shuffle: bool = False

    def __post_init__(self) -> None:
        if self.mode not in LOSS_MODES:
            raise ValueError(f"unknown loss mode {self.mode!r}, expected one of {LOSS_MODES}")
        if not 0 <= self.loss < 1 or not 0 <= self.retry <= 1 or self.fan_out < 0:
            raise ValueError(f"invalid fault configuration: {self}")


@dataclass(slots=True)
class Telemetry:
    """What a collector received from a run, and what it missed.

    ``dropped`` is ground truth for training and scoring. Localizers only ever see ``observed``.
    """

    observed: Trace
    dropped: dict[Stamp, Span] = field(default_factory=dict)


def inject(
    trace: Trace,
    config: FaultConfig,
    rng: np.random.Generator,
    donors: Sequence[Trace] = (),
) -> Telemetry:
    """Apply telemetry faults to a complete trace.

    ``donors`` supplies benign concurrent branches. Only spans that precede the annotated failure of
    a donor are used. Retries and fan-out leave layered runs unchanged, because their concurrency
    structure is fixed by the framework.
    """
    layered = trace.layered
    spans = list(trace.spans)
    if layered:
        if config.shuffle:
            spans = _shuffle_layers(spans, rng)
    else:
        if config.retry > 0:
            spans = _add_retries(trace.id, spans, config.retry, rng)
        if config.fan_out > 0 and donors:
            spans = _add_branches(spans, config.fan_out, donors, rng)
    spans = stamp_spans(spans, layered)

    hit = _select(spans, config, rng) if config.loss > 0 else set()
    if config.mode == "payload":
        observed = [
            replace(s, content="", observation="", payload_missing=True) if i in hit else s
            for i, s in enumerate(spans)
        ]
        return Telemetry(trace.with_spans(observed))
    return Telemetry(
        trace.with_spans([s for i, s in enumerate(spans) if i not in hit]),
        {spans[i].stamp: spans[i] for i in sorted(hit)},
    )


def failed_attempt(trace_id: str, span: Span, position: int) -> str:
    """Payload of an attempt that repeats the head of a span and ends in a transient error."""
    digest = int(hashlib.md5(f"{trace_id}{position}".encode()).hexdigest(), 16)
    return span.content[:240] + "\n" + TRANSIENT_ERRORS[digest % len(TRANSIENT_ERRORS)]


def _shuffle_layers(spans: list[Span], rng: np.random.Generator) -> list[Span]:
    layers: dict[int, list[Span]] = {}
    for span in spans:
        layers.setdefault(span.stamp.hop, []).append(span)
    out: list[Span] = []
    for hop in sorted(layers):
        layer = layers[hop]
        out.extend(layer[i] for i in _permutation(len(layer), rng))
    return out


def _permutation(n: int, rng: np.random.Generator) -> list[int]:
    order = list(range(n))
    rng.shuffle(order)
    return order


def _add_retries(trace_id: str, spans: list[Span], rate: float, rng) -> list[Span]:
    out: list[Span] = []
    for position, span in enumerate(spans):
        if span.role in ("worker", "tool") and rng.random() < rate:
            text = failed_attempt(trace_id, span, position)
            for attempt in range(int(rng.integers(1, 4))):
                failed = replace(
                    span,
                    id=f"{span.id}/attempt-{attempt + 1}",
                    content=text,
                    observation="",
                    attributes={},
                )
                out.append(failed)
                span = replace(span, parents=(failed.ref,))
        out.append(span)
    return out


def _add_branches(spans: list[Span], count: int, donors: Sequence[Trace], rng) -> list[Span]:
    root = spans[0]
    join = spans[-1] if len(spans) > 2 else None
    lanes = [spans[1:-1] if join is not None else spans[1:]]
    first_free = 1 + max(s.stamp.lane if s.stamp else 0 for s in spans)
    for k in range(count):
        donor = donors[int(rng.integers(len(donors)))]
        prefix = _benign_prefix(donor)
        if not prefix:
            continue
        branch: list[Span] = []
        for span in prefix[: min(30, max(3, len(spans)))]:
            parent = branch[-1] if branch else root
            branch.append(
                replace(
                    span,
                    id=f"branch-{k + 1}/{span.id}",
                    parents=(parent.ref,),
                    stamp=Stamp(first_free + k, len(branch)),
                    attributes={},
                )
            )
        lanes.append(branch)

    cursor, middle = [0] * len(lanes), []
    while any(c < len(lane) for c, lane in zip(cursor, lanes, strict=True)):
        left = np.array([len(lane) - c for c, lane in zip(cursor, lanes, strict=True)], float)
        k = int(rng.choice(len(lanes), p=left / left.sum()))
        middle.append(lanes[k][cursor[k]])
        cursor[k] += 1
    if join is None:
        return [root, *middle]
    tails = tuple(lane[-1].ref for lane in lanes[1:])
    return [root, *middle, replace(join, parents=join.parents + tails)]


def _benign_prefix(donor: Trace) -> list[Span]:
    if donor.failure is None:
        return donor.spans[1:]
    failed = [i for i, s in enumerate(donor.spans) if s.id in donor.failure.spans]
    return donor.spans[1 : min(failed)] if failed else []


def _select(spans: list[Span], config: FaultConfig, rng: np.random.Generator) -> set[int]:
    n = len(spans)
    target = round(config.loss * n)
    chosen: list[int]
    if config.mode in ("random", "payload"):
        chosen = np.flatnonzero(rng.random(n) < config.loss).tolist()
    elif config.mode == "burst":
        hit: set[int] = set()
        while len(hit) < target:
            start = int(rng.integers(n))
            hit.update(range(start, min(n, start + int(rng.geometric(1 / 3)))))
        chosen = sorted(hit)[:target]
    else:
        hit = set()
        agents = sorted({s.agent for s in spans})
        rng.shuffle(agents)
        for agent in agents:
            if len(hit) >= target:
                break
            own = [i for i, s in enumerate(spans) if s.agent == agent]
            own = own[int(rng.integers(max(1, len(own)))) :]
            hit.update(own[: target - len(hit)])
        chosen = sorted(hit)
    return set(chosen[: max(0, n - 2)] if len(chosen) > n - 2 else chosen)
