"""Loaders that map the public benchmarks to ``ghosttrace.Trace``."""

from __future__ import annotations

import re
from pathlib import Path

from ghosttrace import ParentRef, Span, Stamp, Trace

from . import traceelephant, whowhen, whowhen_pro

SETS: dict[str, tuple[str, ...]] = {
    "WW-AG": ("WW-AG",),
    "WW-HC": ("WW-HC",),
    "TE": ("TE-Cap", "TE-Mag", "TE-SWE"),
    "Pro-MO": ("Pro-Mag",),
    "Pro-Par": ("Pro-Deb", "Pro-DyL"),
}
HUMAN_ANNOTATED = ("WW-AG", "WW-HC", "TE")
FAULT_INJECTED = ("Pro-MO", "Pro-Par")


def load_all(root: Path) -> list[Trace]:
    """All 1,356 traces of the study, in a fixed order."""
    traces = [
        *whowhen.load(root / "whowhen"),
        *traceelephant.load(root / "traceelephant"),
        *whowhen_pro.load(root / "whowhen_pro"),
    ]
    for trace in traces:
        words = re.sub(r"[^a-z0-9]+", " ", trace.task.lower()).strip()
        trace.metadata["group"] = words[:120]
    return traces


def chain(spans: list[Span]) -> list[Span]:
    """Link the spans of a sequential log."""
    for hop, span in enumerate(spans):
        span.stamp = Stamp(0, hop)
        span.parents = (spans[hop - 1].ref,) if hop else ()
    return spans


def layers(groups: list[list[Span]]) -> list[Span]:
    """Link synchronous layers in which every span reads the whole previous layer."""
    previous: tuple[ParentRef, ...] = ()
    for hop, group in enumerate(groups):
        for lane, span in enumerate(group):
            span.stamp = Stamp(lane, hop)
            span.parents = previous
        previous = tuple(span.ref for span in group)
    return [span for group in groups for span in group]
