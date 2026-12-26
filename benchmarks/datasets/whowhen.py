"""Who&When: human-annotated failures of algorithm-generated and hand-crafted teams."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from ghosttrace import Failure, Span, Trace
from ghosttrace.schema import infer_role

SUBSETS = {"Algorithm-Generated": ("WW-AG", "captain"), "Hand-Crafted": ("WW-HC", "magentic")}


def load(root: Path) -> Iterator[Trace]:
    from . import chain

    for folder, (dataset, framework) in SUBSETS.items():
        files = sorted((root / "Who&When" / folder).glob("*.json"), key=lambda p: int(p.stem))
        if not files:
            raise FileNotFoundError(f"no traces in {root / 'Who&When' / folder}")
        for path in files:
            record = json.loads(path.read_text(encoding="utf-8"))
            spans = [_span(i, turn) for i, turn in enumerate(record["history"])]
            step = int(record["mistake_step"])
            if len(spans) < 2 or step >= len(spans):
                continue
            yield Trace(
                id=f"{dataset}_{path.stem}",
                spans=chain(spans),
                task=record["question"],
                framework=framework,
                failure=Failure((spans[step].id,), (spans[step].agent,)),
                metadata={"dataset": dataset},
            )


def _span(index: int, turn: dict) -> Span:
    raw = turn.get("name") or turn["role"]
    agent = re.sub(r"\s*\(.*\)", "", raw).strip()
    suffix = raw[len(agent) :].strip()  # e.g. "(-> WebSurfer)" for a delegation
    content = turn["content"]
    return Span(
        id=f"s{index}",
        agent=agent,
        content=content if isinstance(content, str) else json.dumps(content),
        role=infer_role(agent),
        delegates_to=suffix if "->" in suffix else "",
    )
