"""Who&When Pro: errors injected into successful runs at a known step.

Text traces of Magentic-One, multi-agent debate and DyLAN are used. Injection metadata is only read
to derive the labels and never enters a span.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ghosttrace import Failure, Span, Trace
from ghosttrace.schema import infer_role

FRAMEWORKS = {"magentic-one": "Pro-Mag", "debate": "Pro-Deb", "dylan": "Pro-DyL"}


def load(root: Path) -> Iterator[Trace]:
    from . import layers

    with open(root / "text.jsonl", encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            framework = record["framework"]
            if framework not in FRAMEWORKS:
                continue
            groups, injected = _parse(json.loads(record["trajectory"]))
            spans = layers(groups)
            if len(spans) < 2 or not injected:
                continue
            if framework == "magentic-one" and spans[-1].id in injected:
                continue  # the fault must be followed by at least one span
            agents = tuple(sorted({s.agent for s in spans if s.id in injected}))
            yield Trace(
                id=record["id"],
                spans=spans,
                task=json.loads(record["task"])["query"],
                framework=framework,
                failure=Failure(tuple(injected), agents),
                metadata={
                    "dataset": FRAMEWORKS[framework],
                    "error_family": json.loads(record["ground_truth"])["mode"][:1],
                },
            )


def _parse(trajectory: list[dict[str, Any]]) -> tuple[list[list[Span]], list[str]]:
    groups: list[list[Span]] = []
    injected: list[str] = []
    count = 0
    for step in trajectory:
        if step.get("kind") in ("user", "final_answer"):
            continue
        group = []
        for turn in step.get("turns", [step]):
            span_id = f"s{count}"
            count += 1
            phase = turn.get("phase")
            if turn.get("is_injected") if phase is None else "injected" in phase:
                injected.append(span_id)
            group.append(_turn(span_id, turn) if "turns" in step else _step(span_id, step))
        groups.append(group)
    return groups, injected


def _turn(span_id: str, turn: dict[str, Any]) -> Span:
    return Span(id=span_id, agent=turn["agent_id"], content=turn["output"] or "")


def _step(span_id: str, step: dict[str, Any]) -> Span:
    agent = step.get("agent") or step.get("agent_id")
    content = step.get("output") or ""
    if step.get("tool_actions"):
        content += "\n" + json.dumps(step["tool_actions"])[:3000]
    return Span(
        id=span_id, agent=agent, content=content, role=infer_role(step.get("role") or agent)
    )
