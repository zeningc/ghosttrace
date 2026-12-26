"""TraceElephant: human-annotated failures with full model inputs."""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ghosttrace import Failure, Span, Trace
from ghosttrace.schema import infer_role

SYSTEMS = {
    "captain-agent": ("TE-Cap", "captain"),
    "magentic-one": ("TE-Mag", "magentic"),
    "swe-agent": ("TE-SWE", "swe"),
}


def load(root: Path) -> Iterator[Trace]:
    from . import chain

    folders = sorted(root.glob("data/*/*"))
    if not folders:
        raise FileNotFoundError(f"no traces in {root / 'data'}")
    for folder in folders:
        meta = json.loads((folder / "trace_metadata.json").read_text(encoding="utf-8"))
        steps = json.loads((folder / "step_records.json").read_text(encoding="utf-8"))
        try:
            mistake = int(str(meta.get("mistake_step")).strip())
        except ValueError:
            continue
        failed = [i for i, step in enumerate(steps) if int(step["step_id"]) == mistake]
        if not failed or len(steps) < 2:
            continue
        spans = [_span(i, step) for i, step in enumerate(steps)]
        dataset, framework = SYSTEMS[meta["system_name"]]
        yield Trace(
            id=f"TE_{folder.name}",
            spans=chain(spans),
            task=meta["task_instruction"],
            framework=framework,
            failure=Failure(
                tuple(spans[i].id for i in failed), tuple(sorted({spans[i].agent for i in failed}))
            ),
            metadata={"dataset": dataset},
        )


def _span(index: int, step: dict[str, Any]) -> Span:
    agent = step.get("agent_name") or "unknown"
    return Span(
        id=f"s{index}",
        agent=agent,
        content=_completion_text(step.get("output")),
        role=infer_role(agent),
        observation=_last_message(str(step.get("input"))[-6000:]),
    )


def _completion_text(output: Any) -> str:
    """Text and tool calls of a chat completion that is stored as a Python literal."""
    try:
        data = ast.literal_eval(output) if isinstance(output, str) else output
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return str(output)
    if not isinstance(data, dict) or "choices" not in data:
        return str(output)
    message = data["choices"][0]["message"]
    text = message.get("content") or ""
    if not isinstance(text, str):
        text = json.dumps(text)
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        text += f"\n[tool_call] {function.get('name')} {function.get('arguments')}"
    return text


def _last_message(model_input: str) -> str:
    marker = "'content': "
    start = model_input.rfind(marker)
    tail = model_input[start + len(marker) :] if start >= 0 else model_input[-1500:]
    return tail[:1500]
