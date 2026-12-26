"""Reading and writing traces."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from ..schema import Trace, TraceError
from .messages import from_messages
from .otlp import from_otlp

__all__ = ["from_messages", "from_otlp", "load_traces", "save_traces"]


def load_traces(path: str | Path) -> list[Trace]:
    """Read traces from a ``.json`` or ``.jsonl`` file and detect the format.

    Supported are the native format, OTLP/JSON exports and chat logs.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    try:
        documents = [json.loads(text)]
    except json.JSONDecodeError:
        try:
            documents = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as error:
            raise TraceError(f"{path} is neither JSON nor JSON Lines: {error}") from None
    if len(documents) == 1 and _is_trace_list(documents[0]):
        documents = documents[0]
    if documents and all(_is_otlp(d) for d in documents):
        merged = {"resourceSpans": [r for d in documents for r in d["resourceSpans"]]}
        return from_otlp(merged)
    traces = []
    for i, document in enumerate(documents):
        name = path.stem if len(documents) == 1 else f"{path.stem}-{i}"
        traces.append(_parse(document, name))
    return traces


def save_traces(traces: Iterable[Trace], path: str | Path) -> None:
    """Write traces in the native format, one JSON object per line."""
    with open(path, "w", encoding="utf-8") as out:
        for trace in traces:
            out.write(json.dumps(trace.to_dict(), ensure_ascii=False) + "\n")


def _is_otlp(document: Any) -> bool:
    return isinstance(document, dict) and "resourceSpans" in document


def _is_trace_list(document: Any) -> bool:
    keys = {"spans", "messages", "history", "resourceSpans"}
    return (
        isinstance(document, list)
        and bool(document)
        and all(isinstance(d, dict) and keys & d.keys() for d in document)
    )


def _parse(document: Any, name: str) -> Trace:
    if isinstance(document, dict) and "spans" in document:
        return Trace.from_dict({"trace_id": name, **document})
    if isinstance(document, dict):
        messages = document.get("messages") or document.get("history")
        if messages:
            return from_messages(
                messages,
                trace_id=str(document.get("trace_id") or document.get("id") or name),
                task=str(document.get("task") or document.get("question") or ""),
            )
    if isinstance(document, list):
        return from_messages(document, trace_id=name)
    raise TraceError(f"{name}: unknown trace format")
