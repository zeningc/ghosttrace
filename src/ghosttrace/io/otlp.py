"""OpenTelemetry traces in OTLP/JSON encoding.

Spans are read according to the GenAI semantic conventions. The attribute names of OpenInference and
OpenLLMetry are accepted as fallbacks.

Causal links are taken from the attributes ``ghosttrace.lane``, ``ghosttrace.hop`` and
``ghosttrace.parents`` if the producer writes them (see ``ghosttrace.tracing``). Otherwise a span is
linked to the operations that finished last before it started. Links of the second kind order the
trace correctly, but they do not reveal missing records.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from typing import Any

from ..schema import (
    ParentRef,
    Span,
    Stamp,
    Trace,
    TraceError,
    infer_role,
    resolve_references,
)

LANE, HOP, PARENTS = "ghosttrace.lane", "ghosttrace.hop", "ghosttrace.parents"
FORK, DELEGATE = "ghosttrace.fork", "ghosttrace.delegates_to"
TASK, ROSTER = "ghosttrace.task", "ghosttrace.roster"

_OUTPUT = (
    "gen_ai.output.messages",
    "gen_ai.tool.call.result",
    "output.value",
    "gen_ai.completion",
    "gen_ai.completion.0.content",
    "traceloop.entity.output",
)
_INPUT = (
    "gen_ai.input.messages",
    "gen_ai.tool.call.arguments",
    "input.value",
    "gen_ai.prompt",
    "traceloop.entity.input",
)
_AGENT = ("gen_ai.agent.name", "agent.name", "traceloop.entity.name")
_KIND = ("gen_ai.operation.name", "openinference.span.kind", "traceloop.span.kind")
_ERROR = 2


def from_otlp(document: Mapping[str, Any]) -> list[Trace]:
    """Convert an OTLP/JSON document. Every trace id yields one trace."""
    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for resource in document.get("resourceSpans", ()):
        for scope in resource.get("scopeSpans", ()):
            for raw in scope.get("spans", ()):
                raw = {**raw, "attributes": _attributes(raw.get("attributes", ()))}
                by_trace[raw["traceId"]].append(raw)
    if not by_trace:
        raise TraceError("the OTLP document contains no spans")
    return [_convert(trace_id, spans) for trace_id, spans in by_trace.items()]


def to_attributes(span: Span) -> dict[str, Any]:
    """Attributes that carry the causal context of a span into any OpenTelemetry exporter."""
    out: dict[str, Any] = {"gen_ai.agent.name": span.agent}
    if span.stamp is not None:
        out[LANE], out[HOP] = span.stamp
    out[PARENTS] = [_format_ref(p) for p in span.parents]
    if span.forked_from is not None:
        out[FORK] = "{}:{}".format(*span.forked_from)
    if span.delegates_to:
        out[DELEGATE] = span.delegates_to
    return out


def _convert(trace_id: str, raw: list[dict[str, Any]]) -> Trace:
    by_id = {s["spanId"]: s for s in raw}
    operations = [s for s in raw if _is_operation(s)] or raw
    enclosing = set()
    for span in operations:
        for ancestor in _ancestors(span, by_id):
            enclosing.add(ancestor["spanId"])
    operations = [s for s in operations if s["spanId"] not in enclosing or HOP in s["attributes"]]
    operations.sort(key=lambda s: (_time(s, "endTimeUnixNano"), _time(s, "startTimeUnixNano")))
    stamped = all(HOP in s["attributes"] for s in operations)

    spans = []
    for s in operations:
        attributes = s["attributes"]
        agent = _agent(s, by_id)
        content = _text(attributes, _OUTPUT)
        status = s.get("status", {})
        if status.get("code") in (_ERROR, "STATUS_CODE_ERROR") and status.get("message"):
            content = f"{content or ''}\nError: {status['message']}".strip()
        parents, stamp, fork = [], None, None
        if stamped:
            stamp = Stamp(int(attributes.get(LANE, 0)), int(attributes[HOP]))
            parents = [_parse_ref(p) for p in attributes.get(PARENTS, ())]
            if FORK in attributes:
                fork = Stamp(*map(int, attributes[FORK].split(":")))
        spans.append(
            Span(
                id=s["spanId"],
                agent=agent,
                content=content or "",
                role="tool" if _kind(s) in ("execute_tool", "tool") else infer_role(agent),
                parents=tuple(parents),
                stamp=stamp,
                forked_from=fork,
                observation=_text(attributes, _INPUT, last=True) or "",
                delegates_to=str(attributes.get(DELEGATE, "")),
                payload_missing=content is None,
                attributes={"name": s.get("name", "")},
            )
        )
    if not stamped:
        _link_by_time(spans, operations)
    task = next((s["attributes"][TASK] for s in raw if TASK in s["attributes"]), None)
    if task is None:
        roots = [s for s in raw if not s.get("parentSpanId")]
        task = _text(roots[0]["attributes"], _INPUT, last=True) if roots else ""
    roster = next((s["attributes"][ROSTER] for s in raw if ROSTER in s["attributes"]), ())
    return resolve_references(
        Trace(
            trace_id,
            spans,
            task=task or "",
            topology="lanes" if stamped else "auto",
            roster=tuple(roster),
        )
    )


def _link_by_time(spans: list[Span], raw: list[dict[str, Any]]) -> None:
    start = [_time(s, "startTimeUnixNano") for s in raw]
    end = [_time(s, "endTimeUnixNano") for s in raw]
    for i, span in enumerate(spans):
        before = [j for j in range(i) if end[j] <= start[i]]
        # Keep the operations that are not followed by another finished one.
        latest = max((start[j] for j in before), default=0)
        parents = [j for j in before if end[j] > latest] or before[-1:]
        span.parents = tuple(ParentRef(spans[j].id) for j in parents)


def _is_operation(span: dict[str, Any]) -> bool:
    attributes = span["attributes"]
    return HOP in attributes or any(k in attributes for k in _KIND)


def _kind(span: dict[str, Any]) -> str:
    return next((str(span["attributes"][k]).lower() for k in _KIND if k in span["attributes"]), "")


def _ancestors(span: dict[str, Any], by_id: dict[str, dict[str, Any]]):
    seen = {span["spanId"]}
    parent = by_id.get(span.get("parentSpanId") or "")
    while parent is not None and parent["spanId"] not in seen:
        seen.add(parent["spanId"])
        yield parent
        parent = by_id.get(parent.get("parentSpanId") or "")


def _agent(span: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> str:
    """Name of the tool, of the agent, or of the closest enclosing agent."""
    tool = span["attributes"].get("gen_ai.tool.name") or span["attributes"].get("tool.name")
    if tool:
        return str(tool)
    for candidate in (span, *_ancestors(span, by_id)):
        for key in _AGENT:
            if candidate["attributes"].get(key):
                return str(candidate["attributes"][key])
    return str(span.get("name") or "unknown")


def _text(attributes: Mapping[str, Any], keys: tuple[str, ...], last: bool = False) -> str | None:
    value = next((attributes[k] for k in keys if k in attributes), None)
    if value is None:
        return None
    if isinstance(value, str) and value[:1] in "[{":
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    if isinstance(value, list) and value and all(isinstance(m, Mapping) for m in value):
        return "\n".join(filter(None, map(_message_text, value[-1:] if last else value)))
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _message_text(message: Mapping[str, Any]) -> str:
    """Text of a GenAI message, which consists of typed parts."""
    parts = message.get("parts")
    if parts is None:
        content = message.get("content", "")
        return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    out = []
    for part in parts:
        if part.get("type") == "tool_call":
            out.append(f"[tool_call] {part.get('name')} {json.dumps(part.get('arguments'))}")
        else:
            value = part.get("content", part.get("response", part.get("result", "")))
            out.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))
    return "\n".join(out)


def _attributes(items: Any) -> dict[str, Any]:
    if isinstance(items, Mapping):
        return dict(items)
    return {item["key"]: _value(item.get("value", {})) for item in items}


def _value(value: Mapping[str, Any]) -> Any:
    if "arrayValue" in value:
        return [_value(v) for v in value["arrayValue"].get("values", ())]
    if "kvlistValue" in value:
        return _attributes(value["kvlistValue"].get("values", ()))
    if "intValue" in value:
        return int(value["intValue"])
    return next(iter(value.values()), None)


def _time(span: dict[str, Any], key: str) -> int:
    return int(span.get(key) or 0)


def _format_ref(parent: ParentRef) -> str:
    if parent.stamp is None:
        return parent.id
    return f"{parent.id}@{parent.stamp.lane}:{parent.stamp.hop}"


def _parse_ref(text: str) -> ParentRef:
    span_id, _, position = text.rpartition("@")
    if not span_id:
        return ParentRef(text)
    lane, hop = position.split(":")
    return ParentRef(span_id, Stamp(int(lane), int(hop)))
