"""Chat logs: a flat list of messages exchanged by agents."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from ..schema import Span, Trace, TraceError, infer_role, link_sequentially

_AGENT_KEYS = ("name", "agent", "agent_name", "source", "sender", "role")
_CONTENT_KEYS = ("content", "output", "text", "message")


def from_messages(
    messages: Sequence[Mapping[str, Any]], trace_id: str = "trace", task: str = ""
) -> Trace:
    """Read a message list as a sequential trace.

    The agent is taken from the first of ``name``, ``agent``, ``agent_name``, ``source``, ``sender``
    and ``role`` that is present. Tool calls are appended to the content. Flat logs carry no causal
    context, so records that are missing from them cannot be recovered.
    """
    spans = []
    for i, message in enumerate(messages):
        agent = next((str(message[k]) for k in _AGENT_KEYS if message.get(k)), None)
        if agent is None:
            raise TraceError(f"message {i} names no agent, expected one of {_AGENT_KEYS}")
        is_tool = message.get("role") == "tool"
        spans.append(
            Span(
                id=str(message.get("id") or f"m{i}"),
                agent=agent,
                content=_content(message),
                role="tool" if is_tool else infer_role(agent),
            )
        )
    return link_sequentially(Trace(trace_id, spans, task=task))


def _content(message: Mapping[str, Any]) -> str:
    value = next((message[k] for k in _CONTENT_KEYS if message.get(k)), "")
    if isinstance(value, list):  # multimodal content parts
        value = "\n".join(
            str(part.get("text", "")) if isinstance(part, Mapping) else str(part) for part in value
        )
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    for call in message.get("tool_calls") or ():
        function = call.get("function", call)
        text += f"\n[tool_call] {function.get('name')} {function.get('arguments')}"
    return text
