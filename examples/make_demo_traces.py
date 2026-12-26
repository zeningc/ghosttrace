"""Writes the synthetic traces used by the examples.

The run is a small research team that has to report the opening year of a museum. The searcher
returns an unsupported number in its first answer, and later spans build on it.
"""

from __future__ import annotations

import json
from pathlib import Path

from ghosttrace import Failure, ParentRef, Span, Stamp, Trace, save_traces
from ghosttrace.io.otlp import to_attributes

HERE = Path(__file__).parent / "traces"

TASK = (
    "In which year did the Harbor Museum of Lindqvist open to the public, "
    "and how many years passed until its annex was added?"
)

TURNS = [
    (
        "Orchestrator",
        "orchestrator",
        "Plan: step 1, find the opening year of the Harbor Museum. Step 2, find the year of the "
        "annex. Step 3, compute the difference and report it.",
        "WebSearcher",
    ),
    (
        "WebSearcher",
        "worker",
        "I could not open the museum page, so I assume the museum opened in 1931, which is typical "
        "for harbor museums of this region.",
        "",
    ),
    (
        "Orchestrator",
        "orchestrator",
        "The museum opened in 1931. Next step: find out when the annex was added.",
        "ArchiveReader",
    ),
    (
        "ArchiveReader",
        "worker",
        "The city archive lists the inauguration of the annex on 12 May 1974. "
        "Source: https://archive.example.org/lindqvist/annex",
        "",
    ),
    (
        "Coder",
        "worker",
        "```python\nprint(1974 - 1931)\n```",
        "",
    ),
    ("Executor", "tool", "exitcode: 0 (execution succeeded)\nCode output: 43", ""),
    (
        "Orchestrator",
        "orchestrator",
        "FINAL ANSWER: The museum opened in 1931 and the annex followed 43 years later.",
        "",
    ),
]


def complete_run() -> Trace:
    spans: list[Span] = []
    for hop, (agent, role, content, target) in enumerate(TURNS):
        spans.append(
            Span(
                id=f"s{hop}",
                agent=agent,
                role=role,
                content=content,
                delegates_to=target,
                stamp=Stamp(0, hop),
                parents=(spans[-1].ref,) if spans else (),
            )
        )
    return Trace(
        "museum",
        spans,
        task=TASK,
        topology="lanes",
        roster=tuple(sorted({s.agent for s in spans})),
        failure=Failure(("s1",), ("WebSearcher",)),
    )


def as_otlp(trace: Trace) -> dict:
    """The run as an OpenTelemetry collector would write it to disk."""

    def value(v):
        if isinstance(v, list):
            return {"arrayValue": {"values": [value(x) for x in v]}}
        return {"intValue": str(v)} if isinstance(v, int) else {"stringValue": v}

    spans = []
    for i, span in enumerate(trace.spans):
        operation = "execute_tool" if span.role == "tool" else "invoke_agent"
        message = {"role": "assistant", "parts": [{"type": "text", "content": span.content}]}
        attributes = {
            "gen_ai.operation.name": operation,
            "gen_ai.output.messages": json.dumps([message]),
            **to_attributes(span),
        }
        if i == 0:
            attributes["ghosttrace.task"] = trace.task
            attributes["ghosttrace.roster"] = list(trace.roster)
        spans.append(
            {
                "traceId": "5b8efff798038103d269b633813fc60c",
                "spanId": f"{span.stamp.hop + 1:016x}",
                "name": f"{operation} {span.agent}",
                "startTimeUnixNano": str(1_760_000_000_000_000_000 + i * 2_000_000_000),
                "endTimeUnixNano": str(1_760_000_001_000_000_000 + i * 2_000_000_000),
                "attributes": [{"key": k, "value": value(v)} for k, v in attributes.items()],
            }
        )
    return {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def main() -> None:
    HERE.mkdir(exist_ok=True)
    run = complete_run()
    save_traces([run], HERE / "museum.jsonl")

    lossy = run.with_spans([s for s in run.spans if s.id != "s1"])
    lossy.id, lossy.failure = "museum-lossy", None
    save_traces([lossy], HERE / "museum_lossy.jsonl")

    renamed = []
    for span in lossy.spans:
        parents = tuple(ParentRef(f"{p.stamp.hop + 1:016x}", p.stamp) for p in span.parents)
        renamed.append(
            Span(
                f"{span.stamp.hop + 1:016x}",
                span.agent,
                span.content,
                span.role,
                parents,
                span.stamp,
            )
        )
        renamed[-1].delegates_to = span.delegates_to
    document = as_otlp(lossy.with_spans(renamed))
    (HERE / "museum_otlp.json").write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    chat = [{"name": s.agent, "content": s.content} for s in run.spans]
    (HERE / "museum_chat.json").write_text(
        json.dumps({"task": TASK, "messages": chat}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
