import json
from pathlib import Path

import pytest

from ghosttrace import TraceError, from_messages, from_otlp, load_traces, reconstruct, save_traces

EXAMPLES = Path(__file__).parents[1] / "examples" / "traces"


def test_native_round_trip(corpus, tmp_path):
    save_traces(corpus, tmp_path / "runs.jsonl")
    assert load_traces(tmp_path / "runs.jsonl") == corpus


def test_messages():
    trace = from_messages(
        [
            {"role": "user", "content": "How tall is it?"},
            {
                "name": "Searcher",
                "role": "assistant",
                "content": [{"type": "text", "text": "30 m"}],
            },
            {
                "name": "Coder",
                "content": None,
                "tool_calls": [{"function": {"name": "convert", "arguments": '{"m": 30}'}}],
            },
            {"role": "tool", "name": "convert", "content": "98 ft"},
        ]
    )
    assert [s.role for s in trace] == ["human", "worker", "worker", "tool"]
    assert trace["m1"].content == "30 m"
    assert "[tool_call] convert" in trace["m2"].content
    assert [p.id for p in trace["m3"].parents] == ["m2"]


def test_message_without_agent():
    with pytest.raises(TraceError, match="names no agent"):
        from_messages([{"content": "hello"}])


def span(span_id, start, end, parent="", **attributes):
    return {
        "traceId": "t",
        "spanId": span_id,
        "parentSpanId": parent,
        "name": span_id,
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(end),
        "attributes": [
            {"key": k.replace("__", "."), "value": {"stringValue": v}}
            for k, v in attributes.items()
        ],
    }


def otlp(*spans):
    return {"resourceSpans": [{"scopeSpans": [{"spans": list(spans)}]}]}


def test_otlp_links_by_time():
    chat = {"gen_ai__operation__name": "chat"}
    output = json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": "hi"}]}])
    (trace,) = from_otlp(
        otlp(
            span(
                "team", 0, 100, gen_ai__operation__name="invoke_agent", gen_ai__agent__name="Team"
            ),
            span("plan", 1, 10, "team", gen_ai__output__messages=output, **chat),
            span("left", 11, 30, "team", gen_ai__agent__name="Left", **chat),
            span("right", 12, 40, "team", gen_ai__agent__name="Right", **chat),
            span("merge", 41, 50, "team", **chat),
        )
    )
    assert {s.id: {p.id for p in s.parents} for s in trace} == {
        "plan": set(),
        "left": {"plan"},
        "right": {"plan"},
        "merge": {"left", "right"},
    }
    assert trace["plan"].agent == "Team" and trace["plan"].content == "hi"
    assert trace["left"].payload_missing


def test_otlp_error_status_enters_the_payload():
    failed = span("a", 0, 1, gen_ai__operation__name="execute_tool", gen_ai__tool__name="browser")
    failed["status"] = {"code": 2, "message": "timed out"}
    (trace,) = from_otlp(otlp(failed))
    assert trace["a"].agent == "browser" and trace["a"].role == "tool"
    assert "timed out" in trace["a"].content


def test_example_files():
    (complete,) = load_traces(EXAMPLES / "museum.jsonl")
    (lossy,) = load_traces(EXAMPLES / "museum_lossy.jsonl")
    (exported,) = load_traces(EXAMPLES / "museum_otlp.json")
    (chat,) = load_traces(EXAMPLES / "museum_chat.json")
    assert len(complete) == len(chat) == 7
    for trace in (lossy, exported):
        ghosts = [n for n in reconstruct(trace) if n.ghost]
        assert [g.stamp for g in ghosts] == [(0, 1)]
    assert [s.content for s in exported] == [s.content for s in lossy]
    assert exported.task == lossy.task


def test_unknown_formats(tmp_path):
    path = tmp_path / "x.json"
    for text in ("not json", '{"foo": 1}'):
        path.write_text(text)
        with pytest.raises(TraceError):
            load_traces(path)
