import json

import pytest

from ghosttrace import ParentRef, Span, Stamp, Trace, TraceError
from ghosttrace.schema import infer_role, stamp_spans


def test_round_trip(chain):
    copy = Trace.from_dict(json.loads(json.dumps(chain.to_dict())))
    assert copy == chain


def test_reference_inherits_the_stamp_of_a_recorded_parent():
    trace = Trace.from_dict(
        {
            "spans": [
                {"id": "a", "agent": "A", "content": "x", "lane": 0, "hop": 0},
                {"id": "b", "agent": "B", "content": "y", "lane": 0, "hop": 1, "parents": ["a"]},
            ]
        }
    )
    assert trace["b"].parents == (ParentRef("a", Stamp(0, 0)),)


def test_log_without_links_is_read_in_order():
    trace = Trace.from_dict({"spans": [{"id": i, "agent": "A", "content": "x"} for i in "abc"]})
    assert [[p.id for p in s.parents] for s in trace] == [[], ["a"], ["b"]]
    assert trace.stamped


def test_stamps_without_links_imply_the_previous_hop():
    trace = Trace.from_dict(
        {"spans": [{"id": f"s{h}", "agent": "A", "content": "x", "hop": h} for h in (0, 1, 3)]}
    )
    assert trace["s3"].parents == (ParentRef("ghost:0:2", Stamp(0, 2)),)


def test_missing_content_is_marked():
    span = Span.from_dict({"id": "a", "agent": "A", "content": None})
    assert span.payload_missing and span.content == ""


@pytest.mark.parametrize(
    "spans",
    [
        [{"id": "a"}],
        [{"id": "a", "agent": "A"}, {"id": "a", "agent": "B"}],
        [{"id": "a", "agent": "A", "role": "boss"}],
    ],
)
def test_invalid_spans_are_rejected(spans):
    with pytest.raises(TraceError):
        Trace.from_dict({"spans": spans})


def test_layered_topology_is_detected(chain, layered):
    assert layered.layered
    assert not chain.layered


def test_stamping_counts_hops_per_lane():
    spans = [
        Span("a", "A", stamp=Stamp(0, 0)),
        Span("b", "B", parents=(ParentRef("a"),), stamp=Stamp(1, 0)),
        Span("c", "C", parents=(ParentRef("a"),), stamp=Stamp(0, 7)),
        Span("d", "D", parents=(ParentRef("b"), ParentRef("c")), stamp=Stamp(0, 9)),
    ]
    stamped = stamp_spans(spans)
    assert [s.stamp for s in stamped] == [(0, 0), (1, 0), (0, 1), (0, 2)]
    assert [p.stamp for p in stamped[-1].parents] == [(1, 0), (0, 1)]


def test_roles():
    assert infer_role("MagenticOneOrchestrator") == "orchestrator"
    assert infer_role("ComputerTerminal") == "tool"
    assert infer_role("user_proxy") == "human"
    assert infer_role("WebSurfer") == "worker"
