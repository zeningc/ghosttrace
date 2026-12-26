import numpy as np
import pytest

from ghosttrace import FaultConfig, ParentRef, Span, Stamp, Trace, TraceError, inject, recover
from ghosttrace.recovery import contract, reconstruct

from .conftest import make_chain, make_layers


def without(trace, *ids):
    return trace.with_spans([s for s in trace.spans if s.id not in ids])


def parents(nodes):
    return {n.id: {p.id for p in n.parents} for n in nodes}


def test_consecutive_gaps_are_filled_by_the_hop_count(chain):
    nodes = reconstruct(without(chain, "s2", "s3", "s4"))
    ghosts = [n for n in nodes if n.ghost]
    assert [n.stamp for n in ghosts] == [(0, 2), (0, 3), (0, 4)]
    assert ghosts[-1].id == "s4"  # named by the surviving child
    assert [n.stamp.hop for n in nodes] == list(range(8))


def test_lost_tail_is_not_reported(chain):
    nodes = reconstruct(without(chain, "s6", "s7"))
    assert len(nodes) == 6 and not any(n.ghost for n in nodes)


def test_lost_root(chain):
    nodes = reconstruct(without(chain, "s0"))
    assert nodes[0].ghost and nodes[0].stamp == (0, 0) and nodes[0].parents == []


def test_layers_exchange_all_to_all(layered):
    nodes = parents(reconstruct(without(layered, "s11")))
    assert nodes["s11"] == {"s00", "s01", "s02"}
    assert nodes["s20"] == {"s10", "s11", "s12"}


def test_first_span_of_a_branch_is_attached_to_the_fork():
    records = [(Stamp(0, 3), [Stamp(0, 2)]), (Stamp(2, 1), [Stamp(2, 0)])]
    assert recover(records)[Stamp(2, 0)] == [Stamp(0, 0)]
    assert recover(records, origins={2: Stamp(0, 2)})[Stamp(2, 0)] == [Stamp(0, 2)]


def test_dangling_identifier_without_stamps():
    spans = [
        Span("a", "A", "x"),
        Span("c", "C", "z", parents=(ParentRef("b"),)),
        Span("d", "D", "w", parents=(ParentRef("c"),)),
    ]
    nodes = reconstruct(Trace("t", spans))
    assert parents(nodes) == {"a": set(), "b": {"a"}, "c": {"b"}, "d": {"c"}}
    assert [n.id for n in nodes if n.ghost] == ["b"]


def test_contraction_bridges_ghosts(chain):
    nodes = contract(reconstruct(without(chain, "s2", "s3")))
    assert not any(n.ghost for n in nodes)
    assert parents(nodes)["s4"] == {"s1"}


def test_cycles_and_duplicate_stamps_are_rejected():
    a = Span("a", "A", parents=(ParentRef("b"),))
    b = Span("b", "B", parents=(ParentRef("a"),))
    with pytest.raises(TraceError, match="cycle"):
        reconstruct(Trace("t", [a, b]))
    twins = [Span(i, "A", stamp=Stamp(0, 0)) for i in "ab"]
    with pytest.raises(TraceError, match="share"):
        reconstruct(Trace("t", twins))


@pytest.mark.parametrize("make", [make_chain, make_layers])
@pytest.mark.parametrize("mode", ["random", "burst", "outage"])
def test_recovery_is_exact_for_reachable_spans(make, mode):
    trace = make()
    children = {s.id: [c for c in trace if s.id in {p.id for p in c.parents}] for s in trace}
    for seed in range(40):
        run = inject(trace, FaultConfig(loss=0.4, mode=mode), np.random.default_rng(seed))
        kept = {s.id for s in run.observed}

        def visible(span_id, kept=kept):
            return any(c.id in kept or visible(c.id) for c in children[span_id])

        expected = {s.stamp for s in run.dropped.values() if visible(s.id)}
        nodes = reconstruct(run.observed)
        assert {n.stamp for n in nodes if n.ghost} == expected
        order = {n.id: i for i, n in enumerate(nodes)}
        assert all(order[p.id] < order[n.id] for n in nodes for p in n.parents)
