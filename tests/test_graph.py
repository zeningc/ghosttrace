import numpy as np
import pytest

from ghosttrace import FaultConfig, inject
from ghosttrace.graph import EDGE_FEATURES, MAX_PARENTS, NODE_FEATURES, build_graph

from .conftest import make_chain


def drop(trace, *ids):
    return trace.with_spans([s for s in trace.spans if s.id not in ids])


def test_shapes_and_order(chain, store):
    g = build_graph(chain, store)
    n = len(chain)
    assert g.x.shape == (n, len(NODE_FEATURES))
    assert g.parents.shape == (n, MAX_PARENTS)
    assert g.edge_attr.shape == (n, MAX_PARENTS, len(EDGE_FEATURES))
    assert np.isfinite(g.x).all() and np.isfinite(g.edge_attr).all()
    assert all((row[row >= 0] < i).all() for i, row in enumerate(g.parents))
    np.testing.assert_allclose(g.identity.sum(1), 1, rtol=1e-6)


def test_unsupported_and_reused_content_stands_out(chain, store):
    g = build_graph(chain, store)
    assert np.argmax(g.feature("reuse_numbers") * g.feature("novelty_numbers")) == 2


def test_ghost_receives_a_label_but_no_payload(chain, store):
    chain = drop(chain, "s2")
    g = build_graph(chain, store)
    i = int(np.flatnonzero(g.ghost)[0])
    assert g.span_ids[i] == "s2" and g.decisive[i] and g.decisive_lost
    assert not g.embeddings[i].any()
    assert g.feature("log_chars")[i] == 0


def test_views(chain, store):
    lossy = drop(chain, "s2", "s5")
    assert len(build_graph(lossy, store, "ghost")) == 8
    assert len(build_graph(lossy, store, "contracted")) == 6
    sequence = build_graph(lossy, store, "sequence")
    assert len(sequence) == 6 and not sequence.decisive.any()


def test_identity_follows_the_handover(store):
    trace = make_chain(16, decisive=1)
    g = build_graph(drop(trace, "s9"), store)
    i = int(np.flatnonzero(g.ghost)[0])
    assert g.agents[int(g.identity[i].argmax())] == "Searcher"


def test_roster_names_agents_without_records(chain, store):
    lossy = drop(chain, "s1", "s5")  # all spans of Searcher
    assert "Searcher" not in build_graph(lossy, store).agents
    lossy.roster = ("Searcher",)
    lossy["s0"].delegates_to = "Searcher"
    g = build_graph(lossy, store)
    assert g.agents[int(g.identity[g.span_ids.index("s1")].argmax())] == "Searcher"


def test_agent_of_a_layer_is_not_reused(layered, store):
    g = build_graph(drop(layered, "s11"), store)
    i = int(np.flatnonzero(g.ghost)[0])
    assert g.agents[int(g.identity[i].argmax())] == "Debater1"


def test_failed_attempts_are_marked(chain, store):
    run = inject(chain, FaultConfig(retry=1.0), np.random.default_rng(0))
    g = build_graph(run, store)
    marked = {g.span_ids[i] for i in np.flatnonzero(g.feature("superseded"))}
    assert marked and all("/attempt-" in span_id for span_id in marked)


def test_graph_does_not_depend_on_dropped_records(chain, store):
    run = inject(chain, FaultConfig(loss=0.4), np.random.default_rng(2))
    assert run.dropped
    with_truth, without = build_graph(run, store), build_graph(run.observed, store)
    np.testing.assert_array_equal(with_truth.x, without.x)
    np.testing.assert_array_equal(with_truth.edge_attr, without.edge_attr)
    np.testing.assert_array_equal(with_truth.identity, without.identity)


def test_empty_trace(chain, store):
    with pytest.raises(ValueError):
        build_graph(chain.with_spans([]), store)
