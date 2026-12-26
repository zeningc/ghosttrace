import numpy as np
import pytest
import torch

from ghosttrace import Localizer, Telemetry
from ghosttrace.content import ContentStore, HashingEncoder
from ghosttrace.graph import build_graph
from ghosttrace.localizer import augment, strongest_path
from ghosttrace.models import NetworkScorer, available, create, register
from ghosttrace.models.base import _REGISTRY
from ghosttrace.training import TrainConfig, collate

from .conftest import make_chain

OPTIONAL = {"lightgbm": "lightgbm", "agenttrace": "networkx"}
OPTIONAL.update(dict.fromkeys(("stemp-trace", "dcsem-trace", "eigf-trace"), "sklearn"))


@pytest.fixture(scope="module")
def data():
    traces = [make_chain(6 + i % 5, f"run-{i}", 1 + i % 4, seed=i) for i in range(40)]
    runs = [[Telemetry(t), *augment(t, traces, 2, (0, i))] for i, t in enumerate(traces)]
    store = ContentStore(HashingEncoder(64))
    return {
        view: [[build_graph(r, store, view) for r in group] for group in runs]
        for view in ("ghost", "contracted", "sequence")
    }


@pytest.mark.parametrize("name", available())
def test_every_method_returns_distributions(name, data):
    if name in OPTIONAL:
        pytest.importorskip(OPTIONAL[name])
    scorer = create(name)
    if isinstance(scorer, NetworkScorer):
        scorer.training = TrainConfig(epochs=2)
    graphs = data[scorer.view]
    scorer.fit(graphs, seed=0)
    flat = [g for group in graphs for g in group]
    for graph, p in zip(flat, scorer.predict(flat), strict=True):
        assert p.shape == (len(graph),)
        assert p.min() >= 0
        assert p.sum() == pytest.approx(1, abs=1e-4)


def test_padding_does_not_change_predictions(data):
    small, large = data["ghost"][0][0], max((g[0] for g in data["ghost"]), key=len)
    assert len(small) < len(large)
    for name in ("ghosttrace", "gat-ghost", "gat", "gcn", "bilstm", "stemp-trace"):
        if name in OPTIONAL:
            pytest.importorskip("scipy")
        torch.manual_seed(0)
        scorer = create(name, embedding_dim=64)
        network = scorer.build().eval()
        with torch.no_grad():
            alone = network(collate([small]))[0]
            padded = network(collate([small, large]))[0, : len(small)]
        torch.testing.assert_close(alone, padded, atol=1e-5, rtol=1e-5, msg=name)


def test_dependency_weights_leave_room_for_the_null_parent(data):
    scorer = create("ghosttrace", embedding_dim=64)
    scorer.network = scorer.build().eval()
    graph = data["ghost"][3][0]
    weights = scorer.edge_weights(graph)
    assert weights.shape == (len(graph), len(graph))
    assert (weights >= 0).all() and (weights.sum(1) < 1).all()
    assert not np.triu(weights).any()


def test_training_is_reproducible(data):
    results = []
    for _ in range(2):
        scorer = create("ghosttrace", training=TrainConfig(epochs=2))
        results.append(scorer.fit(data["ghost"], seed=3).predict(data["ghost"][0]))
    for a, b in zip(*results, strict=True):
        np.testing.assert_array_equal(a, b)


def test_strongest_path():
    influence = np.zeros((4, 4))
    influence[1, 0], influence[2, 0], influence[3, 1], influence[3, 2] = 0.9, 0.2, 0.5, 0.9
    assert strongest_path(influence, 0) == [0, 1, 3]
    assert strongest_path(influence, 3) == [3]
    influence[3] = 0
    assert strongest_path(influence, 0) == [0]


def test_custom_method(corpus):
    from ghosttrace.models.heuristics import HeuristicScorer

    @register("longest-span")
    class LongestSpan(HeuristicScorer):
        view = "sequence"

        def score(self, graph):
            length = np.exp(10 * graph.feature("log_chars"))
            return length / length.sum()

    try:
        diagnosis = Localizer("longest-span", HashingEncoder(64)).localize(corpus[0])
        longest = max(corpus[0], key=lambda s: len(s.content))
        assert diagnosis.decisive.span_id == longest.id
    finally:
        del _REGISTRY["longest-span"]
