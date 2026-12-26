import numpy as np
import pytest

from ghosttrace.graph import build_graph
from ghosttrace.metrics import holm, paired_bootstrap, score_prediction


def test_outcome(chain, store):
    g = build_graph(chain, store)
    p = np.array([0.1, 0.4, 0.3, 0.2, 0, 0, 0, 0])
    outcome = score_prediction(g, p)
    assert (outcome.step, outcome.hit3, outcome.reciprocal_rank) == (0.0, 1.0, 0.5)
    assert outcome.agent == 0.0 and outcome.evidence_loss == 0.0


def test_unrecoverable_span_is_a_miss(chain, store):
    chain.failure.spans, chain.failure.agents = ("s7",), ("Terminal",)
    chain = chain.with_spans(chain.spans[:-1])
    outcome = score_prediction(build_graph(chain, store), np.full(7, 1 / 7))
    assert outcome.decisive_lost == 1 and outcome.recoverable == 0
    assert outcome.hit3 == outcome.reciprocal_rank == 0


def test_bootstrap_brackets_the_mean():
    rng = np.random.default_rng(0)
    clusters = [f"task-{i // 3}" for i in range(300)]
    positive = paired_bootstrap(rng.normal(0.2, 0.5, 300), clusters, resamples=500)
    assert 0 < positive.low < positive.mean < positive.high and positive.p_value < 0.01
    null = paired_bootstrap(rng.normal(0, 0.5, 300), clusters, resamples=500)
    assert null.low < 0 < null.high


def test_holm():
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
