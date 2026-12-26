import json

import numpy as np
import pytest

from ghosttrace import FaultConfig, Localizer
from ghosttrace.content import HashingEncoder
from ghosttrace.localizer import PRETRAINED

from .conftest import make_chain


@pytest.fixture(scope="module")
def localizer():
    traces = [make_chain(6 + i % 5, f"run-{i}", 1 + i % 4, seed=i) for i in range(60)]
    return Localizer("ghosttrace", HashingEncoder(64)).fit(traces, variants=3, seed=0)


@pytest.fixture
def unseen():
    return [make_chain(7 + i % 4, f"new-{i}", 1 + i % 4, seed=1000 + i) for i in range(20)]


def test_learns_a_simple_error_pattern(localizer, unseen):
    assert localizer.evaluate(unseen)["step"] > 0.9
    lossy = localizer.evaluate(unseen, FaultConfig(loss=0.3), draws=3)
    assert lossy["hit3"] > 0.6


def test_blames_a_missing_span(localizer):
    trace = make_chain(9, "lossy", decisive=3, seed=77)
    trace = trace.with_spans([s for s in trace.spans if s.id != "s3"])
    diagnosis = localizer.localize(trace)
    ghosts = [s for s in diagnosis.spans if s.missing]
    assert [g.span_id for g in ghosts] == ["s3"]
    assert diagnosis.evidence_loss == pytest.approx(ghosts[0].probability)
    assert "record missing" in diagnosis.render(top=9)


def test_diagnosis_is_serializable(localizer, chain):
    diagnosis = localizer.localize(chain)
    data = json.loads(json.dumps(diagnosis.to_dict()))
    assert data["spans"][0]["span_id"] == diagnosis.decisive.span_id
    assert sum(diagnosis.agents.values()) == pytest.approx(1, abs=1e-4)
    assert diagnosis.path[0] == diagnosis.decisive.span_id


def test_save_and_load(localizer, chain, tmp_path):
    path = tmp_path / "model.pt"
    localizer.save(path)
    copy = Localizer.load(path)
    assert copy.encoder.name == "hashing-64"
    before, after = localizer.localize(chain), copy.localize(chain)
    np.testing.assert_allclose(
        [s.probability for s in before.spans], [s.probability for s in after.spans]
    )
    with pytest.raises(ValueError, match="trained with"):
        Localizer.load(path, HashingEncoder(32))


def test_fit_requires_annotations(chain):
    chain.failure = None
    with pytest.raises(ValueError, match="no annotated failure"):
        Localizer("ghosttrace", HashingEncoder(64)).fit([chain])


def test_shipped_weights_load():
    class Blank(HashingEncoder):
        def __init__(self):
            super().__init__(384)
            self.name = "sentence-transformers/all-MiniLM-L6-v2"

    localizer = Localizer.load(PRETRAINED, Blank())
    assert localizer.scorer.num_parameters == 68_220
    assert len(localizer.localize(make_chain()).spans) == 8
