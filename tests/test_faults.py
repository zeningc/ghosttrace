import numpy as np
import pytest

from ghosttrace import FaultConfig, inject

from .conftest import make_chain


def rng(seed=0):
    return np.random.default_rng(seed)


def test_no_faults_keep_the_trace(chain):
    run = inject(chain, FaultConfig(), rng())
    assert run.observed == chain and not run.dropped


@pytest.mark.parametrize("mode", ["random", "burst", "outage"])
def test_records_are_either_observed_or_dropped(chain, mode):
    run = inject(chain, FaultConfig(loss=0.5, mode=mode), rng(3))
    ids = [s.id for s in run.observed] + [s.id for s in run.dropped.values()]
    assert sorted(ids) == sorted(s.id for s in chain)
    assert len(run.observed) >= 2


def test_payload_loss_keeps_the_record(chain):
    run = inject(chain, FaultConfig(loss=0.5, mode="payload"), rng(1))
    blank = [s for s in run.observed if s.payload_missing]
    assert len(run.observed) == len(chain) and blank
    assert all(s.content == "" and s.agent for s in blank)
    assert chain.spans[0].content  # the input is not modified


def test_retries_precede_the_successful_span(chain):
    run = inject(chain, FaultConfig(retry=1.0), rng())
    attempts = [s for s in run.observed if "/attempt-" in s.id]
    assert attempts
    successors = {p.id: s for s in run.observed for p in s.parents}
    for attempt in attempts:
        assert successors[attempt.id].agent == attempt.agent
    assert [s.stamp.hop for s in run.observed] == list(range(len(run.observed)))


def test_fan_out_adds_benign_lanes(chain):
    donors = [make_chain(9, f"donor-{i}", decisive=5, seed=i) for i in range(3)]
    run = inject(chain, FaultConfig(fan_out=2), rng(), donors)
    assert {s.stamp.lane for s in run.observed} == {0, 1, 2}
    assert len(run.observed.spans[-1].parents) == 3
    assert not any("probably" in s.content for s in run.observed if s.stamp.lane)


def test_draws_are_reproducible(chain):
    config = FaultConfig(loss=0.3, retry=0.3)
    assert inject(chain, config, rng(5)) == inject(chain, config, rng(5))


def test_layered_runs_only_change_their_recording_order(layered):
    run = inject(layered, FaultConfig(retry=1.0, fan_out=2, shuffle=True), rng(), [layered])
    assert sorted(s.id for s in run.observed) == sorted(s.id for s in layered)
    assert [s.stamp.hop for s in run.observed] == [s.stamp.hop for s in layered]


@pytest.mark.parametrize("options", [{"loss": 1.0}, {"mode": "partial"}, {"retry": -0.1}])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        FaultConfig(**options)
