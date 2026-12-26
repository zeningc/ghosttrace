from concurrent.futures import ThreadPoolExecutor

import pytest

from ghosttrace import Branch, Tracer, reconstruct


def run_team(tracer):
    with tracer.span("Orchestrator") as span:
        span.output, span.delegates_to = "plan", "Searcher"
    branches = tracer.fork(2)

    def work(branch, name):
        for step in range(3):
            with branch.span(name) as span:
                span.output = f"{name} {step}"

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(work, branches, ("Searcher", "Reader")))
    tracer.join(*branches)
    with tracer.span("Orchestrator") as span:
        span.output = "final answer"


def test_fork_and_join():
    tracer = Tracer(task="demo")
    run_team(tracer)
    trace = tracer.trace()
    assert len(trace) == 8 and trace.stamped
    assert {p.stamp for p in trace.spans[-1].parents} == {(1, 2), (2, 2)}
    first = next(s for s in trace if s.stamp == (2, 0))
    assert first.parents[0].stamp == (0, 0) and first.forked_from == (0, 0)


def test_missing_records_are_recovered():
    tracer = Tracer()
    run_team(tracer)
    trace = tracer.trace()
    lost = {(1, 0), (1, 1), (2, 1)}
    nodes = reconstruct(trace.with_spans([s for s in trace if s.stamp not in lost]))
    ghosts = {n.stamp: n for n in nodes if n.ghost}
    assert set(ghosts) == lost
    assert [p.stamp for p in ghosts[1, 0].parents] == [(0, 0)]


def test_exceptions_are_recorded_and_raised():
    tracer = Tracer()
    with pytest.raises(RuntimeError), tracer.span("Browser"):
        raise RuntimeError("connection reset")
    assert "connection reset" in tracer.trace().spans[0].content


def test_context_crosses_process_boundaries():
    tracer = Tracer()
    with tracer.span("Orchestrator"):
        pass
    (branch,) = tracer.fork(1)
    received = []
    remote = Branch.resume(branch.carrier(), received.append)
    with remote.span("Remote") as span:
        span.output = "done"
    assert received[0].stamp == (1, 0)
    assert received[0].parents[0].stamp == (0, 0)


def test_fork_needs_a_root():
    with pytest.raises(RuntimeError):
        Tracer().fork(2)
