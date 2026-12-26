import numpy as np
import pytest
import torch

from ghosttrace import Failure, Span, Stamp, Trace
from ghosttrace.content import ContentStore, HashingEncoder

torch.set_num_threads(1)

AGENTS = ("Orchestrator", "Searcher", "Coder", "Terminal")


def make_chain(length=8, trace_id="chain", decisive=2, seed=0):
    """Sequential run in which the decisive span introduces a number that later spans repeat."""
    rng = np.random.default_rng(seed)
    wrong = int(rng.integers(1000, 9999))
    spans = []
    for hop in range(length):
        agent = AGENTS[hop % len(AGENTS)]
        text = f"{agent} works on part {rng.integers(100)} of the assignment."
        if hop == decisive:
            text = f"I assume the value is probably {wrong}, without a source."
        elif hop > decisive:
            text += f" Using the reported value {wrong}."
        spans.append(
            Span(
                id=f"s{hop}",
                agent=agent,
                content=text,
                role=["orchestrator", "worker", "worker", "tool"][hop % 4],
                stamp=Stamp(0, hop),
                parents=(spans[-1].ref,) if spans else (),
            )
        )
    failure = Failure((f"s{decisive}",), (spans[decisive].agent,))
    return Trace(trace_id, spans, task="Compute the assignment.", failure=failure)


def make_layers(layers=3, width=3, trace_id="layers"):
    spans, previous = [], ()
    for hop in range(layers):
        group = [
            Span(f"s{hop}{k}", f"Debater{k}", f"round {hop} answer {k}", stamp=Stamp(k, hop))
            for k in range(width)
        ]
        for span in group:
            span.parents = previous
        previous = tuple(s.ref for s in group)
        spans += group
    return Trace(trace_id, spans, failure=Failure(("s01",), ("Debater1",)))


@pytest.fixture
def chain():
    return make_chain()


@pytest.fixture
def layered():
    return make_layers()


@pytest.fixture
def corpus():
    return [make_chain(6 + i % 5, f"run-{i}", 1 + i % 4, seed=i) for i in range(24)]


@pytest.fixture
def store():
    return ContentStore(HashingEncoder(64))
