"""Minimal tracer that writes causal stamps.

A stamp consists of the concurrency lane and the hop count inside the lane. It travels with every
call, so a child can name its parents even if their records are lost later. The tracer has no
dependencies. Existing OpenTelemetry instrumentation can attach the same information through
``ghosttrace.io.otlp.to_attributes``.
"""

from __future__ import annotations

import json
import threading
import traceback
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from .schema import ParentRef, Span, Stamp, Trace, infer_role

HEADER = "ghosttrace-context"


@dataclass(slots=True)
class ActiveSpan:
    """Handle of a running span."""

    output: str = ""
    observation: str = ""
    delegates_to: str = ""


class Branch:
    """A sequential strand of execution. Every branch writes to its own lane."""

    def __init__(
        self,
        lane: int,
        sink: Callable[[Span], None],
        heads: tuple[ParentRef, ...] = (),
        forked_from: Stamp | None = None,
    ) -> None:
        self.lane = lane
        self.heads = heads
        self.forked_from = forked_from
        self._sink = sink
        self._hop = 0

    @contextmanager
    def span(
        self, agent: str, role: str | None = None, observation: str = ""
    ) -> Iterator[ActiveSpan]:
        """Record one operation. An exception becomes part of the payload and is raised again."""
        stamp = Stamp(self.lane, self._hop)
        self._hop += 1
        span_id, parents = uuid.uuid4().hex[:16], self.heads
        self.heads = (ParentRef(span_id, stamp),)
        active = ActiveSpan(observation=observation)
        try:
            yield active
        except Exception:
            active.output = f"{active.output}\n{traceback.format_exc(limit=1)}".strip()
            raise
        finally:
            self._sink(
                Span(
                    id=span_id,
                    agent=agent,
                    content=active.output,
                    role=role or infer_role(agent),
                    parents=parents,
                    stamp=stamp,
                    forked_from=self.forked_from,
                    observation=active.observation,
                    delegates_to=active.delegates_to,
                )
            )

    def carrier(self) -> dict[str, str]:
        """Context to send along when this branch continues in another process."""
        state = {
            "lane": self.lane,
            "hop": self._hop,
            "heads": [[p.id, *p.stamp] for p in self.heads],
            "fork": self.forked_from,
        }
        return {HEADER: json.dumps(state, separators=(",", ":"))}

    @classmethod
    def resume(cls, carrier: Mapping[str, str], sink: Callable[[Span], None]) -> Branch:
        """Continue a branch from a received context."""
        state = json.loads(carrier[HEADER])
        heads = tuple(ParentRef(i, Stamp(lane, hop)) for i, lane, hop in state["heads"])
        fork = Stamp(*state["fork"]) if state["fork"] else None
        branch = cls(state["lane"], sink, heads, fork)
        branch._hop = state["hop"]
        return branch


class Tracer:
    """Records one run.

    ::

        tracer = Tracer(task="Find the opening hours")
        with tracer.span("Orchestrator") as span:
            span.output = plan()
        left, right = tracer.fork(2)
        ...
        tracer.join(left, right)
        trace = tracer.trace()

    ``sink`` receives every finished span, for example to export it. By default, spans are kept in
    memory.
    """

    def __init__(
        self,
        task: str = "",
        trace_id: str | None = None,
        framework: str = "",
        roster: Sequence[str] = (),
        sink: Callable[[Span], None] | None = None,
    ) -> None:
        self.task, self.framework, self.roster = task, framework, tuple(roster)
        self.trace_id = trace_id or uuid.uuid4().hex
        self._spans: list[Span] = []
        self._lock = threading.Lock()
        self._forward = sink
        self._lanes = 1
        self.main = Branch(0, self._record)

    def span(self, agent: str, role: str | None = None, observation: str = ""):
        return self.main.span(agent, role, observation)

    def fork(self, count: int, source: Branch | None = None) -> list[Branch]:
        """Start concurrent branches after the current position of ``source``."""
        source = source or self.main
        if not source.heads:
            raise RuntimeError("a run has to start with a span before it can fork")
        origin = source.heads[-1].stamp
        with self._lock:
            first = self._lanes
            self._lanes += count
        return [Branch(first + k, self._record, source.heads, origin) for k in range(count)]

    def join(self, *branches: Branch, target: Branch | None = None) -> None:
        """Make the next span of ``target`` depend on the last span of every branch."""
        target = target or self.main
        heads = [head for branch in branches for head in branch.heads]
        target.heads = tuple(dict.fromkeys(heads)) or target.heads

    def trace(self) -> Trace:
        """The spans recorded so far, in order of completion."""
        with self._lock:
            spans = list(self._spans)
        return Trace(
            self.trace_id,
            spans,
            task=self.task,
            framework=self.framework,
            topology="lanes",
            roster=self.roster,
        )

    def _record(self, span: Span) -> None:
        with self._lock:
            self._spans.append(span)
        if self._forward is not None:
            self._forward(span)
