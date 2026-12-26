"""Framework-neutral representation of a multi-agent execution trace."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

ROLES = ("human", "orchestrator", "tool", "worker")
TOPOLOGIES = ("auto", "lanes", "layers")


class TraceError(ValueError):
    """Raised when a trace cannot be interpreted."""


class Stamp(NamedTuple):
    """Logical position of a span: concurrency lane and hop count inside that lane."""

    lane: int
    hop: int


@dataclass(frozen=True, slots=True)
class ParentRef:
    """Reference to a causal parent as written by the child.

    The stamp is optional. When it is present, the parent can be placed in the execution graph even
    if its own record never reached the collector.
    """

    id: str
    stamp: Stamp | None = None


@dataclass(slots=True)
class Span:
    """One agent turn, model inference or tool call."""

    id: str
    agent: str
    content: str = ""
    role: str = "worker"
    parents: tuple[ParentRef, ...] = ()
    stamp: Stamp | None = None
    forked_from: Stamp | None = None
    observation: str = ""
    delegates_to: str = ""
    payload_missing: bool = False
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise TraceError(
                f"span {self.id!r}: unknown role {self.role!r}, expected one of {ROLES}"
            )
        self.parents = tuple(p if isinstance(p, ParentRef) else ParentRef(p) for p in self.parents)

    @property
    def ref(self) -> ParentRef:
        return ParentRef(self.id, self.stamp)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "agent": self.agent, "role": self.role}
        if self.stamp is not None:
            out["lane"], out["hop"] = self.stamp
        if self.forked_from is not None:
            out["forked_from"] = list(self.forked_from)
        out["parents"] = [
            p.id if p.stamp is None else {"id": p.id, "lane": p.stamp.lane, "hop": p.stamp.hop}
            for p in self.parents
        ]
        out["content"] = self.content
        for key in ("observation", "delegates_to"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.payload_missing:
            out["payload_missing"] = True
        if self.attributes:
            out["attributes"] = dict(self.attributes)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Span:
        try:
            span_id, agent = str(data["id"]), str(data["agent"])
        except KeyError as missing:
            raise TraceError(f"span is missing the required field {missing}") from None
        lane, hop = data.get("lane"), data.get("hop")
        content = data.get("content")
        return cls(
            id=span_id,
            agent=agent,
            content="" if content is None else str(content),
            role=data.get("role") or infer_role(agent),
            parents=tuple(_parse_parent(p) for p in data.get("parents") or ()),
            stamp=None if hop is None else Stamp(int(lane or 0), int(hop)),
            forked_from=Stamp(*map(int, data["forked_from"])) if data.get("forked_from") else None,
            observation=str(data.get("observation") or ""),
            delegates_to=str(data.get("delegates_to") or ""),
            payload_missing=bool(data.get("payload_missing", content is None)),
            attributes=dict(data.get("attributes") or {}),
        )


@dataclass(slots=True)
class Failure:
    """Ground truth of an annotated failure."""

    spans: tuple[str, ...]
    agents: tuple[str, ...]


@dataclass(slots=True)
class Trace:
    """Span records of one failed run, in the order in which they were collected.

    ``roster`` lists the agents of the team. It is only needed for agents whose records may all be
    missing, since the other ones are known from the spans.
    """

    id: str
    spans: list[Span]
    task: str = ""
    framework: str = ""
    topology: str = "auto"
    roster: tuple[str, ...] = ()
    failure: Failure | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.topology not in TOPOLOGIES:
            raise TraceError(f"trace {self.id!r}: topology must be one of {TOPOLOGIES}")
        seen = set()
        for span in self.spans:
            if span.id in seen:
                raise TraceError(f"trace {self.id!r}: duplicate span id {span.id!r}")
            seen.add(span.id)

    def __len__(self) -> int:
        return len(self.spans)

    def __iter__(self) -> Iterator[Span]:
        return iter(self.spans)

    def __getitem__(self, span_id: str) -> Span:
        for span in self.spans:
            if span.id == span_id:
                return span
        raise KeyError(span_id)

    @property
    def agents(self) -> list[str]:
        return list(dict.fromkeys(span.agent for span in self.spans))

    @property
    def stamped(self) -> bool:
        return bool(self.spans) and all(span.stamp is not None for span in self.spans)

    @property
    def layered(self) -> bool:
        """True if agents run in synchronous layers with all-to-all exchange between layers."""
        if self.topology != "auto":
            return self.topology == "layers"
        if not self.stamped:
            return False
        return is_layered(
            (span.stamp, [p.stamp for p in span.parents if p.stamp is not None])
            for span in self.spans
        )

    def with_spans(self, spans: list[Span]) -> Trace:
        return replace(self, spans=spans)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"trace_id": self.id}
        for key in ("task", "framework"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        if self.topology != "auto":
            out["topology"] = self.topology
        if self.roster:
            out["roster"] = list(self.roster)
        if self.failure is not None:
            out["failure"] = {
                "spans": list(self.failure.spans),
                "agents": list(self.failure.agents),
            }
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        out["spans"] = [span.to_dict() for span in self.spans]
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Trace:
        if "spans" not in data:
            raise TraceError("a trace needs a 'spans' list")
        spans = [Span.from_dict(s) for s in data["spans"]]
        failure = data.get("failure")
        if failure is not None:
            by_id = {s.id: s for s in spans}
            ids = tuple(str(s) for s in failure.get("spans", ()))
            agents = failure.get("agents") or sorted({by_id[i].agent for i in ids if i in by_id})
            failure = Failure(ids, tuple(agents))
        trace = cls(
            id=str(data.get("trace_id") or data.get("id") or "trace"),
            spans=spans,
            task=str(data.get("task") or ""),
            framework=str(data.get("framework") or ""),
            topology=str(data.get("topology") or "auto"),
            roster=tuple(data.get("roster") or ()),
            failure=failure,
            metadata=dict(data.get("metadata") or {}),
        )
        if len(spans) > 1 and not any("parents" in s for s in data["spans"]):
            link_sequentially(trace)
        return resolve_references(trace)


def is_layered(records: Iterable[tuple[Stamp, list[Stamp]]]) -> bool:
    """Detect synchronous layers: every span with several parents reads only the previous hop."""
    joins = [(stamp, parents) for stamp, parents in records if len(parents) > 1]
    return bool(joins) and all(p.hop == s.hop - 1 for s, parents in joins for p in parents)


def infer_role(agent: str) -> str:
    name = agent.lower()
    if name in ("human", "user", "user_proxy"):
        return "human"
    if any(key in name for key in ("orchestr", "manager", "planner", "architect", "supervisor")):
        return "orchestrator"
    if any(key in name for key in ("terminal", "executor", "tool")):
        return "tool"
    return "worker"


def resolve_references(trace: Trace) -> Trace:
    """Copy the stamps of recorded parents into the references of their children."""
    stamps = {span.id: span.stamp for span in trace.spans}
    for span in trace.spans:
        span.parents = tuple(
            ParentRef(p.id, stamps[p.id]) if p.stamp is None and stamps.get(p.id) else p
            for p in span.parents
        )
    return trace


def link_sequentially(trace: Trace) -> Trace:
    """Fill in parents for logs that do not record them.

    A stamped span follows the previous hop of its lane. Unstamped logs are read in recorded order.
    """
    if any(span.stamp is not None for span in trace.spans):
        if not trace.stamped:
            raise TraceError(f"trace {trace.id!r}: either all spans or no span must carry a hop")
        ids = {span.stamp: span.id for span in trace.spans}
        for span in trace.spans:
            if span.stamp.hop > 0:
                before = Stamp(span.stamp.lane, span.stamp.hop - 1)
                name = ids.get(before, f"ghost:{before.lane}:{before.hop}")
                span.parents = (ParentRef(name, before),)
            elif span.forked_from is not None:
                origin = span.forked_from
                name = ids.get(origin, f"ghost:{origin.lane}:{origin.hop}")
                span.parents = (ParentRef(name, origin),)
        return trace
    for hop, span in enumerate(trace.spans):
        span.stamp = Stamp(0, hop)
        if hop:
            span.parents = (trace.spans[hop - 1].ref,)
    return trace


def stamp_spans(spans: list[Span], layered: bool = False) -> list[Span]:
    """Assign causal stamps to the complete span list of a run and rewrite all references.

    Lanes keep their number and hops count the spans of a lane in the given order. In a layered run,
    the hop is the rank of the layer and the lane is the position inside the layer.
    """
    stamps: dict[str, Stamp] = {}
    if layered:
        layers: dict[int, list[Span]] = defaultdict(list)
        for span in spans:
            layers[span.stamp.hop].append(span)
        for rank, hop in enumerate(sorted(layers)):
            for lane, span in enumerate(sorted(layers[hop], key=lambda s: s.stamp.lane)):
                stamps[span.id] = Stamp(lane, rank)
    else:
        count: dict[int, int] = defaultdict(int)
        for span in spans:
            lane = span.stamp.lane if span.stamp is not None else 0
            stamps[span.id] = Stamp(lane, count[lane])
            count[lane] += 1
    return [
        replace(
            span,
            stamp=stamps[span.id],
            parents=tuple(ParentRef(p.id, stamps.get(p.id, p.stamp)) for p in span.parents),
        )
        for span in spans
    ]


def _parse_parent(value: Any) -> ParentRef:
    if isinstance(value, Mapping):
        hop = value.get("hop")
        return ParentRef(
            str(value["id"]), None if hop is None else Stamp(int(value.get("lane") or 0), int(hop))
        )
    return ParentRef(str(value))
