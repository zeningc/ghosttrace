"""Reconstruction of missing spans from the records that survived."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from .schema import Span, Stamp, Trace, TraceError, is_layered


@dataclass(slots=True, eq=False)
class Node:
    """A span of the execution graph. Ghosts have no record, only a position."""

    id: str
    stamp: Stamp | None
    span: Span | None = None
    parents: list[Node] = field(default_factory=list, repr=False)

    @property
    def ghost(self) -> bool:
        return self.span is None

    @property
    def payload_missing(self) -> bool:
        return self.span is None or self.span.payload_missing


def recover(
    records: Sequence[tuple[Stamp, Sequence[Stamp]]],
    layered: bool | None = None,
    origins: Mapping[int, Stamp] | None = None,
) -> dict[Stamp, list[Stamp]]:
    """Return the stamps of missing spans together with their inferred parents.

    ``records`` holds the stamp of every surviving span and the stamps of its causal parents. A span
    is known to be missing if a survivor refers to it, or if a later hop of the same lane is known.
    Lost spans without a surviving descendant leave no evidence and are not reported.

    ``origins`` optionally maps a lane to the stamp it was forked from. Lanes without an entry are
    attached to the root of the trace.
    """
    observed = {stamp for stamp, _ in records}
    known = set(observed)
    for _, parents in records:
        known.update(parents)
    last_hop: dict[int, int] = {}
    for lane, hop in known:
        last_hop[lane] = max(hop, last_hop.get(lane, 0))
    known.update(Stamp(lane, hop) for lane, last in last_hop.items() for hop in range(last))

    if layered is None:
        layered = is_layered((stamp, list(parents)) for stamp, parents in records)
    by_hop: dict[int, list[Stamp]] = defaultdict(list)
    for stamp in sorted(known):
        by_hop[stamp.hop].append(stamp)

    root = Stamp(0, 0)
    ghosts: dict[Stamp, list[Stamp]] = {}
    pending = sorted(known - observed)
    while pending:
        stamp = pending.pop()
        if stamp in ghosts:
            continue
        if stamp.hop > 0:
            parents = by_hop[stamp.hop - 1] if layered else [Stamp(stamp.lane, stamp.hop - 1)]
        elif stamp.lane == 0 or layered:
            parents = []
        else:
            parents = [(origins or {}).get(stamp.lane, root)]
        ghosts[stamp] = list(parents)
        pending.extend(p for p in parents if p not in known)
    return dict(sorted(ghosts.items()))


def reconstruct(trace: Trace) -> list[Node]:
    """Build the loss-aware node list of a trace, ghosts included, in topological order.

    The order follows the collection order as closely as the causal links allow.
    """
    nodes = {span.id: Node(span.id, span.stamp, span) for span in trace.spans}
    if trace.stamped:
        links = _stamped_links(trace, nodes)
    else:
        links = _unstamped_links(trace, nodes)
    for node, parents in links:
        node.parents = parents
    return _topological([nodes[s.id] for s in trace.spans] + [n for n, _ in links if n.ghost])


def contract(nodes: Sequence[Node]) -> list[Node]:
    """Remove ghosts and connect their children to the closest recorded ancestors."""
    kept = {id(n): Node(n.id, n.stamp, n.span) for n in nodes if not n.ghost}
    for node in nodes:
        if node.ghost:
            continue
        found: dict[int, Node] = {}
        stack, seen = list(node.parents), set()
        while stack:
            parent = stack.pop()
            if id(parent) in seen:
                continue
            seen.add(id(parent))
            if parent.ghost:
                stack.extend(parent.parents)
            else:
                found[id(parent)] = kept[id(parent)]
        kept[id(node)].parents = list(found.values())
    return list(kept.values())


def as_sequence(trace: Trace) -> list[Node]:
    """Ignore causal links and read the records as a flat log."""
    nodes = [Node(span.id, span.stamp, span) for span in trace.spans]
    for previous, node in pairwise(nodes):
        node.parents = [previous]
    return nodes


def _stamped_links(trace: Trace, nodes: dict[str, Node]) -> list[tuple[Node, list[Node]]]:
    by_stamp = {node.stamp: node for node in nodes.values()}
    if len(by_stamp) < len(nodes):
        raise TraceError(f"trace {trace.id!r}: two spans share the same lane and hop")
    records, origins = [], {}
    for span in trace.spans:
        records.append((span.stamp, [p.stamp for p in span.parents if p.stamp is not None]))
        if span.forked_from is not None:
            origins[span.stamp.lane] = span.forked_from
    ghosts = recover(records, None if trace.topology == "auto" else trace.layered, origins)

    names = {p.stamp: p.id for s in trace.spans for p in s.parents if p.stamp in ghosts}
    for stamp in ghosts:
        by_stamp[stamp] = Node(names.get(stamp, f"ghost:{stamp.lane}:{stamp.hop}"), stamp)
    unplaced: dict[str, Node] = {}
    links = []
    for position, span in enumerate(trace.spans):
        parents = []
        for ref in span.parents:
            if ref.stamp is not None:
                parents.append(by_stamp[ref.stamp])
            elif ref.id not in unplaced:
                unplaced[ref.id] = Node(ref.id, None)
                previous = trace.spans[position - 1 : position]
                links.append((unplaced[ref.id], [nodes[s.id] for s in previous]))
            if ref.stamp is None:
                parents.append(unplaced[ref.id])
        links.append((nodes[span.id], parents))
    links.extend((by_stamp[s], [by_stamp[p] for p in parents]) for s, parents in ghosts.items())
    return links


def _unstamped_links(trace: Trace, nodes: dict[str, Node]) -> list[tuple[Node, list[Node]]]:
    """Without hop counters, only dangling parent identifiers reveal a missing span."""
    ghosts: dict[str, Node] = {}
    links = []
    for position, span in enumerate(trace.spans):
        parents = []
        for ref in span.parents:
            node = nodes.get(ref.id) or ghosts.get(ref.id)
            if node is None:
                node = ghosts[ref.id] = Node(ref.id, ref.stamp)
                previous = trace.spans[position - 1 : position]
                links.append((node, [nodes[s.id] for s in previous]))
            parents.append(node)
        links.append((nodes[span.id], parents))
    return links


def _topological(nodes: Sequence[Node]) -> list[Node]:
    order: list[Node] = []
    done: set[int] = set()
    for start in nodes:
        stack, active = [(start, 0)], {id(start)}
        while stack:
            node, child = stack.pop()
            if id(node) in done:
                continue
            if child < len(node.parents):
                stack.append((node, child + 1))
                parent = node.parents[child]
                if id(parent) in done:
                    continue
                if id(parent) in active:
                    raise TraceError(f"causal links of span {node.id!r} form a cycle")
                active.add(id(parent))
                stack.append((parent, 0))
            else:
                active.discard(id(node))
                done.add(id(node))
                order.append(node)
    return order
