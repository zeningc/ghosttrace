"""Loss-aware execution graph and its features."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from .content import (
    LEXICAL_FEATURES,
    ContentStore,
    EmbeddingTable,
    SpanContent,
    evidence_tokens,
)
from .faults import Telemetry
from .recovery import Node, as_sequence, contract, reconstruct
from .schema import ROLES, Trace, infer_role

View = Literal["ghost", "contracted", "sequence"]

MAX_PARENTS = 8
FRAMEWORKS = ("captain", "magentic", "swe", "magentic-one", "debate", "dylan")
RETRY_SIMILARITY = 0.72
_TRANSITION_PRIOR = 0.3

POSITION_FEATURES = (
    "relative_depth",
    "relative_height",
    "depth",
    "height",
    "is_root",
    "is_sink",
    "near_root",
    "log_spans",
    "log_depth",
)
DEPENDENCY_FEATURES = (
    "concurrent_spans",
    "max_similarity_ancestors",
    "max_similarity_ancestors_same_agent",
    "max_similarity_descendants",
    "max_similarity_descendants_same_agent",
    "mean_similarity_parents",
    "mean_similarity_children",
    "similarity_task",
    "similarity_last",
    "novelty",
    "reuse",
    "novelty_numbers",
    "reuse_numbers",
    "child_error",
    "child_unable",
    "parent_error",
    "superseded",
    "earlier_spans_same_agent",
)
NODE_FEATURES: tuple[str, ...] = (
    *LEXICAL_FEATURES,
    "is_ghost",
    "payload_lost",
    *(f"role_{r}" for r in ROLES),
    *(f"framework_{f}" for f in FRAMEWORKS),
    *POSITION_FEATURES,
    *DEPENDENCY_FEATURES,
)
EDGE_FEATURES: tuple[str, ...] = (
    "is_causal",
    "same_agent",
    "child_tokens_in_parent",
    "parent_tokens_in_child",
    "similarity",
    "delegation",
    "parent_superseded",
    "child_superseded",
    "log_hops",
    "parent_ghost",
    "child_ghost",
    "parent_payload_missing",
    "inverse_degree",
)
FEATURE_GROUPS: dict[str, tuple[int, ...]] = {
    name: tuple(i for i, f in enumerate(NODE_FEATURES) if keep(f))
    for name, keep in {
        "lexical": lambda f: f in LEXICAL_FEATURES,
        "role": lambda f: f.startswith("role_"),
        "framework": lambda f: f.startswith("framework_"),
        "position": lambda f: f in POSITION_FEATURES,
        "dependency": lambda f: f in DEPENDENCY_FEATURES,
    }.items()
}
_HAS_ERROR = LEXICAL_FEATURES.index("has_error")
_HAS_TRANSIENT = LEXICAL_FEATURES.index("has_transient")
_HAS_UNABLE = LEXICAL_FEATURES.index("has_unable")


@dataclass(slots=True, eq=False)
class ExecutionGraph:
    """Model input for one trace. Nodes are in topological order."""

    trace_id: str
    span_ids: list[str]
    x: np.ndarray
    """Node features, shape (n, len(NODE_FEATURES))."""
    rows: np.ndarray
    """Rows of the embedding table, -1 where the payload is missing."""
    parents: np.ndarray
    """Candidate dependencies, shape (n, MAX_PARENTS), padded with -1."""
    edge_attr: np.ndarray
    """Edge features, shape (n, MAX_PARENTS, len(EDGE_FEATURES))."""
    agents: list[str]
    identity: np.ndarray
    """Agent distribution of every node, shape (n, len(agents)). One-hot for recorded spans."""
    ghost: np.ndarray
    payload_missing: np.ndarray
    table: EmbeddingTable = field(repr=False)
    decisive: np.ndarray | None = None
    """Label mask over nodes, if the trace is annotated."""
    responsible: tuple[str, ...] = ()
    decisive_lost: bool = False

    def __len__(self) -> int:
        return len(self.span_ids)

    @property
    def embeddings(self) -> np.ndarray:
        return self.table.array[self.rows]

    def feature(self, name: str) -> np.ndarray:
        return self.x[:, NODE_FEATURES.index(name)]

    def compact(self) -> ExecutionGraph:
        """Store features in half precision. Used when many fault variants are kept in memory."""
        self.x = self.x.astype(np.float16)
        self.edge_attr = self.edge_attr.astype(np.float16)
        self.parents = self.parents.astype(np.int16)
        return self


def build_graph(
    observed: Trace | Telemetry, store: ContentStore, view: View = "ghost"
) -> ExecutionGraph:
    """Turn collected records into an execution graph.

    ``ghost`` adds a node for every recoverable missing span, ``contracted`` keeps recorded spans
    only and bridges the gaps, and ``sequence`` reads the records as a flat log. Passing a
    ``Telemetry`` object attaches the labels of dropped spans for training and scoring.
    """
    telemetry = observed if isinstance(observed, Telemetry) else Telemetry(observed)
    trace = telemetry.observed
    if not trace.spans:
        raise ValueError(f"trace {trace.id!r} has no records")
    if view == "sequence":
        nodes = as_sequence(trace)
    else:
        nodes = reconstruct(trace)
        if view == "contracted":
            nodes = contract(nodes)
    graph = _featurize(trace, nodes, store, sequential=view == "sequence")
    if trace.failure is not None:
        _attach_labels(graph, nodes, telemetry)
    return graph


def _attach_labels(graph: ExecutionGraph, nodes: list[Node], telemetry: Telemetry) -> None:
    failure = telemetry.observed.failure
    decisive = set(failure.spans)
    dropped = telemetry.dropped
    graph.decisive = np.array(
        [
            (node.id in decisive)
            if not node.ghost or node.stamp not in dropped
            else (dropped[node.stamp].id in decisive)
            for node in nodes
        ]
    )
    graph.responsible = tuple(failure.agents)
    graph.decisive_lost = not any(s.id in decisive for s in telemetry.observed.spans)


def _featurize(
    trace: Trace, nodes: list[Node], store: ContentStore, sequential: bool
) -> ExecutionGraph:
    n = len(nodes)
    index = {id(node): i for i, node in enumerate(nodes)}
    parents = [sorted({index[id(p)] for p in node.parents}) for node in nodes]
    children: list[list[int]] = [[] for _ in range(n)]
    ancestors = np.zeros((n, n), dtype=bool)  # ancestors[u, v]: u precedes v causally
    for v in range(n):
        for u in parents[v]:
            children[u].append(v)
            ancestors[u, v] = True
            ancestors[:, v] |= ancestors[:, u]

    ghost = np.array([node.ghost for node in nodes])
    missing = np.array([node.payload_missing for node in nodes])
    content = [None if missing[i] else store.span(nodes[i].span) for i in range(n)]
    task = store.vector(trace.task)
    rows = np.array([-1 if c is None else c.row for c in content])
    cues = np.stack(
        [np.zeros(len(LEXICAL_FEATURES), np.float32) if c is None else c.cues for c in content]
    )
    embeddings = store.table.array[rows]
    similarity = embeddings @ embeddings.T

    overlap, evidence = _token_evidence(trace.task, content, ancestors)
    agents, identity, known, counts = _identify(
        nodes, parents, children, ancestors, trace.roster, sequential
    )
    same_agent = identity @ identity.T

    superseded = np.zeros(n, dtype=bool)
    for i in range(n):
        if missing[i] or cues[i, _HAS_TRANSIENT] == 0:
            continue
        repeats = [similarity[i, c] for c in children[i] if known[c] == known[i] and not missing[c]]
        superseded[i] = bool(repeats) and max(repeats) > RETRY_SIMILARITY

    depth, height = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for i in range(n):
        depth[i] = 1 + max((depth[p] for p in parents[i]), default=-1)
    for i in reversed(range(n)):
        height[i] = 1 + max((height[c] for c in children[i]), default=-1)

    x = np.zeros((n, len(NODE_FEATURES)), dtype=np.float32)
    max_depth = max(1, depth.max())
    task_similarity = embeddings @ task
    for i in range(n):
        before, after, peer = ancestors[:, i], ancestors[i], same_agent[i] > 0.5
        concurrent = int((~(after | before)).sum()) - 1
        up, down = parents[i], children[i]
        position = [
            depth[i] / max_depth,
            height[i] / max_depth,
            min(depth[i], 20) / 20,
            min(height[i], 20) / 20,
            float(depth[i] == 0),
            float(height[i] == 0),
            float(depth[i] <= 1),
            np.log1p(n) / 5,
            np.log1p(max_depth) / 5,
        ]
        dependency = [
            min(concurrent, 5) / 5,
            _max(similarity[before, i]),
            _max(similarity[before & peer, i]),
            _max(similarity[i, after]),
            _max(similarity[i, after & peer]),
            np.mean([similarity[p, i] for p in up]) if up else 0.0,
            np.mean([similarity[i, c] for c in down]) if down else 0.0,
            task_similarity[i],
            similarity[i, n - 1],
            *evidence[i],
            max((cues[c, _HAS_ERROR] for c in down if not missing[c]), default=0.0),
            max((cues[c, _HAS_UNABLE] for c in down if not missing[c]), default=0.0),
            max((cues[p, _HAS_ERROR] for p in up if not missing[p]), default=0.0),
            float(superseded[i]),
            min(5, sum(same_agent[i] * before)) / 5,
        ]
        x[i] = np.concatenate(
            [
                cues[i],
                [ghost[i], missing[i] and not ghost[i]],
                _role_vector(i, nodes, known, identity, agents, counts),
                [trace.framework == f for f in FRAMEWORKS],
                position,
                dependency,
            ]
        )

    edges, edge_attr = _candidate_dependencies(
        nodes,
        parents,
        ancestors,
        overlap,
        similarity,
        same_agent,
        superseded,
        depth,
        ghost,
        missing,
    )
    return ExecutionGraph(
        trace_id=trace.id,
        span_ids=[node.id for node in nodes],
        x=x,
        rows=rows,
        parents=edges,
        edge_attr=edge_attr,
        agents=agents,
        identity=identity,
        ghost=ghost,
        payload_missing=missing,
        table=store.table,
    )


def _token_evidence(
    task: str, content: list[SpanContent | None], ancestors: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted token overlap between spans, and novelty and reuse of every span.

    ``overlap[u, v]`` is the share of the inverse-frequency-weighted tokens of v that occur in u.
    The evidence columns are novelty, reuse, novelty of numbers and reuse of numbers.
    """
    n = len(content)
    vocabulary: dict[str, int] = {}
    ids = [
        [vocabulary.setdefault(t, len(vocabulary)) for t in c.tokens] if c is not None else []
        for c in content
    ]
    size = len(vocabulary) + 1
    occurs = np.zeros((n, size), dtype=np.float32)
    for i, row in enumerate(ids):
        occurs[i, row] = 1
    in_task = np.zeros(size, dtype=bool)
    in_task[[vocabulary[t] for t in evidence_tokens(task) if t in vocabulary]] = True
    numeric = np.zeros(size, dtype=bool)
    numeric[[i for t, i in vocabulary.items() if t[0].isdigit()]] = True

    idf = np.log((n + 1) / (occurs.sum(0) + 0.5)).clip(0)
    weighted = occurs * idf
    overlap = (weighted @ occurs.T) / (weighted.sum(1) + 1e-6)[None, :]

    evidence = np.zeros((n, 4))
    for i in range(n):
        own = occurs[i] > 0
        fresh = own & ~((occurs[ancestors[:, i]].sum(0) > 0) | in_task)
        later = occurs[ancestors[i]].sum(0) > 0
        fresh_numbers = fresh & numeric
        evidence[i] = (
            fresh.sum() / max(1, own.sum()),
            (fresh & later).sum() / max(1, fresh.sum()),
            fresh_numbers.sum() / max(1, (own & numeric).sum()),
            (fresh_numbers & later).sum() / max(1, fresh_numbers.sum()),
        )
    return overlap, evidence


def _identify(nodes, parents, children, ancestors, roster, sequential):
    """Agent posterior of every node.

    Recorded spans are certain. A ghost in a chain is scored by the hand-over statistics of the
    trace. In a concurrent layer, agents that already occupy another span are ruled out.
    """
    n = len(nodes)
    known = [None if node.ghost else node.span.agent for node in nodes]
    counts = Counter(a for a in known if a is not None)
    handover = Counter(
        (known[p], known[i])
        for i in range(n)
        for p in parents[i]
        if known[p] is not None and known[i] is not None
    )
    agents = sorted({*counts, *roster})
    column = {a: k for k, a in enumerate(agents)}
    identity = np.zeros((n, len(agents)), dtype=np.float32)
    for i in range(n):
        if known[i] is not None:
            identity[i, column[known[i]]] = 1
            continue
        score = np.array([np.log(counts[a] or _TRANSITION_PRIOR) for a in agents])
        peers = (
            []
            if sequential
            else [
                j
                for j in range(n)
                if j != i and parents[j] == parents[i] and not (ancestors[i, j] or ancestors[j, i])
            ]
        )
        if not peers:
            for p in parents[i][:3]:
                if known[p] is None:
                    continue
                score += np.array(
                    [np.log(handover[known[p], a] + _TRANSITION_PRIOR) for a in agents]
                )
                target = nodes[p].span.delegates_to.lower()
                if target:
                    score += np.array([3.0 if a.lower() in target else 0.0 for a in agents])
            for c in children[i][:3]:
                if known[c] is not None:
                    score += np.array(
                        [np.log(handover[a, known[c]] + _TRANSITION_PRIOR) for a in agents]
                    )
        for j in peers:
            if known[j] is not None:
                score[column[known[j]]] -= 12
        score -= score.max()
        identity[i] = np.exp(score) / np.exp(score).sum()
    return agents, identity, known, counts


def _role_vector(i, nodes, known, identity, agents, counts) -> np.ndarray:
    role = np.zeros(len(ROLES), dtype=np.float32)
    if known[i] is not None:
        role[ROLES.index(nodes[i].span.role)] = 1
        return role
    for j, agent in enumerate(known):
        if agent is not None:
            column = ROLES.index(nodes[j].span.role)
            role[column] += identity[i, agents.index(agent)] / counts[agent]
    for k, agent in enumerate(agents):
        if not counts[agent]:
            role[ROLES.index(infer_role(agent))] += identity[i, k]
    return role


def _candidate_dependencies(
    nodes, parents, ancestors, overlap, similarity, same_agent, superseded, depth, ghost, missing
) -> tuple[np.ndarray, np.ndarray]:
    """Causal parents, the latest earlier span of the same agent, and the most reused ancestors."""
    n = len(nodes)
    edges = np.full((n, MAX_PARENTS), -1, dtype=int)
    attr = np.zeros((n, MAX_PARENTS, len(EDGE_FEATURES)), dtype=np.float32)
    orchestrates = [not node.ghost and node.span.role == "orchestrator" for node in nodes]
    for i in range(n):
        chosen = list(parents[i][:MAX_PARENTS])
        own = [j for j in np.flatnonzero(ancestors[:, i]) if same_agent[i, j] > 0.5]
        own = [j for j in own if j not in chosen]
        if own:
            chosen.append(own[-1])
        relevance = np.where(ancestors[:, i], overlap[:, i] + 0.3 * similarity[:, i], -1)
        for j in np.argsort(-relevance):
            if len(chosen) >= MAX_PARENTS or relevance[j] <= 0.05:
                break
            if j not in chosen:
                chosen.append(j)
        for k, j in enumerate(chosen[:MAX_PARENTS]):
            edges[i, k] = j
            attr[i, k] = (
                j in parents[i],
                same_agent[i, j],
                overlap[j, i],
                overlap[i, j],
                similarity[j, i],
                orchestrates[j] and not orchestrates[i] and not ghost[i],
                superseded[j],
                superseded[i],
                np.log1p(max(0, depth[i] - depth[j])) / 3,
                ghost[j],
                ghost[i],
                missing[j],
                1.0 / len(chosen),
            )
    return edges, attr


def _max(values: np.ndarray) -> float:
    return float(values.max()) if values.size else 0.0
