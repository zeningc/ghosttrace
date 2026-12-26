"""Localizers that need no training."""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from ..graph import ExecutionGraph
from .base import Scorer, register


class HeuristicScorer(Scorer):
    trainable = False
    view = "contracted"

    def predict(self, graphs):
        return [self.score(g) for g in graphs]

    @abstractmethod
    def score(self, graph: ExecutionGraph) -> np.ndarray: ...


@register("uniform")
class UniformScorer(HeuristicScorer):
    view = "sequence"

    def score(self, graph):
        return np.full(len(graph), 1 / len(graph))


@register("last-span")
class LastSpanScorer(HeuristicScorer):
    view = "sequence"

    def score(self, graph):
        out = np.zeros(len(graph))
        out[-1] = 1
        return out


@register("pagerank")
class PageRankScorer(HeuristicScorer):
    """Personalized random walk from the failing span towards suspicious ancestors.

    Follows MonitorRank and MicroRCA, with textual symptoms in place of service metrics.
    """

    def __init__(self, damping: float = 0.85, iterations: int = 60) -> None:
        self.damping, self.iterations = damping, iterations

    def score(self, graph):
        n = len(graph)
        symptom = (
            0.1
            + _column(graph, "has_error")
            + _column(graph, "has_transient")
            + 0.5 * _column(graph, "has_hedge")
            + _column(graph, "has_unable")
        )
        transition = np.zeros((n, n))
        for i in range(n):
            for j in graph.parents[i][graph.parents[i] >= 0]:
                transition[i, j] = symptom[j]
            transition[i, i] = 0.5 * symptom[i]
            transition[i] /= transition[i].sum()
        restart = np.zeros(n)
        restart[-1] = 1
        rank = restart.copy()
        for _ in range(self.iterations):
            rank = (1 - self.damping) * restart + self.damping * rank @ transition
        return rank / rank.sum()


@register("agenttrace")
class AgentTraceScorer(HeuristicScorer):
    """Weighted structural and textual features of the ancestors of the failing span.

    Re-implementation of the published feature groups and weights of AgentTrace.
    """

    def score(self, graph):
        import networkx as nx

        n = len(graph)
        dag = nx.DiGraph()
        dag.add_nodes_from(range(n))
        for i in range(n):
            for k, j in enumerate(graph.parents[i]):
                if j >= 0 and graph.edge_attr[i, k, 0] > 0:
                    dag.add_edge(int(j), i)
        hops = nx.single_source_shortest_path_length(dag.reverse(copy=False), n - 1)
        distance = np.array([hops.get(i, n) for i in range(n)], float)
        position = np.arange(n) / n
        out_degree = np.array([dag.out_degree(i) for i in range(n)], float)
        in_degree = np.array([dag.in_degree(i) for i in range(n)], float)
        if n <= 60:
            betweenness = np.array(list(nx.betweenness_centrality(dag).values()))
        else:
            betweenness = np.zeros(n)
        reach = np.array([len(nx.descendants(dag, i)) for i in range(n)]) / n
        length = _column(graph, "log_chars") * 10
        unusual = np.clip(np.abs(length - length.mean()) / (3 * length.std() + 1e-8), 0, 1)
        agent = graph.identity.argmax(1)
        switch = np.r_[0, agent[1:] != agent[:-1]].astype(float)

        score = (
            0.70 * _group(position, distance, _column(graph, "relative_depth"), 1 - position)
            + 0.20 * _group(out_degree, in_degree, betweenness, reach)
            + 0.05
            * _group(
                _column(graph, "has_error"),
                _column(graph, "has_hedge"),
                unusual,
                _column(graph, "rate_error"),
            )
            + 0.03 * _group(switch, _column(graph, "role_orchestrator"))
            + 0.02 * _group(np.full(n, 0.5), _column(graph, "rate_hedge"))
        )
        score[[i not in hops for i in range(n)]] = -1
        weights = np.exp(20 * (score - score.max()))
        return weights / weights.sum()


def _column(graph: ExecutionGraph, name: str) -> np.ndarray:
    return graph.feature(name).astype(float)


def _group(*columns: np.ndarray) -> np.ndarray:
    """Mean of min-max scaled columns."""
    return np.mean([(c - c.min()) / (c.max() - c.min() + 1e-8) for c in columns], 0)
