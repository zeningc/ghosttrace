"""Mechanisms of related fields, adapted to span-level localization on the loss-aware graph.

Each class keeps the core module of its source and replaces domain-specific inputs and labels.
Scores obtained with these classes describe the adaptation, not the original system.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..graph import EDGE_FEATURES, FEATURE_GROUPS, MAX_PARENTS, NODE_FEATURES, ExecutionGraph
from ..training import (
    MASKED,
    Batch,
    TrainConfig,
    collate,
    draw_variants,
    fit_network,
    make_batches,
    predict_network,
)
from .base import NetworkScorer, Scorer, register
from .layers import gather_parents, log_posterior, scatter_to_parents, to_dense

# ------------------------------------------------------------------------------------------------
# Stemp-Trace: directed message passing and attention biased by graph and logical-time distance
# ------------------------------------------------------------------------------------------------

_HOP_LIMIT, _UNREACHABLE = 11, 12
_TIME_BUCKETS = 32  # logarithmic, followed by one bucket for causally incomparable spans


def pairwise_distances(batch: Batch) -> tuple[Tensor, Tensor]:
    """Undirected hops on the dependency graph and bucketed length of the causal path."""
    from scipy.sparse.csgraph import shortest_path

    b, n = batch.mask.shape
    hops = np.full((b, n, n), _UNREACHABLE)
    time = np.full((b, n, n), _TIME_BUCKETS)
    parents, causal = batch.parents.numpy(), batch.edge_attr[..., 0].numpy() > 0
    for i in range(b):
        k = int(batch.mask[i].sum())
        dependency, control = np.zeros((k, k)), np.zeros((k, k))
        child, slot = np.nonzero(parents[i, :k] >= 0)
        dependency[parents[i, child, slot], child] = 1
        child, slot = np.nonzero((parents[i, :k] >= 0) & causal[i, :k])
        control[parents[i, child, slot], child] = 1
        d = shortest_path(dependency, directed=False, unweighted=True)
        hops[i, :k, :k] = np.where(np.isinf(d), _UNREACHABLE, np.minimum(d, _HOP_LIMIT))
        c = shortest_path(control, directed=True, unweighted=True)
        c = np.minimum(c, c.T)
        bucket = np.floor(np.log2(np.where(np.isinf(c), 0, c) + 1) * 4)
        time[i, :k, :k] = np.where(
            np.isinf(c), _TIME_BUCKETS, np.minimum(bucket, _TIME_BUCKETS - 1)
        )
    return torch.from_numpy(hops), torch.from_numpy(time)


class StempNet(nn.Module):
    def __init__(
        self,
        hidden: int = 96,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        embedding_dim: int = 384,
    ) -> None:
        super().__init__()

        def modules(make, count):
            return nn.ModuleList(make() for _ in range(count))

        def message():
            return nn.Sequential(nn.Linear(2 * hidden + len(EDGE_FEATURES), hidden), nn.GELU())

        def mlp(inner):
            return nn.Sequential(
                nn.Linear(hidden, inner), nn.GELU(), nn.Dropout(dropout), nn.Linear(inner, hidden)
            )

        self.input = nn.Linear(len(NODE_FEATURES) + embedding_dim, hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.message_in = modules(message, 2)
        self.message_out = modules(message, 2)
        self.update = modules(lambda: mlp(hidden), 2)
        self.update_norm = modules(lambda: nn.LayerNorm(hidden), 2)
        self.heads = heads
        self.hop_bias = nn.Embedding(_UNREACHABLE + 1, heads)
        self.time_embedding = nn.Embedding(_TIME_BUCKETS + 1, 32)
        self.time_bias = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, heads))
        self.qkv = modules(lambda: nn.Linear(hidden, 3 * hidden), layers)
        self.project = modules(lambda: nn.Linear(hidden, hidden), layers)
        self.attention_norm = modules(lambda: nn.LayerNorm(hidden), layers)
        self.feedforward_norm = modules(lambda: nn.LayerNorm(hidden), layers)
        self.feedforward = modules(lambda: mlp(2 * hidden), layers)
        self.dropout = nn.Dropout(dropout)
        self.score = nn.Linear(hidden, 1)
        nn.init.zeros_(self.hop_bias.weight)

    def forward(self, batch: Batch) -> Tensor:
        mask, index = batch.mask, batch.parent_index
        b, n = mask.shape
        h = self.input_norm(self.input(torch.cat([batch.x, batch.embeddings], -1)))
        for incoming, outgoing, update, norm in zip(
            self.message_in, self.message_out, self.update, self.update_norm, strict=True
        ):
            source = gather_parents(h, index)
            edge = torch.cat([source, h.unsqueeze(2).expand_as(source), batch.edge_attr], -1)
            from_parents = (incoming(edge) * batch.edge_mask.unsqueeze(-1)).sum(2)
            from_children = scatter_to_parents(outgoing(edge), index, batch.edge_mask)
            h = norm(h + update(from_parents + from_children))

        hops, time = pairwise_distances(batch)
        bias = self.hop_bias(hops) + self.time_bias(self.time_embedding(time))
        bias = bias.permute(0, 3, 1, 2).masked_fill(~mask[:, None, None, :], MASKED)
        width = h.shape[-1] // self.heads
        for qkv, project, norm1, norm2, feedforward in zip(
            self.qkv,
            self.project,
            self.attention_norm,
            self.feedforward_norm,
            self.feedforward,
            strict=True,
        ):
            q, k, v = qkv(norm1(h)).view(b, n, 3, self.heads, width).permute(2, 0, 3, 1, 4)
            attention = torch.softmax(q @ k.transpose(-1, -2) / width**0.5 + bias, -1)
            mixed = (self.dropout(attention) @ v).transpose(1, 2).reshape(b, n, -1)
            h = h + self.dropout(project(mixed))
            h = h + self.dropout(feedforward(norm2(h)))
        return log_posterior(self.score(h).squeeze(-1), mask)


@register("stemp-trace")
class StempScorer(NetworkScorer):
    training = TrainConfig(learning_rate=2e-4, weight_decay=1e-5)

    def build(self) -> nn.Module:
        return StempNet(**self.options)


# ------------------------------------------------------------------------------------------------
# DC-SEM-Trace: residuals of a structural equation model, propagated from children to parents
# ------------------------------------------------------------------------------------------------

# Edge features that do not reveal the payload of the child, whose embedding is predicted.
_PAYLOAD_FREE = [
    EDGE_FEATURES.index(f)
    for f in (
        "is_causal",
        "same_agent",
        "delegation",
        "log_hops",
        "parent_ghost",
        "parent_payload_missing",
        "inverse_degree",
    )
]
_SPAN_CONTEXT = [*FEATURE_GROUPS["role"], *FEATURE_GROUPS["framework"]]


class StructuralEquation(nn.Module):
    """Predicts the projected embedding of a span from its causal parents."""

    def __init__(self, target: int = 32, hidden: int = 32) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(target + 1 + len(_PAYLOAD_FREE), hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.predict = nn.Sequential(
            nn.Linear(hidden + len(_SPAN_CONTEXT), hidden), nn.GELU(), nn.Linear(hidden, target)
        )

    def _aggregate(self, y: Tensor, visible: Tensor, batch: Batch):
        causal = batch.edge_mask & (batch.edge_attr[..., 0] > 0)
        edge = batch.edge_attr[..., _PAYLOAD_FREE]
        value = gather_parents(y * visible.unsqueeze(-1), batch.parent_index)
        seen = gather_parents(visible.float().unsqueeze(-1), batch.parent_index)
        count = causal.sum(-1, keepdim=True).clamp(min=1)
        messages = self.message(torch.cat([value, seen, edge], -1)) * causal.unsqueeze(-1)
        return causal, edge, value, seen, count, messages

    def forward(self, y: Tensor, visible: Tensor, batch: Batch) -> Tensor:
        *_, count, messages = self._aggregate(y, visible, batch)
        context = batch.x[..., _SPAN_CONTEXT]
        return self.predict(torch.cat([messages.sum(2) / count, context], -1))

    def with_strength(self, y: Tensor, visible: Tensor, batch: Batch):
        """Prediction, and the change of it when each parent in turn is hidden."""
        causal, edge, value, seen, count, messages = self._aggregate(y, visible, batch)
        context, total = batch.x[..., _SPAN_CONTEXT], messages.sum(2)
        predicted = self.predict(torch.cat([total / count, context], -1))
        blank = torch.cat([torch.zeros_like(value), torch.zeros_like(seen), edge], -1)
        hidden = self.message(blank) * causal.unsqueeze(-1)
        occluded = (total.unsqueeze(2) - messages + hidden) / count.unsqueeze(-1)
        context = context.unsqueeze(2).expand(-1, -1, MAX_PARENTS, -1)
        occluded = self.predict(torch.cat([occluded, context], -1))
        strength = (predicted.unsqueeze(2) - occluded).abs().mean(-1) * causal
        return predicted, strength, causal


class ResidualRanker(nn.Module):
    """Combines span content with own, upstream and downstream anomaly scores."""

    def __init__(self, equation, projection, mean, std, hidden: int = 96, dropout: float = 0.2):
        super().__init__()
        self._frozen = (equation, projection, mean, std)
        dim, half = projection[0].shape[0], hidden // 2
        self.semantic = nn.Sequential(nn.Linear(dim, half), nn.GELU(), nn.Dropout(dropout))
        self.structural = nn.Sequential(
            nn.Linear(len(NODE_FEATURES), half), nn.LayerNorm(half), nn.GELU(), nn.Dropout(dropout)
        )
        self.fuse = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.GELU(), nn.Dropout(dropout))
        self.rank = nn.Sequential(
            nn.Linear(hidden + 4, half), nn.GELU(), nn.Dropout(dropout), nn.Linear(half, 1)
        )

    @torch.no_grad()
    def anomaly(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        equation, (center, axes), mean, std = self._frozen
        index = batch.parent_index
        visible = batch.mask & ~batch.payload_missing
        v = visible.float()
        y = (batch.embeddings - center) @ axes
        predicted, strength, causal = equation.with_strength(y, visible, batch)
        own = (((y - predicted) ** 2).mean(-1) - mean) / std
        own = own.clamp(-3, 6) * visible
        weight = strength * v.unsqueeze(-1)
        downstream = scatter_to_parents((weight * own.unsqueeze(-1)).unsqueeze(-1), index, causal)
        norm = scatter_to_parents(weight.unsqueeze(-1), index, causal)
        downstream = downstream.squeeze(-1) / (norm.squeeze(-1) + 1e-6)
        weight = gather_parents(v.unsqueeze(-1), index).squeeze(-1) * strength
        upstream = (weight * gather_parents(own.unsqueeze(-1), index).squeeze(-1)).sum(-1)
        upstream = upstream / (weight.sum(-1) + 1e-6)
        return own, upstream, downstream, v

    def forward(self, batch: Batch) -> Tensor:
        own, upstream, downstream, visible = self.anomaly(batch)
        semantic = self.semantic(batch.embeddings) * visible.unsqueeze(-1)
        flags = torch.stack([visible, batch.ghost.float()], -1)
        h = self.fuse(torch.cat([semantic, self.structural(batch.x), flags], -1))
        scores = torch.stack([own, upstream, downstream, visible], -1)
        return log_posterior(self.rank(torch.cat([h, scores], -1)).squeeze(-1), batch.mask)


def fit_structural_equation(variants, seed: int, target: int = 32, epochs: int = 10):
    """Fit the equation on visible, non-decisive spans and return its residual statistics."""
    from sklearn.decomposition import PCA

    table = variants[0][0].table.array
    rows = np.unique(np.concatenate([g.rows for graphs in variants for g in graphs]))
    pca = PCA(target, random_state=0).fit(table[rows[rows >= 0]])
    scale = 1 / np.sqrt(pca.explained_variance_.mean())
    projection = (
        torch.tensor(pca.mean_, dtype=torch.float32),
        torch.tensor(pca.components_.T * scale, dtype=torch.float32),
    )
    equation = StructuralEquation(target)
    optimizer = torch.optim.Adam(equation.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    residuals: list[Tensor] = []
    for _ in range(epochs):
        graphs = [v[int(rng.integers(len(v)))] for v in variants]
        residuals = []
        for ids in make_batches(graphs, 32, rng):
            batch = collate([graphs[i] for i in ids])
            visible = batch.mask & ~batch.payload_missing
            y = (batch.embeddings - projection[0]) @ projection[1]
            normal = visible & (batch.decisive == 0)
            error = ((y - equation(y, visible, batch)) ** 2).mean(-1)
            loss = (error * normal).sum() / normal.sum().clamp(min=1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            residuals.append(error[normal].detach())
    pooled = torch.cat(residuals)
    equation.requires_grad_(False)
    return equation, projection, float(pooled.mean()), float(pooled.std())


@register("dcsem-trace")
class StructuralEquationScorer(NetworkScorer):
    def build(self) -> nn.Module:
        raise NotImplementedError("the ranker is built from the fitted structural equation")

    def fit(self, variants, weights=None, seed=0):
        weights = np.ones(len(variants), np.float32) if weights is None else weights
        torch.manual_seed(seed)
        self.equation, *rest = fit_structural_equation(variants, seed)
        ranker = ResidualRanker(self.equation, *rest, **self.options)
        self.network = fit_network(ranker, variants, weights, self.training, seed)
        return self

    @property
    def num_parameters(self) -> int:
        return super().num_parameters + sum(p.numel() for p in self.equation.parameters())

    def state(self):
        raise NotImplementedError("dcsem-trace models cannot be saved")


# ------------------------------------------------------------------------------------------------
# EIGF-Trace: convex fusion of gradient boosting and GraphSAGE
# ------------------------------------------------------------------------------------------------


class GraphSAGE(nn.Module):
    def __init__(self, embedding_dim: int = 384, dropout: float = 0.25) -> None:
        super().__init__()
        width = len(NODE_FEATURES) + embedding_dim
        self.own1, self.near1 = nn.Linear(width, 64), nn.Linear(width, 64)
        self.own2, self.near2 = nn.Linear(64, 32), nn.Linear(64, 32)
        self.score = nn.Linear(32, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch: Batch) -> Tensor:
        x = torch.cat([batch.x, batch.embeddings], -1)
        a = to_dense(batch.edge_mask.float(), batch.parent_index).clamp(max=1)
        a = ((a + a.transpose(1, 2)) > 0).float()
        a = a / a.sum(-1, True).clamp(min=1)
        h = self.dropout(F.relu(self.own1(x) + self.near1(a @ x)))
        h = self.dropout(F.relu(self.own2(h) + self.near2(a @ h)))
        return self.score(h).squeeze(-1)


def fit_graphsage(variants, weights, seed: int, epochs: int = 18, gamma: float = 1.5) -> GraphSAGE:
    """Train with the class-weighted focal loss of the source method."""
    rng = np.random.default_rng(seed)
    model = GraphSAGE(variants[0][0].table.array.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=4e-4)
    labeled = [g for graphs in variants for g in graphs if g.decisive.any()]
    positives = sum(g.decisive.sum() for g in labeled)
    balance = float((sum(len(g) for g in labeled) - positives) / positives)
    for _ in range(epochs):
        drawn = [v[k] for v, k in zip(variants, draw_variants(variants, rng), strict=True)]
        usable = [i for i, g in enumerate(drawn) if g.decisive.any()]
        for ids in make_batches([drawn[i] for i in usable], 32, rng):
            ids = [usable[i] for i in ids]
            batch = collate([drawn[i] for i in ids])
            logits, y = model(batch), batch.decisive
            p = torch.sigmoid(logits)
            confidence = torch.where(y == 1, p, 1 - p)
            focal = torch.where(y == 1, balance, 1.0) * (1 - confidence) ** gamma
            loss = focal * F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            w = torch.tensor(weights[ids])[:, None]
            loss = (loss * batch.mask * w).sum() / (batch.mask * w).sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    return model.eval()


@register("eigf-trace")
class FusionScorer(Scorer):
    """``validation`` optionally assigns every training trace to an inner fold.

    The fusion weight is selected on one inner fold. Without an assignment, every fourth trace is
    used.
    """

    def __init__(self) -> None:
        self.tree = self.network = None
        self.alpha = 0.5

    def fit(self, variants, weights=None, seed=0, validation: np.ndarray | None = None):
        weights = np.ones(len(variants), np.float32) if weights is None else weights
        held_out = np.arange(len(variants)) % 4 == 0 if validation is None else validation
        inner = [v for v, h in zip(variants, held_out, strict=True) if not h]
        tuning = [g for v, h in zip(variants, held_out, strict=True) if h for g in v]
        inner_weights = weights[~held_out]
        torch.manual_seed(seed)
        tree = self._fit_tree(inner, inner_weights)
        network = fit_graphsage(inner, inner_weights, seed)
        self.alpha = _select_alpha(
            self._tree_probability(tree, tuning),
            predict_network(network, tuning, torch.sigmoid),
            tuning,
        )
        self.tree = self._fit_tree(variants, weights)
        self.network = fit_graphsage(variants, weights, seed)
        return self

    def predict(self, graphs):
        if self.tree is None:
            raise RuntimeError("FusionScorer is not trained")
        out = []
        tree = self._tree_probability(self.tree, graphs)
        graph = predict_network(self.network, graphs, torch.sigmoid)
        for t, g in zip(tree, graph, strict=True):
            p = np.clip((1 - self.alpha) * t + self.alpha * g, 1e-7, 1 - 1e-7)
            odds = np.log(p / (1 - p))
            weights = np.exp(odds - odds.max())
            out.append(weights / weights.sum())
        return out

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.network.parameters())

    @staticmethod
    def _fit_tree(variants, weights):
        from sklearn.ensemble import HistGradientBoostingClassifier

        rows = [
            (g, w)
            for graphs, w in zip(variants, weights, strict=True)
            for g in graphs
            if g.decisive.any()
        ]
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=42,
        ).fit(
            _tabular([g for g, _ in rows]),
            np.concatenate([g.decisive for g, _ in rows]).astype(int),
            sample_weight=np.concatenate([np.full(len(g), w) for g, w in rows]),
        )

    @staticmethod
    def _tree_probability(tree, graphs, chunk: int = 3000) -> list[np.ndarray]:
        out = []
        for start in range(0, len(graphs), chunk):
            part = graphs[start : start + chunk]
            p = tree.predict_proba(_tabular(part))[:, 1]
            out += np.split(p, np.cumsum([len(g) for g in part])[:-1])
        return out


def _tabular(graphs: list[ExecutionGraph]) -> np.ndarray:
    features = np.vstack([g.x for g in graphs]).astype(np.float32)
    return np.hstack([features, np.vstack([g.embeddings for g in graphs])])


def _select_alpha(tree, network, graphs) -> float:
    """Weight with the best average precision. Ties are resolved by Hit@3, then towards 0.5."""
    from sklearn.metrics import average_precision_score

    t, g = np.concatenate(tree), np.concatenate(network)
    y = np.concatenate([graph.decisive for graph in graphs]).astype(int)
    grid = np.linspace(0, 1, 101)
    precision = np.array([average_precision_score(y, (1 - a) * t + a * g) for a in grid])
    grid = grid[precision >= precision.max() - 1e-12]

    def hit(a: float) -> float:
        return np.mean(
            [
                graph.decisive[np.argsort(-((1 - a) * p + a * q))[:3]].any()
                for p, q, graph in zip(tree, network, graphs, strict=True)
                if graph.decisive.any()
            ]
        )

    hits = np.array([hit(a) for a in grid])
    grid = grid[hits >= hits.max() - 1e-12]
    return float(grid[np.argmin(abs(grid - 0.5))])
