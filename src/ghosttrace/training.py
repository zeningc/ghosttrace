"""Batching and the training loop shared by all neural localizers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn

from .graph import EDGE_FEATURES, MAX_PARENTS, NODE_FEATURES, ExecutionGraph

MASKED = -1e9


@dataclass(slots=True)
class Batch:
    """Padded graphs. Shapes use B graphs, N nodes, P candidate parents."""

    x: Tensor  # (B, N, node features)
    embeddings: Tensor  # (B, N, embedding dim)
    parents: Tensor  # (B, N, P), -1 where absent
    edge_attr: Tensor  # (B, N, P, edge features)
    mask: Tensor  # (B, N), true for real nodes
    ghost: Tensor  # (B, N)
    payload_missing: Tensor  # (B, N)
    decisive: Tensor  # (B, N), 1 for decisive spans
    responsibility: Tensor  # (B, N), identity mass on responsible agents

    @property
    def edge_mask(self) -> Tensor:
        return self.parents >= 0

    @property
    def parent_index(self) -> Tensor:
        return self.parents.clamp(min=0)


def collate(graphs: Sequence[ExecutionGraph]) -> Batch:
    b, n = len(graphs), max(len(g) for g in graphs)
    dim = graphs[0].table.array.shape[1]
    x = np.zeros((b, n, len(NODE_FEATURES)), np.float32)
    embeddings = np.zeros((b, n, dim), np.float32)
    parents = np.full((b, n, MAX_PARENTS), -1)
    edge_attr = np.zeros((b, n, MAX_PARENTS, len(EDGE_FEATURES)), np.float32)
    mask, ghost, missing = (np.zeros((b, n), bool) for _ in range(3))
    decisive, responsibility = (np.zeros((b, n), np.float32) for _ in range(2))
    for i, g in enumerate(graphs):
        k = len(g)
        x[i, :k] = g.x
        embeddings[i, :k] = g.embeddings
        parents[i, :k] = g.parents
        edge_attr[i, :k] = g.edge_attr
        mask[i, :k] = True
        ghost[i, :k] = g.ghost
        missing[i, :k] = g.payload_missing
        if g.decisive is not None:
            decisive[i, :k] = g.decisive
            columns = [g.agents.index(a) for a in g.responsible if a in g.agents]
            responsibility[i, :k] = g.identity[:, columns].sum(1)
    arrays = (x, embeddings, parents, edge_attr, mask, ghost, missing, decisive, responsibility)
    return Batch(*(torch.from_numpy(a) for a in arrays))


def make_batches(
    graphs: Sequence[ExecutionGraph],
    size: int,
    rng: np.random.Generator | None = None,
    max_nodes: int = 2600,
) -> list[list[int]]:
    """Group graphs of similar length. ``max_nodes`` bounds the padded size of a batch."""
    jitter = [0.0 if rng is None else rng.random() * 3 for _ in graphs]
    order = np.argsort([len(g) + j for g, j in zip(graphs, jitter, strict=True)])
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        full = len(current) >= size or (len(current) + 1) * len(graphs[i]) > max_nodes
        if current and full:
            batches.append(current)
            current = []
        current.append(int(i))
    batches.append(current)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def draw_variants(
    variants: Sequence[Sequence[ExecutionGraph]], rng: np.random.Generator, complete: float = 0.35
) -> list[int]:
    """Pick one telemetry variant per trace. Index 0 is the complete graph."""
    return [0 if rng.random() < complete else int(rng.integers(len(v))) for v in variants]


@dataclass(frozen=True, slots=True)
class TrainConfig:
    epochs: int = 18
    batch_size: int = 32
    learning_rate: float = 2e-3
    weight_decay: float = 1e-2
    agent_loss: float = 0.5
    clip_norm: float = 1.0
    warmup: float = 0.15


def localization_loss(log_prob: Tensor, batch: Batch, agent_loss: float) -> Tensor:
    """Negative log-likelihood of the decisive spans and of the responsible agents, per graph."""
    span = -torch.logsumexp(log_prob.masked_fill(batch.decisive == 0, MASKED), -1)
    agent = -torch.log((log_prob.exp() * batch.responsibility).sum(-1).clamp(1e-6, 1))
    return span + agent_loss * agent


def fit_network(
    model: nn.Module,
    variants: Sequence[Sequence[ExecutionGraph]],
    weights: np.ndarray,
    config: TrainConfig,
    seed: int,
) -> nn.Module:
    """Train on one randomly drawn telemetry variant per trace and epoch.

    Variants whose decisive span cannot be recovered carry no target and are skipped.
    """
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = None
    model.train()
    for _ in range(config.epochs):
        drawn = [v[k] for v, k in zip(variants, draw_variants(variants, rng), strict=True)]
        usable = [i for i, g in enumerate(drawn) if g.decisive.any()]
        graphs, weight = [drawn[i] for i in usable], weights[usable]
        batches = make_batches(graphs, config.batch_size, rng)
        if schedule is None:
            # The number of batches varies slightly between epochs, hence the margin.
            schedule = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                config.learning_rate,
                total_steps=(len(batches) + 40) * config.epochs,
                pct_start=config.warmup,
            )
        for ids in batches:
            batch = collate([graphs[i] for i in ids])
            w = torch.tensor(weight[ids], dtype=torch.float32)
            loss = localization_loss(model(batch), batch, config.agent_loss)
            loss = (loss * w).sum() / w.sum()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.clip_norm)
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def predict_network(
    model: nn.Module, graphs: Sequence[ExecutionGraph], transform=torch.exp
) -> list[np.ndarray]:
    out: list[np.ndarray] = [np.empty(0)] * len(graphs)
    for ids in make_batches(graphs, 64):
        scores = transform(model(collate([graphs[i] for i in ids]))).numpy()
        for row, i in enumerate(ids):
            out[i] = scores[row, : len(graphs[i])]
    return out


def balance_weights(labels: Sequence[str]) -> np.ndarray:
    """Inverse square-root frequency weights, normalized to mean one."""
    count = Counter(labels)
    weights = np.array([1 / np.sqrt(count[label]) for label in labels])
    return (weights / weights.mean()).astype(np.float32)
