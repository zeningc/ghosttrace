"""Building blocks shared by the neural localizers."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from ..graph import FEATURE_GROUPS, NODE_FEATURES
from ..training import MASKED, Batch


class NodeEncoder(nn.Module):
    """Encodes node features and payload embeddings. ``exclude`` names feature groups to mask."""

    def __init__(
        self,
        hidden: int,
        embedding_dim: int = 384,
        dropout: float = 0.3,
        embedding_dropout: float = 0.5,
        exclude: Sequence[str] = (),
    ) -> None:
        super().__init__()
        keep = torch.ones(len(NODE_FEATURES))
        for group in exclude:
            keep[list(FEATURE_GROUPS[group])] = 0
        self.register_buffer("keep", keep)
        self.features = nn.Sequential(
            nn.Linear(len(NODE_FEATURES), hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.payload = nn.Sequential(
            nn.Dropout(embedding_dropout), nn.Linear(embedding_dim, hidden // 2), nn.GELU()
        )
        self.merge = nn.Sequential(
            nn.Linear(hidden + hidden // 2, hidden), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, batch: Batch) -> Tensor:
        features = self.features(batch.x * self.keep)
        return self.merge(torch.cat([features, self.payload(batch.embeddings)], -1))


class GhostEncoder(nn.Module):
    """Replaces the encoding of ghosts by one that depends on their context only.

    The dependency features of a ghost describe its neighbors, not its payload, and stay visible
    when that group is excluded from the node encoder.
    """

    def __init__(self, hidden: int, dropout: float = 0.3, exclude: Sequence[str] = ()) -> None:
        super().__init__()
        keep = torch.ones(len(NODE_FEATURES))
        for group in set(exclude) - {"dependency"}:
            keep[list(FEATURE_GROUPS[group])] = 0
        self.register_buffer("keep", keep)
        self.token = nn.Parameter(torch.zeros(hidden))
        self.context = nn.Sequential(
            nn.Linear(len(NODE_FEATURES), hidden), nn.GELU(), nn.Dropout(dropout)
        )

    def forward(self, encoded: Tensor, batch: Batch) -> Tensor:
        ghosts = self.context(batch.x * self.keep) + self.token
        return torch.where(batch.ghost.unsqueeze(-1), ghosts, encoded)


def log_posterior(scores: Tensor, mask: Tensor) -> Tensor:
    return torch.log_softmax(scores.masked_fill(~mask, MASKED), -1)


def gather_parents(h: Tensor, index: Tensor) -> Tensor:
    """Select the state of every candidate parent: (B, N, H) -> (B, N, P, H)."""
    b, n, p = index.shape
    flat = index.reshape(b, -1, 1).expand(-1, -1, h.shape[-1])
    return h.gather(1, flat).reshape(b, n, p, h.shape[-1])


def scatter_to_parents(messages: Tensor, index: Tensor, edge_mask: Tensor) -> Tensor:
    """Sum the messages of all children at their parents: (B, N, P, H) -> (B, N, H)."""
    b, n, _ = index.shape
    width = messages.shape[-1]
    flat = index.reshape(b, -1, 1).expand(-1, -1, width)
    values = (messages * edge_mask.unsqueeze(-1)).reshape(b, -1, width)
    return torch.zeros(b, n, width).scatter_add(1, flat, values)


def to_dense(weights: Tensor, index: Tensor) -> Tensor:
    """Edge weights as matrices W with W[child, parent]."""
    b, n, _ = index.shape
    return torch.zeros(b, n, n).scatter_add(2, index, weights)
