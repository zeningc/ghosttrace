"""Evidence propagation over a loss-aware graph."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..graph import EDGE_FEATURES
from ..training import MASKED, Batch, collate
from .base import NetworkScorer, register
from .layers import GhostEncoder, NodeEncoder, gather_parents, log_posterior, to_dense


class GhostTraceNet(nn.Module):
    """Scores recorded spans and ghosts after propagating evidence along weighted dependencies.

    The weights of the candidate parents of a span and a learned null parent sum to one, so a span
    can declare that its state is not inherited from any parent.
    """

    def __init__(
        self,
        hidden: int = 96,
        layers: int = 1,
        embedding_dim: int = 384,
        dropout: float = 0.3,
        attention_dim: int = 16,
        exclude: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.encoder = NodeEncoder(hidden, embedding_dim, dropout, exclude=exclude)
        self.ghosts = GhostEncoder(hidden, dropout, exclude)
        self.edge = nn.Sequential(nn.Linear(len(EDGE_FEATURES), 24), nn.GELU(), nn.Linear(24, 1))
        self.query = nn.Linear(hidden, attention_dim)
        self.key = nn.Linear(hidden, attention_dim)
        self.null_parent = nn.Parameter(torch.tensor(0.0))
        self.from_parents = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.from_children = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.dropout = nn.Dropout(dropout)
        self.score_recorded = nn.Linear(hidden * (layers + 1), 1)
        self.score_ghost = nn.Linear(hidden * (layers + 1), 1)

    def dependencies(self, h: Tensor, batch: Batch) -> Tensor:
        """W[child, parent]. The remaining mass of each row belongs to the null parent."""
        keys = gather_parents(self.key(h), batch.parent_index)
        match = (keys * self.query(h).unsqueeze(2)).sum(-1) / self.query.out_features**0.5
        score = self.edge(batch.edge_attr).squeeze(-1) + match
        score = score.masked_fill(~batch.edge_mask, MASKED)
        null = self.null_parent.expand(*score.shape[:2], 1)
        weights = torch.softmax(torch.cat([score, null], -1), -1)[..., :-1] * batch.edge_mask
        return to_dense(weights, batch.parent_index)

    def forward(self, batch: Batch, return_weights: bool = False):
        h = self.ghosts(self.encoder(batch), batch)
        upstream = self.dependencies(h, batch)
        downstream = upstream.transpose(1, 2)
        downstream = downstream / (downstream.sum(-1, True) + 1e-6)
        states = [h]
        for parents, children in zip(self.from_parents, self.from_children, strict=True):
            message = parents(upstream @ h) + children(downstream @ h)
            h = F.gelu(h + self.dropout(message))
            states.append(h)
        z = torch.cat(states, -1)
        recorded, ghost = self.score_recorded(z).squeeze(-1), self.score_ghost(z).squeeze(-1)
        log_prob = log_posterior(torch.where(batch.ghost, ghost, recorded), batch.mask)
        return (log_prob, upstream) if return_weights else log_prob


@register("ghosttrace")
@register("ghosttrace-no-evidence", exclude=("dependency",))
@register("ghosttrace-no-propagation", layers=0)
@register("ghosttrace-no-ghosts", view="contracted")
class GhostTraceScorer(NetworkScorer):
    def __init__(self, view="ghost", **options) -> None:
        super().__init__(**options)
        self.view = view

    def build(self) -> nn.Module:
        network = GhostTraceNet(**self.options)
        # Advances the generator by one layer, as in the runs behind the published tables.
        nn.Linear(self.options.get("hidden", 96), 1)
        return network

    @torch.no_grad()
    def edge_weights(self, graph):
        _, weights = self._fitted()(collate([graph]), return_weights=True)
        return weights[0].numpy()
