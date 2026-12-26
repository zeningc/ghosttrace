"""Reference networks: MLP, BiLSTM, GCN, GAT and a graph attention control with ghost nodes."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..graph import EDGE_FEATURES
from ..training import MASKED, Batch
from .base import NetworkScorer, register
from .layers import (
    GhostEncoder,
    NodeEncoder,
    gather_parents,
    log_posterior,
    scatter_to_parents,
    to_dense,
)

LOG_FEATURES = ("dependency",)


class MLP(nn.Module):
    def __init__(self, hidden: int = 96, embedding_dim: int = 384) -> None:
        super().__init__()
        self.encoder = NodeEncoder(hidden, embedding_dim, exclude=LOG_FEATURES)
        self.score = nn.Linear(hidden, 1)

    def forward(self, batch: Batch) -> Tensor:
        return log_posterior(self.score(self.encoder(batch)).squeeze(-1), batch.mask)


class BiLSTM(nn.Module):
    def __init__(self, hidden: int = 96, embedding_dim: int = 384) -> None:
        super().__init__()
        self.encoder = NodeEncoder(hidden, embedding_dim, exclude=LOG_FEATURES)
        self.rnn = nn.LSTM(hidden, hidden // 2, 1, batch_first=True, bidirectional=True)
        self.score = nn.Linear(2 * hidden, 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, batch: Batch) -> Tensor:
        h = self.encoder(batch)
        packed = nn.utils.rnn.pack_padded_sequence(
            h, batch.mask.sum(1), batch_first=True, enforce_sorted=False
        )
        z, _ = nn.utils.rnn.pad_packed_sequence(
            self.rnn(packed)[0], batch_first=True, total_length=h.shape[1]
        )
        scores = self.score(self.dropout(torch.cat([h, z], -1))).squeeze(-1)
        return log_posterior(scores, batch.mask)


class GraphNet(nn.Module):
    """Two-directional GCN or single-head GAT over candidate dependencies."""

    def __init__(
        self, hidden: int = 96, attention: bool = False, layers: int = 2, embedding_dim: int = 384
    ) -> None:
        super().__init__()
        self.encoder = NodeEncoder(hidden, embedding_dim, exclude=LOG_FEATURES)
        self.attention = attention
        self.from_parents = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.from_children = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.attend = nn.ModuleList(
            nn.Linear(2 * hidden + len(EDGE_FEATURES), 1) for _ in range(2 * layers)
        )
        self.score = nn.Linear(hidden * (layers + 1), 1)
        self.dropout = nn.Dropout(0.3)

    def forward(self, batch: Batch) -> Tensor:
        h = self.encoder(batch)
        adjacency = to_dense(batch.edge_mask.float(), batch.parent_index).clamp(max=1)
        states = [h]
        for i, (parents, children) in enumerate(
            zip(self.from_parents, self.from_children, strict=True)
        ):
            if self.attention:
                up, down = self._attention(h, batch, adjacency, i)
            else:
                up = adjacency / (adjacency.sum(-1, True) + 1e-6)
                down = adjacency.transpose(1, 2)
                down = down / (down.sum(-1, True) + 1e-6)
            h = F.gelu(h + self.dropout(parents(up @ h) + children(down @ h)))
            states.append(h)
        return log_posterior(self.score(torch.cat(states, -1)).squeeze(-1), batch.mask)

    def _attention(self, h: Tensor, batch: Batch, adjacency: Tensor, layer: int):
        index, mask = batch.parent_index, batch.edge_mask
        source = gather_parents(h, index)
        target = h.unsqueeze(2).expand_as(source)
        pair = torch.cat([target, source, batch.edge_attr], -1)
        up = F.leaky_relu(self.attend[2 * layer](pair).squeeze(-1), 0.2).masked_fill(~mask, MASKED)
        up = to_dense(torch.softmax(up, -1) * mask, index)
        down = F.leaky_relu(self.attend[2 * layer + 1](pair).squeeze(-1), 0.2)
        # Padded slots point to node 0. The maximum keeps them from overwriting a real edge.
        dense = torch.full_like(adjacency, MASKED).scatter_reduce(
            2, index, down.masked_fill(~mask, MASKED), "amax"
        )
        return up, torch.softmax(dense.transpose(1, 2), -1) * adjacency.transpose(1, 2)


class GhostAttentionNet(nn.Module):
    """Multi-head graph attention with self loops, on the inputs of GhostTrace."""

    def __init__(
        self,
        hidden: int = 96,
        heads: int = 4,
        layers: int = 2,
        embedding_dim: int = 384,
        dropout: float = 0.3,
        ghost_nodes: bool = True,
        exclude: Sequence[str] = (),
    ) -> None:
        super().__init__()
        self.encoder = NodeEncoder(hidden, embedding_dim, dropout, exclude=exclude)
        self.ghosts = GhostEncoder(hidden, dropout, exclude)
        self.ghost_nodes = ghost_nodes
        self.heads, self.layers = heads, layers
        self.project = nn.ModuleList(
            nn.Linear(hidden, hidden, bias=False) for _ in range(2 * layers)
        )
        self.project_edge = nn.ModuleList(
            nn.Linear(len(EDGE_FEATURES), hidden, bias=False) for _ in range(2 * layers)
        )
        self.attend = nn.ParameterList(
            nn.Parameter(torch.randn(heads, 3 * (hidden // heads)) * 0.1) for _ in range(2 * layers)
        )
        self.dropout = nn.Dropout(dropout)
        self.score_recorded = nn.Linear(hidden * 2, 1)
        self.score_ghost = nn.Linear(hidden * 2, 1)

    def _propagate(self, i: int, h: Tensor, batch: Batch, to_parents: bool) -> Tensor:
        index, mask = batch.parent_index, batch.edge_mask
        b, n, p = index.shape
        shape = (b, n, p, self.heads, h.shape[-1] // self.heads)
        own = self.project[i](h).view(b, n, self.heads, -1)
        source = gather_parents(own.reshape(b, n, -1), index).view(shape)
        target = own.unsqueeze(2).expand(shape)
        edge = self.project_edge[i](batch.edge_attr).view(shape)
        receiver, sender = (source, target) if to_parents else (target, source)

        def attention(*parts: Tensor) -> Tensor:
            return F.leaky_relu((torch.cat(parts, -1) * self.attend[i]).sum(-1), 0.2)

        score, loop = attention(receiver, sender, edge), attention(own, own, torch.zeros_like(own))
        if not to_parents:
            score = score.masked_fill(~mask.unsqueeze(-1), MASKED)
            alpha = torch.softmax(torch.cat([score, loop.unsqueeze(2)], 2), 2).unsqueeze(-1)
            out = (alpha[:, :, :p] * sender).sum(2) + alpha[:, :, p] * own
        else:
            weight = torch.exp(score.clamp(-15, 15)) * mask.unsqueeze(-1)
            weight_loop = torch.exp(loop.clamp(-15, 15))
            total = weight_loop + scatter_to_parents(weight, index, mask)
            message = (weight.unsqueeze(-1) * sender).reshape(b, n, p, -1)
            out = scatter_to_parents(message, index, mask).view(b, n, self.heads, -1)
            out = (out + weight_loop.unsqueeze(-1) * own) / total.unsqueeze(-1)
        return out.reshape(b, n, -1)

    def forward(self, batch: Batch) -> Tensor:
        h = self.encoder(batch)
        if self.ghost_nodes:
            h = self.ghosts(h, batch)
        x = h
        for layer in range(self.layers):
            up = self._propagate(2 * layer, x, batch, to_parents=False)
            down = self._propagate(2 * layer + 1, x, batch, to_parents=True)
            x = F.gelu(x + self.dropout(up + down))
        z = torch.cat([h, x], -1)
        recorded, ghost = self.score_recorded(z).squeeze(-1), self.score_ghost(z).squeeze(-1)
        return log_posterior(torch.where(batch.ghost, ghost, recorded), batch.mask)


@register("mlp")
class MLPScorer(NetworkScorer):
    view = "sequence"

    def build(self) -> nn.Module:
        return MLP(**self.options)


@register("bilstm")
class BiLSTMScorer(NetworkScorer):
    view = "sequence"

    def build(self) -> nn.Module:
        return BiLSTM(**self.options)


@register("gcn", attention=False)
@register("gat", attention=True)
class GraphNetScorer(NetworkScorer):
    view = "contracted"

    def build(self) -> nn.Module:
        return GraphNet(**self.options)


@register("gat-ghost")
@register("gat-evidence", view="contracted", ghost_nodes=False)
class GhostAttentionScorer(NetworkScorer):
    def __init__(self, view="ghost", **options) -> None:
        super().__init__(**options)
        self.view = view

    def build(self) -> nn.Module:
        return GhostAttentionNet(**self.options)
