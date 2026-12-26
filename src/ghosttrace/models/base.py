"""Common interface and registry of all localizers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from ..graph import ExecutionGraph, View
from ..training import TrainConfig, fit_network, predict_network

_REGISTRY: dict[str, Callable[..., Scorer]] = {}


class Scorer(ABC):
    """Assigns a probability to every node of an execution graph.

    ``view`` selects the graph a scorer reads, see ``ghosttrace.graph.build_graph``.
    """

    view: View = "ghost"
    trainable: ClassVar[bool] = True

    def fit(
        self,
        variants: Sequence[Sequence[ExecutionGraph]],
        weights: np.ndarray | None = None,
        seed: int = 0,
    ) -> Scorer:
        """Train on a list of telemetry variants per trace. Variant 0 is the complete graph."""
        return self

    @abstractmethod
    def predict(self, graphs: Sequence[ExecutionGraph]) -> list[np.ndarray]:
        """Return one probability vector per graph."""

    def edge_weights(self, graph: ExecutionGraph) -> np.ndarray | None:
        """Influence of parents on children, W[child, parent], if the scorer learns one."""
        return None

    @property
    def num_parameters(self) -> int:
        return 0

    def state(self) -> dict[str, Any]:
        raise NotImplementedError(f"{type(self).__name__} cannot be saved")

    def load_state(self, state: dict[str, Any]) -> None:
        raise NotImplementedError(f"{type(self).__name__} cannot be loaded")


class NetworkScorer(Scorer):
    """Scorer backed by a network that maps a batch to log-probabilities."""

    training = TrainConfig()

    def __init__(self, training: TrainConfig | None = None, **options: Any) -> None:
        self.training = training or self.training
        self.options = options
        self.network: nn.Module | None = None

    @abstractmethod
    def build(self) -> nn.Module: ...

    def fit(self, variants, weights=None, seed=0):
        weights = np.ones(len(variants), np.float32) if weights is None else weights
        self.options.setdefault("embedding_dim", variants[0][0].table.array.shape[1])
        torch.manual_seed(seed)
        self.network = fit_network(self.build(), variants, weights, self.training, seed)
        return self

    def predict(self, graphs):
        return predict_network(self._fitted(), graphs)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self._fitted().parameters())

    def state(self) -> dict[str, Any]:
        return {"options": self.options, "weights": self._fitted().state_dict()}

    def load_state(self, state: dict[str, Any]) -> None:
        self.options = dict(state["options"])
        self.network = self.build()
        self.network.load_state_dict(state["weights"])
        self.network.eval()

    def _fitted(self) -> nn.Module:
        if self.network is None:
            raise RuntimeError(f"{type(self).__name__} is not trained, call fit() or load a model")
        return self.network


def register(name: str, **defaults: Any) -> Callable[[type[Scorer]], type[Scorer]]:
    """Make a scorer available by name, optionally with preset options."""

    def decorate(cls: type[Scorer]) -> type[Scorer]:
        if name in _REGISTRY:
            raise ValueError(f"method {name!r} is already registered")
        _REGISTRY[name] = lambda **options: cls(**{**defaults, **options})
        return cls

    return decorate


def create(name: str, **options: Any) -> Scorer:
    if name not in _REGISTRY:
        raise KeyError(f"unknown method {name!r}, available: {', '.join(available())}")
    return _REGISTRY[name](**options)


def available() -> list[str]:
    return sorted(_REGISTRY)
