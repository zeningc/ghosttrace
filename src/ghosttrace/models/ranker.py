"""LightGBM ranker over span features and compressed payload embeddings."""

from __future__ import annotations

import numpy as np

from ..graph import FEATURE_GROUPS, NODE_FEATURES
from .base import Scorer, register


@register("lightgbm")
class LightGBMScorer(Scorer):
    view = "sequence"

    def __init__(self, components: int = 24, **options) -> None:
        self.components = components
        self.options = {
            "n_estimators": 150,
            "learning_rate": 0.04,
            "num_leaves": 15,
            "min_child_samples": 60,
            "subsample": 0.7,
            "subsample_freq": 1,
            "colsample_bytree": 0.4,
            "reg_lambda": 5,
            "n_jobs": 2,
            **options,
        }
        hidden = set(FEATURE_GROUPS["dependency"])
        self.columns = [i for i in range(len(NODE_FEATURES)) if i not in hidden]
        self.model = self.projection = None

    def fit(self, variants, weights=None, seed=0):
        import lightgbm
        from sklearn.decomposition import PCA

        weights = np.ones(len(variants)) if weights is None else weights
        rows = [
            (g, w)
            for graphs, w in zip(variants, weights, strict=True)
            for g in graphs
            if g.decisive.any()
        ]
        graphs = [g for g, _ in rows]
        used = np.unique(np.concatenate([g.rows for g in graphs]))
        self.projection = PCA(self.components, random_state=0).fit(graphs[0].table.array[used])
        self.model = lightgbm.LGBMRanker(
            random_state=seed, verbose=-1, label_gain=[0, 1], **self.options
        ).fit(
            self._table(graphs),
            np.concatenate([g.decisive for g in graphs]).astype(int),
            group=[len(g) for g in graphs],
            sample_weight=np.concatenate([np.full(len(g), w) for g, w in rows]),
        )
        return self

    def predict(self, graphs):
        if self.model is None:
            raise RuntimeError("LightGBMScorer is not trained")
        out = []
        for graph in graphs:
            score = self.model.booster_.predict(self._table([graph]), num_threads=1)
            weights = np.exp(score - score.max())
            out.append(weights / weights.sum())
        return out

    def _table(self, graphs):
        features = np.vstack([g.x for g in graphs]).astype(np.float32)[:, self.columns]
        embeddings = np.vstack([g.embeddings for g in graphs])
        return np.hstack([features, self.projection.transform(embeddings)])
