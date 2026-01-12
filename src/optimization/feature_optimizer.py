from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .optimizer import (
    OptimizationCandidate,
    OptimizationResult,
    Optimizer,
    MetricFunc,
    accuracy,
    train_val_split_time_series,
)


ModelFactory = Callable[[], Any]


class FeatureOptimizer(Optimizer):
    def __init__(
        self,
        candidate_ks: Sequence[int] = (10, 20, 30),
        metric: Optional[MetricFunc] = None,
        maximize: bool = True,
        val_ratio: float = 0.2,
    ):
        self.candidate_ks = list(candidate_ks)
        self.metric = metric or accuracy
        self.maximize = maximize
        self.val_ratio = val_ratio

    def rank_features(self, X: pd.DataFrame, y: Any) -> pd.Series:
        y_np = np.asarray(y).astype(float)
        numeric_X = X.select_dtypes(include=["number"])
        if numeric_X.empty:
            return pd.Series(dtype=float)
        y_s = pd.Series(y_np, index=numeric_X.index)
        corr = numeric_X.corrwith(y_s).abs().fillna(0.0)
        return corr.sort_values(ascending=False)

    def select_top_k(self, ranking: pd.Series, k: int) -> List[str]:
        if ranking.empty or k <= 0:
            return []
        return list(ranking.head(k).index)

    def _predict(self, model: Any, X: pd.DataFrame) -> np.ndarray:
        if hasattr(model, "predict_proba"):
            proba = np.asarray(model.predict_proba(X))
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return (proba[:, 1] >= 0.5).astype(int)
        pred = np.asarray(model.predict(X))
        if pred.dtype.kind in {"f"}:
            return (pred >= 0.5).astype(int)
        return pred.astype(int)

    def optimize(
        self,
        model_factory: ModelFactory,
        X: pd.DataFrame,
        y: Any,
    ) -> OptimizationResult:
        ranking = self.rank_features(X, y)
        if ranking.empty:
            best = OptimizationCandidate(selected_features=[], score=0.0)
            return OptimizationResult(best=best, history=[], meta={"trials": 0})

        X_train, X_val, y_train, y_val = train_val_split_time_series(
            X, y, val_ratio=self.val_ratio
        )

        history: List[OptimizationCandidate] = []
        best_candidate: Optional[OptimizationCandidate] = None

        for k in self.candidate_ks:
            selected = self.select_top_k(ranking, k)
            if not selected:
                continue
            model = model_factory()
            model.fit(X_train[selected], y_train)
            y_pred = self._predict(model, X_val[selected])
            score = float(self.metric(y_val, y_pred))
            cand = OptimizationCandidate(selected_features=list(selected), score=score, metrics={"metric": score})
            history.append(cand)
            if best_candidate is None:
                best_candidate = cand
                continue
            if self.maximize and cand.score > best_candidate.score:
                best_candidate = cand
            if (not self.maximize) and cand.score < best_candidate.score:
                best_candidate = cand

        if best_candidate is None:
            best_candidate = OptimizationCandidate(selected_features=[], score=0.0)
        return OptimizationResult(best=best_candidate, history=history, meta={"trials": len(history)})
