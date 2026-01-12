import numpy as np
import pandas as pd

from src.optimization.hyperparameter_optimizer import HyperparameterOptimizer
from src.optimization.feature_optimizer import FeatureOptimizer
from src.optimization.strategy_optimizer import StrategyOptimizer
from src.optimization.online_learner import OnlineLearner


class ThresholdClassifier:
    def __init__(self, threshold: float = 0.0):
        self.threshold = float(threshold)

    def set_params(self, **params):
        if "threshold" in params:
            self.threshold = float(params["threshold"])
        return self

    def fit(self, X, y):
        return self

    def predict(self, X):
        x = np.asarray(X["x"])
        return (x > self.threshold).astype(int)


class CorrelationClassifier:
    def __init__(self):
        self.weights = None

    def fit(self, X, y):
        y = np.asarray(y).astype(float)
        Xn = X.select_dtypes(include=["number"]).to_numpy(dtype=float)
        y0 = y - y.mean()
        X0 = Xn - Xn.mean(axis=0, keepdims=True)
        denom = (np.linalg.norm(X0, axis=0) * (np.linalg.norm(y0) + 1e-12)) + 1e-12
        corr = (X0.T @ y0) / denom
        self.weights = np.sign(corr)
        return self

    def predict(self, X):
        Xn = X.select_dtypes(include=["number"]).to_numpy(dtype=float)
        score = Xn @ self.weights
        return (score > 0).astype(int)


class PartialFitModel:
    def __init__(self):
        self.partial_fit_calls = 0

    def partial_fit(self, X, y):
        self.partial_fit_calls += 1
        return self


def test_hyperparameter_optimizer_selects_best_threshold():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 200)
    y = (x > 0).astype(int)
    X = pd.DataFrame({"x": x})

    opt = HyperparameterOptimizer(param_grid={"threshold": [-0.5, 0.0, 0.5]})
    res = opt.optimize(model_factory=lambda: ThresholdClassifier(), X=X, y=y)

    assert res.best.params["threshold"] == 0.0
    assert len(res.history) == 3


def test_feature_optimizer_ranks_and_selects_signal_feature():
    rng = np.random.default_rng(1)
    n = 300
    f1 = rng.normal(0, 1, n)
    y = (f1 > 0).astype(int)
    f2 = rng.normal(0, 1, n)
    f3 = rng.normal(0, 1, n)
    X = pd.DataFrame({"f1": f1, "f2": f2, "f3": f3})

    opt = FeatureOptimizer(candidate_ks=(1, 2, 3))
    ranking = opt.rank_features(X, y)
    assert ranking.index[0] == "f1"

    res = opt.optimize(model_factory=lambda: CorrelationClassifier(), X=X, y=y)
    assert res.best.selected_features is not None
    assert "f1" in res.best.selected_features
    assert res.best.score >= 0.8


def test_strategy_optimizer_grid_search():
    opt = StrategyOptimizer(param_grid={"a": [0, 1, 2], "b": [0, 5]})

    def objective(params):
        return -((params["a"] - 2) ** 2) - ((params["b"] - 5) ** 2)

    res = opt.optimize(objective=objective)
    assert res.best.params == {"a": 2, "b": 5}


def test_online_learner_uses_partial_fit_and_detects_drift():
    learner = OnlineLearner(window_size=50, drift_threshold=1.0)
    model = PartialFitModel()

    X_new = pd.DataFrame({"x": np.arange(10, dtype=float)})
    y_new = np.arange(10, dtype=int)
    learner.update(model, X_new, y_new)
    assert model.partial_fit_calls == 1

    X_ref = pd.DataFrame({"x": np.zeros(100, dtype=float), "y": np.zeros(100, dtype=float)})
    X_shift = pd.DataFrame({"x": np.ones(100, dtype=float) * 10.0, "y": np.zeros(100, dtype=float)})
    report = learner.detect_drift(X_ref, X_shift)
    assert report.drift_score > 1.0
    assert learner.is_drifted(report) is True
