import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bankruptcy.data import load, load_config  # noqa: E402
from bankruptcy.modeling import best_threshold, cost_curve, oof_predict, scores  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


def test_data_loads_and_drops_constant():
    X, y, audit = load(load_config())
    assert len(X) == len(y) == 6819
    assert "Net Income Flag" not in X.columns
    assert audit["bankrupt"] == 220 and audit["missing_values"] == 0


def test_threshold_minimises_expected_cost():
    y = np.array([0] * 90 + [1] * 10)
    p = np.r_[np.linspace(0, 0.4, 90), np.linspace(0.3, 0.9, 10)]
    t, curve = best_threshold(y, p, c_miss=10, c_alarm=1)
    assert min(r["cost"] for r in curve) == next(r["cost"] for r in curve if r["threshold"] == t)


def test_cost_counts_are_consistent():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    row = next(r for r in cost_curve(y, p, 10, 1) if r["threshold"] == 0.5)
    assert (row["caught"], row["missed"], row["false_alarms"], row["cost"]) == (1, 1, 1, 11)


def test_oof_predictions_never_see_their_own_row():
    # a model that memorises would score perfectly in-sample; out-of-fold it cannot on random labels
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 5)))
    y = pd.Series(rng.integers(0, 2, 400))
    oof, cv = oof_predict(LogisticRegression(), X, y, folds=5, seed=0)
    assert 0.3 < cv["roc_auc_mean"] < 0.7


def test_scores_recall():
    s = scores(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.1, 0.8]), 0.5)
    assert s["recall"] == 0.5 and s["tp"] == 1 and s["fp"] == 1
