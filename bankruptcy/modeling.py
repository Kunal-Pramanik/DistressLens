"""Model comparison, cost-based threshold and honest evaluation.

Protocol (nothing about the test set influences any choice):
  1. Stratified hold-out split: 80% train, 20% test.
  2. On the training set only, 5-fold stratified cross-validation gives
     out-of-fold (OOF) probabilities for every candidate model.
  3. The model with the best OOF PR-AUC is chosen. PR-AUC is used instead of
     accuracy because only ~3% of firms go bankrupt: a model that always says
     "safe" is already 96.8% accurate.
  4. The decision threshold is chosen on the same OOF probabilities to minimise
     expected cost = missed_bankruptcies x C_miss + false_alarms x C_alarm.
  5. The chosen model is refitted on the full training set and evaluated once
     on the untouched test set. That exact fitted model is the one saved.
"""
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_score, recall_score, roc_auc_score, f1_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer


def candidates(y_train, seed):
    pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        # the original v1 model, kept as the reference point
        "v1_random_forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=2),
        "logistic_regression": make_pipeline(
            QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=seed),
            LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000)),
        "random_forest_balanced": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=3, max_features="sqrt", class_weight="balanced_subsample",
            random_state=seed, n_jobs=2),
        "lightgbm": LGBMClassifier(
            n_estimators=500, learning_rate=0.02, num_leaves=15, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
            scale_pos_weight=pos_weight, random_state=seed, n_jobs=2, verbose=-1),
    }


def oof_predict(model, X, y, folds, seed):
    """Out-of-fold probabilities + per-fold scores (leak-free: each row predicted by a model that never saw it)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    fold_scores = []
    for tr, va in skf.split(X, y):
        m = _clone(model).fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        fold_scores.append((average_precision_score(y.iloc[va], oof[va]), roc_auc_score(y.iloc[va], oof[va])))
    s = np.array(fold_scores)
    return oof, {"pr_auc_mean": s[:, 0].mean(), "pr_auc_std": s[:, 0].std(),
                 "roc_auc_mean": s[:, 1].mean(), "roc_auc_std": s[:, 1].std()}


def _clone(model):
    from sklearn.base import clone
    return clone(model)


def cost_curve(y, p, c_miss, c_alarm, grid=None):
    grid = np.round(np.linspace(0.01, 0.99, 99), 2) if grid is None else grid
    y = np.asarray(y)
    rows = []
    for t in grid:
        pred = p >= t
        fn = int(((~pred) & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        tp = int((pred & (y == 1)).sum())
        rows.append({"threshold": float(t), "missed": fn, "false_alarms": fp, "caught": tp,
                     "cost": fn * c_miss + fp * c_alarm})
    return rows


def best_threshold(y, p, c_miss, c_alarm):
    curve = cost_curve(y, p, c_miss, c_alarm)
    best = min(curve, key=lambda r: (r["cost"], -r["threshold"]))
    return best["threshold"], curve


def scores(y, p, threshold):
    y = np.asarray(y)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(threshold), "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "accuracy": float((pred == y).mean()), "pr_auc": average_precision_score(y, p),
            "roc_auc": roc_auc_score(y, p), "brier": brier_score_loss(y, p),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}
