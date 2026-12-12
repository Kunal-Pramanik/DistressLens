"""Per-company explanations (SHAP values).

For LightGBM, `predict(..., pred_contrib=True)` returns exact TreeSHAP values in
log-odds units: for every company, how much each financial ratio pushed its
bankruptcy score up or down from the average company. They add up exactly to
the model's raw score for that company.
"""
import numpy as np
import pandas as pd


def shap_values(model, X):
    booster = model.booster_ if hasattr(model, "booster_") else None
    if booster is None:
        raise TypeError("explanations are implemented for the LightGBM model")
    contrib = booster.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index), contrib[:, -1]


def global_importance(shap_df, top=15):
    imp = shap_df.abs().mean().sort_values(ascending=False)
    return (100 * imp / imp.sum()).head(top)


def top_reasons(shap_df, X, k=6):
    """For each company, the k ratios with the largest absolute contribution."""
    vals, cols = shap_df.to_numpy(), np.array(shap_df.columns)
    order = np.argsort(-np.abs(vals), axis=1)[:, :k]
    out = []
    for i, idx in enumerate(order):
        out.append([{"feature": cols[j], "value": float(X.iat[i, j]), "contribution": float(vals[i, j])} for j in idx])
    return out
