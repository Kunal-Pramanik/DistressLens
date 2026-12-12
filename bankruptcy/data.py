"""Load and audit the Taiwan bankruptcy dataset (UCI id 572)."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    with open(path or ROOT / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["file"] = str(ROOT / cfg["data"]["file"])
    cfg["paths"] = {k: str(ROOT / v) for k, v in cfg["paths"].items()}
    return cfg


def load(cfg):
    """Return X, y and a data-audit dict.

    Cleaning is deliberately minimal and identical for every row, so it cannot
    leak information from the test set:
      * strip the leading spaces in the original column names
      * drop columns that never vary (Net Income Flag is always 1)
    """
    df = pd.read_csv(cfg["data"]["file"])
    df.columns = df.columns.str.strip()
    target = cfg["data"]["target"].strip()
    y = df.pop(target).astype(int)
    constant = [c for c in df.columns if df[c].nunique() == 1]
    X = df.drop(columns=constant)

    # Several ratio columns mix two scales: most values lie in [0, 1] but some
    # firms carry values around 1e9-1e10. Tree models are unaffected; the linear
    # model gets a rank-based (quantile) transform instead of plain scaling.
    mixed_scale = {c: int((X[c] > 1e6).sum()) for c in X.columns if (X[c] > 1e6).any()}
    audit = {
        "rows": int(len(df)), "features": int(X.shape[1]), "bankrupt": int(y.sum()),
        "bankrupt_pct": round(100 * float(y.mean()), 2), "duplicates": int(df.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()), "dropped_constant": constant,
        "mixed_scale_columns": dict(sorted(mixed_scale.items(), key=lambda kv: -kv[1])),
        "extreme_cells": int(sum(mixed_scale.values())),
    }
    return X, y, audit
