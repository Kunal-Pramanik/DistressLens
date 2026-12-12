"""Score new companies with the saved v2 model.

    python predict.py companies.csv            # writes companies_scored.csv

The CSV needs the same financial-ratio columns as the training data
(leading spaces in names are fine; a "Bankrupt?" column is ignored if present).
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from bankruptcy.data import load_config


def main(path):
    cfg = load_config()
    bundle = joblib.load(cfg["paths"]["model"])
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    missing = [c for c in bundle["features"] if c not in df.columns]
    if missing:
        sys.exit(f"missing columns: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    score = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    out = df.assign(risk_score=score.round(4), flag_for_review=score >= bundle["threshold"])
    dest = Path(path).with_name(Path(path).stem + "_scored.csv")
    out.to_csv(dest, index=False)
    print(f"scored {len(out)} companies, {int(out.flag_for_review.sum())} flagged "
          f"(threshold {bundle['threshold']}) -> {dest}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
