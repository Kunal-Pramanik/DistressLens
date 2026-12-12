"""Train, evaluate, explain and export Bankruptcy Predictor v2.

    python run.py            # full run: compare models, pick threshold, test, save, export dashboard data
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

from bankruptcy import __version__
from bankruptcy.data import load, load_config
from bankruptcy.explain import global_importance, shap_values, top_reasons
from bankruptcy.modeling import best_threshold, candidates, cost_curve, oof_predict, scores

REFERENCE = "v1_random_forest"


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion (e.g. recall on only 44 bankrupt test firms)."""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def r(x, d=4):
    return {k: (round(v, d) if isinstance(v, float) else v) for k, v in x.items()}


def main():
    t0 = time.time()
    cfg = load_config()
    seed, folds = cfg["data"]["seed"], cfg["cv"]["folds"]
    c_miss, c_alarm = cfg["cost"]["missed_bankruptcy"], cfg["cost"]["false_alarm"]
    X, y, audit = load(cfg)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg["data"]["test_size"], stratify=y, random_state=seed)
    print(f"data: {audit['rows']} firms, {audit['features']} features, {audit['bankrupt']} bankrupt "
          f"({audit['bankrupt_pct']}%); train {len(ytr)}, test {len(yte)} ({int(yte.sum())} bankrupt)")

    # ---- 1-3: cross-validated comparison on the training set only
    results, oofs, fitted = [], {}, {}
    for name, model in candidates(ytr, seed).items():
        oof, cv = oof_predict(model, Xtr, ytr, folds, seed)
        thr, _ = best_threshold(ytr, oof, c_miss, c_alarm)
        fitted[name] = model.fit(Xtr, ytr)
        p = fitted[name].predict_proba(Xte)[:, 1]
        oofs[name] = (oof, p, thr)
        tuned, default = scores(yte, p, thr), scores(yte, p, 0.5)
        results.append({"model": name, **{f"cv_{k}": v for k, v in cv.items()}, "cv_threshold": thr,
                        "test_pr_auc": tuned["pr_auc"], "test_roc_auc": tuned["roc_auc"],
                        "test_recall_at_0.5": default["recall"], "test_recall_at_threshold": tuned["recall"],
                        "test_precision_at_threshold": tuned["precision"],
                        "test_cost_at_0.5": default["fn"] * c_miss + default["fp"] * c_alarm,
                        "test_cost_at_threshold": tuned["fn"] * c_miss + tuned["fp"] * c_alarm})
        print(f"  {name:24s} CV PR-AUC {cv['pr_auc_mean']:.3f} ± {cv['pr_auc_std']:.3f} | "
              f"threshold {thr:.2f} | test recall {tuned['recall']:.3f} (at 0.5: {default['recall']:.3f})")
    comp = pd.DataFrame(results)
    best = comp[comp.model != REFERENCE].sort_values("cv_pr_auc_mean", ascending=False).iloc[0]["model"]
    oof, p_test, thr = oofs[best]
    model = fitted[best]

    # ---- 5: final evaluation of the saved model
    final, at_half = scores(yte, p_test, thr), scores(yte, p_test, 0.5)
    ref_p = oofs[REFERENCE][1]
    ref = scores(yte, ref_p, 0.5)
    pos = int(yte.sum())
    final["recall_ci95"] = wilson(final["tp"], pos)
    ref["recall_ci95"] = wilson(ref["tp"], pos)
    print(f"selected: {best}, threshold {thr:.2f}")
    print(f"  v1 (RF, threshold 0.5): recall {ref['recall']:.3f} {ref['recall_ci95']}, caught {ref['tp']}/{pos}, "
          f"false alarms {ref['fp']}, accuracy {ref['accuracy']:.3f}")
    print(f"  v2 ({best}, threshold {thr:.2f}): recall {final['recall']:.3f} {final['recall_ci95']}, caught "
          f"{final['tp']}/{pos}, false alarms {final['fp']}, precision {final['precision']:.3f}, "
          f"PR-AUC {final['pr_auc']:.3f}")

    # ---- save the exact model that was evaluated
    paths = cfg["paths"]
    for p in ("outputs", "web_data"):
        Path(paths[p]).mkdir(parents=True, exist_ok=True)
    Path(paths["model"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "threshold": thr, "features": list(X.columns)}, paths["model"])
    card = {"version": __version__, "model": best, "threshold": thr, "features": list(X.columns),
            "cost": cfg["cost"], "test": r(final), "reference_v1": r(ref), "data": audit,
            "trained_on": int(len(ytr)), "evaluated_on": int(len(yte))}
    Path(paths["model_card"]).write_text(json.dumps(card, indent=2, default=float))
    comp.round(4).to_csv(Path(paths["outputs"]) / "model_comparison.csv", index=False)

    # ---- explanations on the test set
    sv, base = shap_values(model, Xte)
    imp = global_importance(sv)
    reasons = top_reasons(sv, Xte)

    # ---- dashboard data
    pr = {}
    for name, (_, p, _) in oofs.items():
        prec, rec, _ = precision_recall_curve(yte, p)
        idx = np.unique(np.linspace(0, len(rec) - 1, 120).astype(int))
        pr[name] = {"recall": np.round(rec[idx], 4).tolist(), "precision": np.round(prec[idx], 4).tolist()}
    companies = [{"id": int(i), "p": round(float(pp), 5), "y": int(yy), "reasons": rs}
                 for i, pp, yy, rs in zip(Xte.index, p_test, yte, reasons)]
    web = {
        "meta": {"version": __version__, "model": best, "threshold": thr, "cost": cfg["cost"], "folds": folds,
                 "seed": seed, "train": int(len(ytr)), "test": int(len(yte)), "test_bankrupt": pos},
        "audit": audit, "final": r(final), "final_at_0.5": r(at_half), "reference_v1": r(ref),
        "comparison": [r(row) for row in comp.to_dict(orient="records")],
        "pr_curves": pr,
        "oof_cost_curve": cost_curve(ytr, oof, c_miss, c_alarm),
        "test_predictions": {"p": np.round(p_test, 5).tolist(), "y": yte.astype(int).tolist()},
        "importance": [{"feature": k, "share": round(float(v), 2)} for k, v in imp.items()],
        "companies": companies,
    }
    Path(paths["web_data"], "results.json").write_text(json.dumps(web, separators=(",", ":"), default=float))
    print(f"saved {paths['model']}, model card and web/data/results.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
