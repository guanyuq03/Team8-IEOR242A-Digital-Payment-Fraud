"""Train and compare fraud models (Team 8, IEOR 242A).

Usage: python src/train_models.py --data data/ieee-fraud-detection.zip

Models: two simple baselines, logistic regression, CART, random forest.
Fit on training set, tune on validation set (PR-AUC), report on the test set.
Note: the feature set was revised once after a first full run (see RESULTS_DRAFT.md); that choice was made
on validation PR-AUC, but the test set has therefore been evaluated twice, not once.
Outputs: results/model_*.csv, results/predictions_{validation,test}.csv, figures/07-09_*.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data_utils import FeatureBuilder, load_splits

SEED = 242
ROOT = Path(__file__).resolve().parent.parent


def scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"ROC_AUC": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
            "PR_AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, p)}


def main(data):
    t0 = time.time()
    train, val, test = load_splits(data)
    fb = FeatureBuilder().fit(train)
    ytr, yva, yte = (d["isFraud"].values for d in (train, val, test))
    XL = {k: fb.linear(d) for k, d in (("tr", train), ("va", val), ("te", test))}
    XT = {k: fb.tree(d) for k, d in (("tr", train), ("va", val), ("te", test))}
    print(f"features: linear {XL['tr'].shape[1]}, tree {XT['tr'].shape[1]}  ({time.time()-t0:.0f}s)")
    preds = {"va": {}, "te": {}}
    tuning = []

    # Baseline 1: training-set fraud rate for every transaction.
    rate = ytr.mean()
    for k, d in (("va", val), ("te", test)):
        preds[k]["p_base_rate"] = np.full(len(d), rate)

    # Baseline 2: training-set fraud rate of the transaction's product category x card type.
    key = lambda d: d["ProductCD"].astype(str) + "|" + d["card6"].astype("string").fillna("Missing")
    grp = train.assign(k=key(train)).groupby("k")["isFraud"].agg(["mean", "size"])
    table = grp.loc[grp["size"] >= 200, "mean"]
    for k, d in (("va", val), ("te", test)):
        preds[k]["p_group_rate"] = key(d).map(table).fillna(rate).values

    # Logistic regression: tune the L2 penalty strength C.
    best = None
    for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
        m = LogisticRegression(C=C, max_iter=400).fit(XL["tr"], ytr)
        s = scores(yva, m.predict_proba(XL["va"])[:, 1])
        tuning.append({"model": "Logistic regression", "setting": f"C={C}", **s})
        if best is None or s["PR_AUC"] > best[0]:
            best = (s["PR_AUC"], C, m)
    logreg, logreg_C = best[2], best[1]
    print(f"logreg done ({time.time()-t0:.0f}s)")

    # CART: tune depth and minimum leaf size.
    best = None
    for depth in [4, 8, 12, 16, 20]:
        for leaf in [50, 200, 1000]:
            m = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=SEED).fit(XT["tr"], ytr)
            s = scores(yva, m.predict_proba(XT["va"])[:, 1])
            tuning.append({"model": "CART", "setting": f"max_depth={depth}, min_samples_leaf={leaf}", **s})
            if best is None or s["PR_AUC"] > best[0]:
                best = (s["PR_AUC"], (depth, leaf), m)
    cart, cart_cfg = best[2], best[1]
    print(f"cart done ({time.time()-t0:.0f}s)")

    # Random forest: tune features per split and minimum leaf size (100 trees while tuning).
    rf_kw = dict(max_samples=0.3, n_jobs=-1, random_state=SEED)
    best = None
    for mf in ["sqrt", 0.3]:
        for leaf in [2, 5, 20]:
            m = RandomForestClassifier(n_estimators=100, max_features=mf, min_samples_leaf=leaf, **rf_kw).fit(XT["tr"], ytr)
            s = scores(yva, m.predict_proba(XT["va"])[:, 1])
            tuning.append({"model": "Random forest", "setting": f"max_features={mf}, min_samples_leaf={leaf}", **s})
            print("  rf", mf, leaf, round(s["PR_AUC"], 4), f"({time.time()-t0:.0f}s)")
            if best is None or s["PR_AUC"] > best[0]:
                best = (s["PR_AUC"], (mf, leaf))
    rf_cfg = best[1]
    rf = RandomForestClassifier(n_estimators=300, max_features=rf_cfg[0], min_samples_leaf=rf_cfg[1], **rf_kw).fit(XT["tr"], ytr)
    print(f"rf done ({time.time()-t0:.0f}s)")

    for k in ("va", "te"):
        preds[k]["p_logreg"] = logreg.predict_proba(XL[k])[:, 1]
        preds[k]["p_cart"] = cart.predict_proba(XT[k])[:, 1]
        preds[k]["p_rf"] = rf.predict_proba(XT[k])[:, 1]

    names = {"p_base_rate": "Baseline: overall fraud rate", "p_group_rate": "Baseline: product x card-type rate",
             "p_logreg": "Logistic regression", "p_cart": "CART", "p_rf": "Random forest"}
    rows = []
    for col, name in names.items():
        for k, y, lab in (("va", yva, "validation"), ("te", yte, "test")):
            rows.append({"model": name, "split": lab, **scores(y, preds[k][col])})
    res = ROOT / "results"; fig = ROOT / "figures"
    pd.DataFrame(rows).round(4).to_csv(res / "model_comparison.csv", index=False)
    pd.DataFrame(tuning).round(4).to_csv(res / "model_tuning.csv", index=False)
    json.dump({"seed": SEED, "logreg_C": logreg_C, "cart": {"max_depth": cart_cfg[0], "min_samples_leaf": cart_cfg[1], "leaves": int(cart.get_n_leaves())},
               "rf": {"n_estimators": 300, "max_features": rf_cfg[0], "min_samples_leaf": rf_cfg[1], "max_samples": 0.3},
               "n_features_linear": XL["tr"].shape[1], "n_features_tree": XT["tr"].shape[1]},
              open(res / "model_settings.json", "w"), indent=2)
    for k, d, lab in (("va", val, "validation"), ("te", test, "test")):
        out = d[["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD", "card4", "card6"]].copy()
        for col in names:
            out[col] = np.round(preds[k][col], 6)
        out.to_csv(res / f"predictions_{lab}.csv", index=False)

    imp = pd.Series(rf.feature_importances_, index=XT["tr"].columns).sort_values(ascending=False)
    imp.head(20).round(4).to_csv(res / "rf_feature_importance.csv", header=["importance"])
    coef = pd.Series(logreg.coef_[0], index=XL["tr"].columns)
    coef.reindex(coef.abs().sort_values(ascending=False).index).head(20).round(3).to_csv(res / "logreg_top_coefficients.csv", header=["coefficient"])

    # Figures: ROC / PR curves, calibration, feature importance (test set).
    main_models = ["p_group_rate", "p_logreg", "p_cart", "p_rf"]
    f, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for col in main_models:
        fpr, tpr, _ = roc_curve(yte, preds["te"][col]); pr, rc, _ = precision_recall_curve(yte, preds["te"][col])
        ax[0].plot(fpr, tpr, label=f"{names[col]} ({roc_auc_score(yte, preds['te'][col]):.3f})")
        ax[1].plot(rc, pr, label=f"{names[col]} ({average_precision_score(yte, preds['te'][col]):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax[1].axhline(yte.mean(), color="k", ls="--", lw=0.8); ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
    ax[0].legend(fontsize=8); ax[1].legend(fontsize=8); f.tight_layout(); f.savefig(fig / "07_roc_pr_curves.png", dpi=200); plt.close(f)

    f, ax = plt.subplots(figsize=(5.5, 5))
    for col in ["p_logreg", "p_cart", "p_rf"]:
        p = preds["te"][col]; bins = pd.qcut(p, 15, duplicates="drop")
        g = pd.DataFrame({"p": p, "y": yte}).groupby(bins, observed=True).mean()
        ax.plot(g["p"], g["y"], marker="o", ms=3, label=names[col])
    ax.plot([1e-3, 1], [1e-3, 1], "k--", lw=0.8); ax.set(xscale="log", yscale="log", xlabel="Mean predicted fraud probability", ylabel="Observed fraud rate", title="Calibration (test set, log scale)")
    ax.legend(fontsize=8); f.tight_layout(); f.savefig(fig / "08_calibration.png", dpi=200); plt.close(f)

    f, ax = plt.subplots(figsize=(6.5, 5)); imp.head(15)[::-1].plot.barh(ax=ax, color="steelblue")
    ax.set(xlabel="Impurity-based importance", title="Random forest: top 15 features"); f.tight_layout(); f.savefig(fig / "09_rf_feature_importance.png", dpi=200); plt.close(f)
    print(pd.DataFrame(rows).round(4).to_string()); print(f"total {time.time()-t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/ieee-fraud-detection.zip")
    main(ap.parse_args().data)
