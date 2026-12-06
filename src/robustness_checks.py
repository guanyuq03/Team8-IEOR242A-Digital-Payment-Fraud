"""Robustness checks for the decision analysis (Team 8, IEOR 242A).

Usage: python src/robustness_checks.py        (after src/decision_analysis.py)

1. Bootstrap 95% intervals for the cost savings (paired resampling of test transactions).
2. Where the saving comes from (verified vs. blocked transactions).
3. Wrong assumptions: decide with the base parameters, score under different "true" parameters.
4. Who bears the friction: verification / block rates for legitimate customers by segment.
5. Stability over time: weekly cost on the test set.
6. Calibration of the random forest on the test set, and an isotonic-recalibration check.
Outputs: results/robust_*.csv, figures/14_weekly_stability.png, figures/15_segment_impact.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).parent))
from decision_analysis import BASE, RANGES, RES, FIG, expected_costs, model_policy, policy_actions, score

SEED, N_BOOT = 242, 2000


def main():
    val = pd.read_csv(RES / "predictions_validation.csv"); test = pd.read_csv(RES / "predictions_test.csv")
    y, A, p = test["isFraud"].values, test["TransactionAmt"].values, test["p_rf"].values
    n = len(y); realized = expected_costs(y.astype(float), A, **BASE)
    pol = {k: a for k, (a, _) in policy_actions(val, test, BASE).items()}
    cost = {k: realized[np.arange(n), a] for k, a in pol.items()}
    RF, LRP = "Cost-aware policy: Random forest", "Cost-aware policy: Logistic regression"

    # 1) Paired bootstrap.
    rng = np.random.default_rng(SEED)
    # Resample in batches to avoid allocating the full (N_BOOT, n) index matrix.
    # This is particularly important for laptops with limited memory.
    batch_size = 50
    chunks = {k: [] for k in cost}
    for start in range(0, N_BOOT, batch_size):
        b = min(batch_size, N_BOOT - start)
        idx = rng.integers(0, n, size=(b, n))
        for k, c in cost.items():
            chunks[k].append(c[idx].sum(axis=1))
    tot = {k: np.concatenate(parts) for k, parts in chunks.items()}
    rows = []
    for other in ["Approve everything", "Block when p > 0.5", "Block when p > t (tuned)", "Verify when p > t (tuned)", LRP,
                  "Cost-aware policy: CART"]:
        sv = 100 * (1 - tot[RF] / tot[other])
        rows.append({"random_forest_policy_vs": other, "saving_pct": 100 * (1 - cost[RF].sum() / cost[other].sum()),
                     "ci_low": np.percentile(sv, 2.5), "ci_high": np.percentile(sv, 97.5), "share_of_resamples_rf_cheaper": (sv > 0).mean()})
    boot = pd.DataFrame(rows); boot.round(3).to_csv(RES / "robust_bootstrap_ci.csv", index=False)
    print(boot.round(2).to_string(), "\n")

    # 2) Decomposition of the saving vs. approve-everything by the action taken.
    a = pol[RF]; diff = cost["Approve everything"] - cost[RF]
    dec = pd.DataFrame([{"action": nm, "transactions": int((a == i).sum()), "share_pct": 100 * (a == i).mean(),
                         "frauds": int(y[a == i].sum()), "legitimate": int((1 - y[a == i]).sum()),
                         "saving_usd": diff[a == i].sum(), "share_of_saving_pct": 100 * diff[a == i].sum() / diff.sum()}
                        for i, nm in enumerate(["approve", "verify", "block"])])
    dec.round(2).to_csv(RES / "robust_saving_by_action.csv", index=False); print(dec.round(1).to_string(), "\n")

    # 3) Misspecified assumptions: policy built with BASE, scored under a different truth.
    rows = []
    for name, (lo, hi) in RANGES.items():
        for v in (lo, hi):
            true = {**BASE, name: float(v)}
            c_true = expected_costs(y.astype(float), A, **true)
            used = c_true[np.arange(n), pol[RF]].mean()
            oracle = c_true[np.arange(n), model_policy(p, A, true)].mean()
            tv = policy_actions(val, test, true, {})          # baselines re-tuned for the true parameters
            rule = c_true[np.arange(n), tv["Verify when p > t (tuned)"][0]].mean()
            rows.append({"parameter": name, "assumed": BASE[name], "true": v, "approve_all": c_true[:, 0].mean(),
                         "policy_built_on_wrong_assumption": used, "policy_built_on_true_value": oracle,
                         "extra_cost_from_wrong_assumption_pct": 100 * (used / oracle - 1),
                         "saving_vs_approve_all_pct": 100 * (1 - used / c_true[:, 0].mean()),
                         "verify_rule_tuned_on_true_value": rule})
    mis = pd.DataFrame(rows); mis.round(3).to_csv(RES / "robust_wrong_assumptions.csv", index=False); print(mis.round(2).to_string(), "\n")

    # 4) Segment impact on legitimate customers.
    test = test.assign(action=a, amount_band=pd.cut(A, [0, 25, 50, 100, 200, 500, np.inf], labels=["<$25", "$25-50", "$50-100", "$100-200", "$200-500", ">$500"]))
    rows = []
    for col in ["ProductCD", "card6", "card4", "amount_band"]:
        for lvl, g in test.groupby(col, observed=True):
            if len(g) < 200:
                continue
            leg = g[g["isFraud"] == 0]; fr = g[g["isFraud"] == 1]
            rows.append({"segment_type": col, "segment": lvl, "transactions": len(g), "fraud_rate_pct": 100 * g["isFraud"].mean(),
                         "mean_predicted_pct": 100 * g["p_rf"].mean(),
                         "legit_verified_pct": 100 * (leg["action"] == 1).mean(), "legit_blocked_pct": 100 * (leg["action"] == 2).mean(),
                         "fraud_verified_or_blocked_pct": 100 * (fr["action"] > 0).mean() if len(fr) else np.nan,
                         "legit_verified_per_fraud_caught": (leg["action"] > 0).sum() / max((fr["action"] > 0).sum(), 1)})
    seg = pd.DataFrame(rows); seg.round(2).to_csv(RES / "robust_segment_impact.csv", index=False); print(seg.round(1).to_string(), "\n")
    leg = y == 0
    print(f"legit verified {(leg & (a == 1)).sum():,} of {leg.sum():,}; expected lost sales among them (d) {BASE['d'] * (leg & (a == 1)).sum():,.0f};"
          f" legit blocked {(leg & (a == 2)).sum()}; frauds: approved {(~leg & (a == 0)).sum()}, verified {(~leg & (a == 1)).sum()}, blocked {(~leg & (a == 2)).sum()}\n")

    f, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, col, ttl in ((axes[0], "ProductCD", "Product category"), (axes[1], "amount_band", "Transaction amount")):
        g = seg[seg["segment_type"] == col]; x = np.arange(len(g))
        ax.bar(x - 0.2, g["legit_verified_pct"] + g["legit_blocked_pct"], 0.4, color="#f1c40f", label="Legitimate customers verified or blocked (%)")
        ax.bar(x + 0.2, g["fraud_rate_pct"], 0.4, color="#c44e52", label="Fraud rate (%)")
        ax.set_xticks(x, g["segment"].astype(str)); ax.set(title=ttl, ylabel="%")
    axes[0].legend(fontsize=8); f.suptitle("Who bears the friction? Cost-aware random-forest policy, test set")
    f.tight_layout(); f.savefig(FIG / "15_segment_impact.png", dpi=200); plt.close(f)

    # 5) Weekly stability.
    wk = ((test["TransactionDT"] - test["TransactionDT"].min()) // (7 * 86400)).values
    rows = []
    for w in np.unique(wk):
        m = wk == w
        rows.append({"week": int(w) + 1, "transactions": int(m.sum()), "fraud_rate_pct": 100 * y[m].mean(),
                     **{k: cost[k][m].mean() for k in ["Approve everything", "Block when p > 0.5", "Verify when p > t (tuned)", LRP, RF]}})
    wkd = pd.DataFrame(rows)
    wkd["rf_saving_vs_approve_all_pct"] = 100 * (1 - wkd[RF] / wkd["Approve everything"])
    wkd["rf_saving_vs_verify_rule_pct"] = 100 * (1 - wkd[RF] / wkd["Verify when p > t (tuned)"])
    wkd.round(3).to_csv(RES / "robust_weekly.csv", index=False); print(wkd.round(2).to_string(), "\n")
    f, ax = plt.subplots(figsize=(7, 4))
    for k, c, ls in (("Approve everything", "gray", "--"), ("Block when p > 0.5", "#4c72b0", "-"), ("Verify when p > t (tuned)", "#55a868", "-"),
                     (LRP, "#dd8452", "-"), (RF, "#c44e52", "-")):
        ax.plot(wkd["week"], wkd[k], ls, color=c, marker="o", ms=3, lw=2 if k == RF else 1.2, label=k.replace("Cost-aware policy: ", "Cost-aware: "))
    ax.set(xlabel="Week of the test period (week 5 is partial)", ylabel="Cost per transaction ($)", title="Weekly cost on the test set"); ax.set_ylim(0); ax.set_xticks(wkd["week"]); ax.legend(fontsize=7)
    f.tight_layout(); f.savefig(FIG / "14_weekly_stability.png", dpi=200); plt.close(f)

    # 6) Calibration near the decision threshold, and isotonic recalibration fitted on validation.
    bins = [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.10, 0.20, 0.50, 1.0]
    cal = test.assign(bin=pd.cut(p, bins, include_lowest=True)).groupby("bin", observed=True).agg(
        transactions=("isFraud", "size"), mean_predicted=("p_rf", "mean"), observed_rate=("isFraud", "mean")).reset_index()
    cal["bin"] = cal["bin"].astype(str); cal.round(4).to_csv(RES / "robust_calibration_rf.csv", index=False); print(cal.round(4).to_string())
    iso = IsotonicRegression(out_of_bounds="clip").fit(val["p_rf"].values, val["isFraud"].values)
    c_iso = realized[np.arange(n), model_policy(iso.predict(p), A, BASE)].mean()
    print(f"\napprove/verify break-even p for large A: {BASE['d']*BASE['m']/(BASE['s']+BASE['d']*BASE['m']):.3f}")
    print(f"RF policy cost/txn: raw {cost[RF].mean():.3f}; isotonic-recalibrated on validation {c_iso:.3f}")
    pd.DataFrame([{"probabilities": "raw random forest", "cost_per_txn": cost[RF].mean()},
                  {"probabilities": "isotonic recalibration fitted on validation", "cost_per_txn": c_iso}]).round(4).to_csv(RES / "robust_recalibration.csv", index=False)


if __name__ == "__main__":
    main()
