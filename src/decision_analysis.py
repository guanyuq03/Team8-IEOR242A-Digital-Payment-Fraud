"""Cost-aware approve / verify / block decision analysis (Team 8, IEOR 242A).

Usage: python src/decision_analysis.py            (after src/train_models.py)

For a transaction with fraud probability p and amount A, the expected cost of each action is
    approve: p*A
    verify : p*(1-s)*A + (1-p)*d*m*A + c
    block  : (1-p)*(m*A + L)
s = share of frauds stopped by verification, d = share of legitimate customers who abandon,
m = profit margin, c = cost per verification, L = relationship cost of a wrongly blocked customer.
The policy picks the cheapest action. Policies are scored on held-out transactions with the
observed fraud labels (replace p by the label y in the formulas above). Verification outcomes are
not observed in the data, so the verify cost of a scored transaction is an expected value.
All cost parameters are ASSUMPTIONS; the sensitivity analysis varies them.

Comparison policies, in three groups:
  no model        : approve everything; verify when amount > T
  one-threshold   : block when p > 0.5; verify when p > t; block when p > t   (random-forest p)
  cost-aware      : cheapest of the three actions for each transaction (one per model)
T and t are tuned on the validation set for the cost parameters in use, never on the test set.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
BASE = dict(s=0.75, d=0.15, m=0.30, c=0.06, L=20.0)   # sources: results/cost_assumptions.csv
RANGES = dict(s=(0.45, 0.95), d=(0.05, 0.30), m=(0.07, 0.60), c=(0.01, 0.50), L=(0.0, 60.0))
MODELS = {"p_group_rate": "Baseline rates (product x card type)", "p_logreg": "Logistic regression",
          "p_cart": "CART", "p_rf": "Random forest"}
ACTIONS = ["approve", "verify", "block"]


def expected_costs(p, A, s, d, m, c, L):
    """Columns: approve, verify, block. Pass p = predicted probability (to decide) or p = label (to score)."""
    return np.column_stack([p * A, p * (1 - s) * A + (1 - p) * d * m * A + c, (1 - p) * (m * A + L)])


def model_policy(p, A, prm):
    return expected_costs(p, A, **prm).argmin(axis=1)


def score(actions, y, A, prm):
    realized = expected_costs(y.astype(float), A, **prm)
    cost = realized[np.arange(len(y)), actions]
    fraud = y == 1
    return {"total_cost": cost.sum(), "cost_per_txn": cost.mean(),
            "pct_approve": 100 * (actions == 0).mean(), "pct_verify": 100 * (actions == 1).mean(),
            "pct_block": 100 * (actions == 2).mean(),
            "fraud_dollars_approved_pct": 100 * A[fraud & (actions == 0)].sum() / A[fraud].sum(),
            "legit_blocked_pct": 100 * ((actions == 2) & ~fraud).sum() / (~fraud).sum(),
            "legit_verified_pct": 100 * ((actions == 1) & ~fraud).sum() / (~fraud).sum()}


def best_amount_threshold(y, A, prm):
    """Baseline 'verify every transaction above $T': choose T on the validation set."""
    grid = np.unique(np.quantile(A, np.linspace(0, 1, 201)))
    costs = [score((A > T).astype(int), y, A, prm)["total_cost"] for T in grid]
    return float(grid[int(np.argmin(costs))])


def best_probability_threshold(p, y, A, prm, action):
    """Baseline 'take `action` (1 = verify, 2 = block) when p > t, else approve': choose t on the validation set.
    Exact search: sort by p and take the cut-off with the lowest total cost. Returns 1.0 if never acting is best."""
    realized = expected_costs(y.astype(float), A, **prm)
    order = np.argsort(-p, kind="stable")
    gain = np.cumsum((realized[:, action] - realized[:, 0])[order])   # cost change from acting on the top-k
    k = int(np.argmin(gain))
    if gain[k] >= 0:
        return 1.0
    ps = p[order]
    return float((ps[k] + ps[k + 1]) / 2) if k + 1 < len(ps) else 0.0


NO_MODEL = ["Approve everything", "Verify when amount > T"]
ONE_THRESHOLD = ["Block when p > 0.5", "Block when p > t (tuned)", "Verify when p > t (tuned)"]
SIMPLE = NO_MODEL + ONE_THRESHOLD


def policy_actions(val, test, prm, model_cols=MODELS):
    """Dict: policy name -> (actions on the test set, tuned threshold or NaN)."""
    yv, Av, pv = val["isFraud"].values, val["TransactionAmt"].values, val["p_rf"].values
    A, p = test["TransactionAmt"].values, test["p_rf"].values
    T = best_amount_threshold(yv, Av, prm)
    tb = best_probability_threshold(pv, yv, Av, prm, 2)
    tv = best_probability_threshold(pv, yv, Av, prm, 1)
    out = {"Approve everything": (np.zeros(len(A), int), np.nan),
           "Verify when amount > T": ((A > T).astype(int), T),
           "Block when p > 0.5": (np.where(p > 0.5, 2, 0), 0.5),
           "Block when p > t (tuned)": (np.where(p > tb, 2, 0), tb),
           "Verify when p > t (tuned)": (np.where(p > tv, 1, 0), tv)}
    for col, name in model_cols.items():
        out[f"Cost-aware policy: {name}"] = (model_policy(test[col].values, A, prm), np.nan)
    return out


def all_policies(val, test, prm, model_cols=MODELS):
    y, A = test["isFraud"].values, test["TransactionAmt"].values
    return pd.DataFrame({k: {**score(a, y, A, prm), "threshold": t}
                         for k, (a, t) in policy_actions(val, test, prm, model_cols).items()}).T


def main():
    val = pd.read_csv(RES / "predictions_validation.csv"); test = pd.read_csv(RES / "predictions_test.csv")
    y, A = test["isFraud"].values, test["TransactionAmt"].values

    # 1) Policy comparison under the base assumptions.
    base = all_policies(val, test, BASE)
    ref = base.loc["Approve everything", "total_cost"]
    base["saving_vs_approve_all_pct"] = 100 * (1 - base["total_cost"] / ref)
    base.insert(0, "group", ["no model"] * 2 + ["one threshold (uses RF p)"] * 3 + ["cost-aware"] * len(MODELS))
    base.round(3).to_csv(RES / "decision_policy_comparison.csv")
    print(base.round(2).to_string())

    # 2) Does a better-calibrated / better-ranked model change the decisions? Agreement between models.
    acts = {c: model_policy(test[c].values, A, BASE) for c in MODELS}
    agree = pd.DataFrame({MODELS[a]: {MODELS[b]: 100 * (acts[a] == acts[b]).mean() for b in MODELS} for a in MODELS})
    agree.round(1).to_csv(RES / "decision_model_agreement.csv")

    # 3) One-at-a-time sensitivity: random-forest policy vs. approve-everything (no model)
    #    and vs. the best one-threshold rule (which also uses the random-forest probability).
    simple = SIMPLE
    rows = []
    for name, (lo, hi) in RANGES.items():
        for v in np.linspace(lo, hi, 9):
            prm = {**BASE, name: float(v)}
            t = all_policies(val, test, prm, {"p_rf": MODELS["p_rf"], "p_logreg": MODELS["p_logreg"]})
            rf = t.loc["Cost-aware policy: Random forest"]; bs = t.loc[simple, "total_cost"]
            rows.append({"parameter": name, "value": v, "rf_cost_per_txn": rf["cost_per_txn"],
                         "logreg_cost_per_txn": t.loc["Cost-aware policy: Logistic regression", "cost_per_txn"],
                         "best_simple_policy": bs.idxmin(), "best_simple_cost_per_txn": bs.min() / len(y),
                         "approve_all_cost_per_txn": t.loc["Approve everything", "cost_per_txn"],
                         "rf_saving_vs_approve_all_pct": 100 * (1 - rf["cost_per_txn"] / t.loc["Approve everything", "cost_per_txn"]),
                         "rf_saving_vs_best_simple_pct": 100 * (1 - rf["total_cost"] / bs.min()),
                         "pct_approve": rf["pct_approve"], "pct_verify": rf["pct_verify"], "pct_block": rf["pct_block"]})
    sens = pd.DataFrame(rows); sens.round(4).to_csv(RES / "decision_sensitivity_one_way.csv", index=False)

    # 4) Two-way sensitivity over customer abandonment d and relationship cost L.
    ds, Ls = np.linspace(*RANGES["d"], 6), np.linspace(*RANGES["L"], 7)
    grid = []
    for d in ds:
        for L in Ls:
            prm = {**BASE, "d": float(d), "L": float(L)}
            t = all_policies(val, test, prm, {"p_rf": MODELS["p_rf"]})
            rf = t.loc["Cost-aware policy: Random forest"]; bs = t.loc[simple, "total_cost"]
            grid.append({"d": d, "L": L, "rf_saving_vs_approve_all_pct": 100 * (1 - rf["total_cost"] / t.loc["Approve everything", "total_cost"]),
                         "rf_saving_vs_best_simple_pct": 100 * (1 - rf["total_cost"] / bs.min()),
                         "best_simple_policy": bs.idxmin(), "pct_verify": rf["pct_verify"], "pct_block": rf["pct_block"]})
    grid = pd.DataFrame(grid); grid.round(4).to_csv(RES / "decision_sensitivity_d_L.csv", index=False)

    # ---- Figures ----
    f, ax = plt.subplots(figsize=(8.5, 4.6))
    b = base["cost_per_txn"].astype(float)[::-1]
    pal = {"no model": "#8c8c8c", "one threshold (uses RF p)": "#4c72b0", "cost-aware": "#c44e52"}
    colors = [pal[g] for g in base["group"][::-1]]
    names = {"Verify when amount > T": f"Verify when amount > ${base.loc['Verify when amount > T', 'threshold']:,.0f}",
             "Block when p > t (tuned)": f"Block when p > {base.loc['Block when p > t (tuned)', 'threshold']:.2f} (tuned)",
             "Verify when p > t (tuned)": f"Verify when p > {base.loc['Verify when p > t (tuned)', 'threshold']:.2f} (tuned)"}
    ax.barh([names.get(i, i).replace("Cost-aware policy: ", "Cost-aware: ") for i in b.index], b.values, color=colors)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in pal.values()],
              labels=["No model", "One threshold on random-forest p", "Cost-aware (approve / verify / block)"], fontsize=7, loc="lower right")
    for i, v in enumerate(b.values):
        ax.text(v, i, f" ${v:.2f}", va="center", fontsize=8)
    ax.set(xlabel="Average cost per transaction ($), test set", title="Policy comparison under base assumptions"); ax.set_xlim(0, b.max() * 1.55)
    f.tight_layout(); f.savefig(FIG / "10_policy_comparison.png", dpi=200); plt.close(f)

    # Decision regions in the (amount, probability) plane.
    pg, ag = np.meshgrid(np.logspace(-3, 0, 300), np.logspace(0, np.log10(5000), 300))
    reg = model_policy(pg.ravel(), ag.ravel(), BASE).reshape(pg.shape)
    f, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.pcolormesh(ag, pg, reg, cmap=ListedColormap(["#55a868", "#f1c40f", "#c44e52"]), vmin=0, vmax=2, shading="auto")
    samp = test.sample(4000, random_state=0)
    ax.scatter(samp["TransactionAmt"], samp["p_rf"].clip(1e-3), s=3, c="k", alpha=0.25)
    ax.set(xscale="log", yscale="log", xlabel="Transaction amount A ($)", ylabel="Fraud probability p", title="Cheapest action (green = approve, yellow = verify, red = block)")
    f.tight_layout(); f.savefig(FIG / "11_decision_regions.png", dpi=200); plt.close(f)

    labels = dict(s="s: share of frauds stopped by verification", d="d: share of legitimate customers who abandon",
                  m="m: profit margin", c="c: cost per verification ($)", L="L: relationship cost of a wrong block ($)")
    f, axes = plt.subplots(2, 3, figsize=(13, 7)); axes = axes.ravel()
    for i, name in enumerate(RANGES):
        g = sens[sens["parameter"] == name]; ax = axes[i]
        ax.plot(g["value"], g["approve_all_cost_per_txn"], "--", color="gray", label="Approve everything")
        ax.plot(g["value"], g["best_simple_cost_per_txn"], color="#4c72b0", label="Best one-threshold rule (uses RF p)")
        ax.plot(g["value"], g["logreg_cost_per_txn"], color="#dd8452", label="Cost-aware: logistic regression")
        ax.plot(g["value"], g["rf_cost_per_txn"], color="#c44e52", lw=2, label="Cost-aware: random forest")
        ax.axvline(BASE[name], color="k", lw=0.6, ls=":"); ax.set(xlabel=labels[name], ylabel="Cost per transaction ($)"); ax.set_ylim(0)
    axes[0].legend(fontsize=8); axes[5].axis("off")
    f.suptitle("One-way sensitivity (dotted line = base assumption)"); f.tight_layout(); f.savefig(FIG / "12_sensitivity_one_way.png", dpi=200); plt.close(f)

    f, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    for ax, col, title, cmap in ((axes[0], "rf_saving_vs_approve_all_pct", "Saving of cost-aware RF policy vs. approving everything (%)", "Greens"),
                                 (axes[1], "rf_saving_vs_best_simple_pct", "Saving vs. best one-threshold rule on RF p (%)", "RdYlGn"),
                                 (axes[2], "pct_verify", "Share of transactions sent to verification (%)", "YlOrBr")):
        piv = grid.pivot(index="L", columns="d", values=col)
        im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap=cmap)
        ax.set_xticks(range(len(ds)), [f"{v:.2f}" for v in ds]); ax.set_yticks(range(len(Ls)), [f"{v:.0f}" for v in Ls])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
        ax.set(xlabel="d: customer abandonment rate", ylabel="L: cost of a wrong block ($)"); ax.set_title(title, fontsize=10); f.colorbar(im, ax=ax)
    f.tight_layout(); f.savefig(FIG / "13_sensitivity_d_L.png", dpi=200); plt.close(f)

    fr = A[y == 1]; top = np.sort(fr)[::-1][: len(fr) // 10].sum() / fr.sum()
    print(f"\ntop 10% of test frauds by amount = {100*top:.1f}% of fraud dollars; test fraud dollars ${fr.sum():,.0f}; total dollars ${A.sum():,.0f}")
    print(agree.round(1).to_string())
    print(sens.groupby("parameter")[["rf_saving_vs_best_simple_pct", "rf_saving_vs_approve_all_pct"]].agg(["min", "max"]).round(1))
    print(grid[["rf_saving_vs_best_simple_pct", "rf_saving_vs_approve_all_pct"]].agg(["min", "max"]).round(1))
    print(grid.pivot(index="L", columns="d", values="rf_saving_vs_best_simple_pct").round(1).to_string())
    print(sens.groupby("parameter")["best_simple_policy"].agg(lambda s: s.value_counts().to_dict()))


if __name__ == "__main__":
    main()
