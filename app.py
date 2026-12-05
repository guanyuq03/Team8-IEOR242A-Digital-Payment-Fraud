"""Payment Risk Decision Lab: interactive prototype (Team 8, IEOR 242A).

Run:  streamlit run app.py
Needs results/predictions_validation.csv and results/predictions_test.csv (written by src/train_models.py).
The app trains nothing. It reuses the saved model probabilities and recomputes decisions and costs
for the cost assumptions chosen in the sidebar.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from decision_analysis import BASE, MODELS, RANGES, all_policies, expected_costs, model_policy  # noqa: E402

RES = ROOT / "results"
ACTIONS = ["Approve", "Verify", "Block"]
COLORS = ["#55a868", "#f1c40f", "#c44e52"]
MODEL_COLS = {v: k for k, v in MODELS.items()}
RF = "Cost-aware policy: Random forest"

st.set_page_config(page_title="Payment Risk Decision Lab", layout="wide")


@st.cache_data
def load():
    return pd.read_csv(RES / "predictions_validation.csv"), pd.read_csv(RES / "predictions_test.csv")


@st.cache_data
def policies(prm_items):
    val, test = load()
    return all_policies(val, test, dict(prm_items)).astype(float)


@st.cache_data
def grid_d_L(prm_items, col):
    val, test = load()
    prm = dict(prm_items)
    ds, Ls = np.linspace(*RANGES["d"], 6), np.linspace(*RANGES["L"], 7)
    y, A, p = test["isFraud"].values, test["TransactionAmt"].values, test[col].values
    out = np.zeros((len(Ls), len(ds))); ver = np.zeros_like(out)
    for i, L in enumerate(Ls):
        for j, d in enumerate(ds):
            q = {**prm, "d": float(d), "L": float(L)}
            real = expected_costs(y.astype(float), A, **q)
            a = model_policy(p, A, q)
            out[i, j] = 100 * (1 - real[np.arange(len(y)), a].sum() / real[:, 0].sum()); ver[i, j] = 100 * (a == 1).mean()
    return ds, Ls, out, ver


val, test = load()

# ---------------- Sidebar: assumptions ----------------
st.sidebar.title("Cost assumptions")
st.sidebar.caption("These are assumptions, not measurements. Defaults and ranges come from public sources (see the Assumptions tab).")
if st.sidebar.button("Reset to base values"):
    for k, v in BASE.items():
        st.session_state[k] = float(v)
prm = {
    "s": st.sidebar.slider("s: share of frauds stopped by verification", 0.0, 1.0, BASE["s"], 0.05, key="s"),
    "d": st.sidebar.slider("d: share of legitimate customers who abandon when verified", 0.0, 0.5, BASE["d"], 0.01, key="d"),
    "m": st.sidebar.slider("m: profit margin on a sale", 0.0, 1.0, BASE["m"], 0.01, key="m"),
    "c": st.sidebar.slider("c: cost of one verification ($)", 0.0, 1.0, BASE["c"], 0.01, key="c"),
    "L": st.sidebar.slider("L: future profit lost after a wrong block ($)", 0.0, 100.0, BASE["L"], 1.0, key="L"),
}
model_name = st.sidebar.selectbox("Probability model", list(MODEL_COLS), index=list(MODEL_COLS).index("Random forest"))
pcol = MODEL_COLS[model_name]
key = tuple(sorted(prm.items()))

st.title("Payment Risk Decision Lab")
st.caption("Approve, verify, or block? Each transaction gets the action with the lowest expected cost, given its fraud probability, "
           "its amount, and the cost assumptions on the left. Evaluated on 88,581 held-out transactions (the last 31 days of the data).")

t1, t2, t3, t4, t5 = st.tabs(["One transaction", "Portfolio", "Sensitivity", "Who is affected", "Assumptions and limits"])

# ---------------- Tab 1: one transaction ----------------
with t1:
    left, right = st.columns([1, 2])
    with left:
        mode = st.radio("Transaction", ["Enter values", "Pick a held-out transaction"], horizontal=True)
        if mode == "Enter values":
            p = st.slider("Fraud probability p", 0.0, 1.0, 0.08, 0.005, format="%.3f")
            A = st.number_input("Amount A ($)", 0.5, 10000.0, 120.0, 10.0)
            truth = None
        else:
            kind = st.selectbox("Sample from", ["Any transaction", "Actual frauds", "Model score above 10%", "Amount above $500"])
            pool = {"Any transaction": test, "Actual frauds": test[test["isFraud"] == 1], "Model score above 10%": test[test[pcol] > 0.10],
                    "Amount above $500": test[test["TransactionAmt"] > 500]}[kind]
            n = st.number_input("Sample number", 1, 500, 1)
            row = pool.sample(500, random_state=242).iloc[int(n) - 1]
            p, A, truth = float(row[pcol]), float(row["TransactionAmt"]), int(row["isFraud"])
            st.write(f"Transaction {int(row['TransactionID'])}: product {row['ProductCD']}, {row['card4']} {row['card6']}")
            st.write(f"Amount ${A:,.2f}; {model_name} probability {p:.1%}")
    costs = expected_costs(np.array([p]), np.array([A]), **prm)[0]
    best = int(costs.argmin())
    with right:
        st.subheader(f"Recommended action: {ACTIONS[best]}")
        cols = st.columns(3)
        for i, cname in enumerate(ACTIONS):
            cols[i].metric(f"{cname}: expected cost", f"${costs[i]:,.2f}", "lowest" if i == best else f"+${costs[i] - costs[best]:,.2f}",
                           delta_color="off" if i == best else "inverse")
        st.markdown(
            f"- **Approve** risks losing the amount if it is fraud: {p:.1%} x \\${A:,.2f} = \\${p * A:,.2f}\n"
            f"- **Verify** lets {1 - prm['s']:.0%} of frauds through (\\${p * (1 - prm['s']) * A:,.2f}), loses the margin on {prm['d']:.0%} of "
            f"legitimate customers who abandon (\\${(1 - p) * prm['d'] * prm['m'] * A:,.2f}), and costs \\${prm['c']:.2f} to run\n"
            f"- **Block** loses the margin and future business if the customer is legitimate: {1 - p:.1%} x (\\${prm['m'] * A:,.2f} + \\${prm['L']:.0f}) = \\${costs[2]:,.2f}")
        if truth is not None:
            real = expected_costs(np.array([float(truth)]), np.array([A]), **prm)[0]
            st.info(f"What happened: this transaction was {'FRAUD' if truth else 'legitimate'}. Cost of the recommended action given that outcome: "
                    f"${real[best]:,.2f} (approving would have cost ${real[0]:,.2f}).")
        # Decision map
        pg, ag = np.meshgrid(np.logspace(-3, 0, 200), np.logspace(0, np.log10(5000), 200))
        reg = model_policy(pg.ravel(), ag.ravel(), prm).reshape(pg.shape)
        f, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.pcolormesh(ag, pg, reg, cmap=ListedColormap(COLORS), vmin=0, vmax=2, shading="auto")
        ax.scatter([max(A, 1)], [max(p, 1e-3)], s=90, c="white", edgecolors="k", zorder=3)
        ax.set(xscale="log", yscale="log", xlabel="Amount ($)", ylabel="Fraud probability")
        ax.set_title("Cheapest action (green approve, yellow verify, red block); dot = this transaction", fontsize=9)
        f.tight_layout(); st.pyplot(f, width="content"); plt.close(f)

# ---------------- Tab 2: portfolio ----------------
with t2:
    tab = policies(key)
    y, A_all = test["isFraud"].values, test["TransactionAmt"].values
    chosen = f"Cost-aware policy: {model_name}"
    approve = tab.loc["Approve everything", "cost_per_txn"]
    rules = tab.loc[["Block when p > 0.5", "Block when p > t (tuned)", "Verify when p > t (tuned)"], "cost_per_txn"]
    me = tab.loc[chosen]
    show = tab.copy()
    thr = tab["threshold"]
    names = {"Verify when amount > T": f"Verify when amount > ${thr['Verify when amount > T']:,.0f}",
             "Block when p > t (tuned)": f"Block when p > {thr['Block when p > t (tuned)']:.2f} (tuned)",
             "Verify when p > t (tuned)": f"Verify when p > {thr['Verify when p > t (tuned)']:.2f} (tuned)"}
    show.index = [names.get(i, i) for i in show.index]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cost per transaction", f"${me['cost_per_txn']:.2f}", f"{100 * (me['cost_per_txn'] / approve - 1):+.1f}% vs approve everything", delta_color="inverse")
    c2.metric("Cost vs best one-threshold rule", f"{100 * (me['cost_per_txn'] / rules.min() - 1):+.1f}%", names[rules.idxmin()] if rules.idxmin() in names else rules.idxmin(), delta_color="off")
    c3.metric("Approve / verify / block (%)", f"{me['pct_approve']:.0f} / {me['pct_verify']:.0f} / {me['pct_block']:.1f}")
    c4.metric("Fraud dollars still approved", f"{me['fraud_dollars_approved_pct']:.0f}%")
    show.index = [i.replace("Cost-aware policy: ", "Cost-aware: ") for i in show.index]
    left, right = st.columns([1, 1])
    with left:
        f, ax = plt.subplots(figsize=(6.5, 4))
        b = show["cost_per_txn"][::-1]
        grp = (["#8c8c8c"] * 2 + ["#4c72b0"] * 3 + ["#c44e52"] * len(MODELS))[::-1]
        ax.barh(b.index, b.values, color=grp)
        for i, v in enumerate(b.values):
            ax.text(v, i, f" ${v:.2f}", va="center", fontsize=8)
        ax.set_xlim(0, b.max() * 1.15); ax.set_xlabel("Cost per transaction ($)"); ax.tick_params(labelsize=8)
        ax.set_title("Gray: no model. Blue: one threshold on random-forest p. Red: cost-aware.", fontsize=8)
        f.tight_layout(); st.pyplot(f); plt.close(f)
    with right:
        out = show[["cost_per_txn", "pct_approve", "pct_verify", "pct_block", "legit_verified_pct", "legit_blocked_pct", "fraud_dollars_approved_pct"]]
        out.columns = ["Cost per txn ($)", "Approve %", "Verify %", "Block %", "Legit verified %", "Legit blocked %", "Fraud $ approved %"]
        st.dataframe(out.style.format("{:.2f}"), width="stretch", height=360)
    st.caption("Thresholds are re-tuned on the validation set for the current assumptions. Costs are scored on the test set with the observed fraud labels; "
               "verification outcomes are not in the data, so verify costs are expected values.")

# ---------------- Tab 3: sensitivity ----------------
with t3:
    st.write(f"How the result changes if customer abandonment (d) and the cost of a wrong block (L) differ from our assumption. "
             f"The other assumptions stay at the sidebar values. Policy: cost-aware, {model_name}.")
    ds, Ls, sav, ver = grid_d_L(key, pcol)
    f, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, M, ttl, cmap in ((axes[0], sav, "Saving vs approving everything (%)", "RdYlGn"), (axes[1], ver, "Transactions sent to verification (%)", "YlOrBr")):
        im = ax.imshow(M, origin="lower", aspect="auto", cmap=cmap, **({"vmin": -abs(M).max(), "vmax": abs(M).max()} if cmap == "RdYlGn" else {}))
        ax.set_xticks(range(len(ds)), [f"{v:.2f}" for v in ds]); ax.set_yticks(range(len(Ls)), [f"{v:.0f}" for v in Ls])
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8)
        ax.set(xlabel="d: customer abandonment rate", ylabel="L: cost of a wrong block ($)", title=ttl); f.colorbar(im, ax=ax)
    f.tight_layout(); st.pyplot(f); plt.close(f)
    st.caption("In our analysis the result depends mainly on s, d, and m, and very little on c or L. Move the sidebar sliders to test other values.")

# ---------------- Tab 4: who is affected ----------------
with t4:
    a = model_policy(test[pcol].values, test["TransactionAmt"].values, prm)
    d = test.assign(action=a, amount_band=pd.cut(test["TransactionAmt"], [0, 25, 50, 100, 200, 500, np.inf],
                                                 labels=["<$25", "$25-50", "$50-100", "$100-200", "$200-500", ">$500"]))
    leg = d[d["isFraud"] == 0]; fr = d[d["isFraud"] == 1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Legitimate customers verified", f"{(leg['action'] == 1).sum():,}", f"{100 * (leg['action'] == 1).mean():.1f}% of legitimate", delta_color="off")
    c2.metric("Expected sales lost to friction", f"{prm['d'] * (leg['action'] == 1).sum():,.0f}", "verified x d", delta_color="off")
    c3.metric("Legitimate customers blocked", f"{(leg['action'] == 2).sum():,}")
    c4.metric("Frauds approved", f"{(fr['action'] == 0).sum():,} of {len(fr):,}")
    by = st.radio("Group by", ["ProductCD", "card6", "card4", "amount_band"], horizontal=True,
                  format_func={"ProductCD": "Product category", "card6": "Card type", "card4": "Card network", "amount_band": "Amount"}.get)
    g = d.groupby(by, observed=True).apply(lambda x: pd.Series({
        "Transactions": len(x), "Fraud rate %": 100 * x["isFraud"].mean(), "Mean predicted %": 100 * x[pcol].mean(),
        "Legit verified %": 100 * (x.loc[x["isFraud"] == 0, "action"] == 1).mean(), "Legit blocked %": 100 * (x.loc[x["isFraud"] == 0, "action"] == 2).mean(),
        "Frauds verified or blocked %": 100 * (x.loc[x["isFraud"] == 1, "action"] > 0).mean() if x["isFraud"].sum() else np.nan}), include_groups=False)
    g = g[g["Transactions"] >= 200]
    left, right = st.columns([1, 1])
    with left:
        st.bar_chart(g[["Legit verified %", "Fraud rate %"]], stack=False, color=["#f1c40f", "#c44e52"])
    with right:
        st.dataframe(g.style.format({c: "{:.1f}" for c in g.columns if c != "Transactions"} | {"Transactions": "{:,.0f}"}), width="stretch")
    st.caption("Friction is uneven: groups with a higher predicted risk are verified more often. Where the predicted rate is above the observed fraud rate, "
               "customers carry more friction than their risk justifies.")

# ---------------- Tab 5: assumptions ----------------
with t5:
    st.subheader("Where the default assumptions come from")
    st.dataframe(pd.read_csv(RES / "cost_assumptions.csv"), width="stretch", hide_index=True)
    st.subheader("Expected cost of each action")
    st.markdown("- Approve: `p x A`\n- Verify: `p x (1 - s) x A + (1 - p) x d x m x A + c`\n- Block: `(1 - p) x (m x A + L)`\n\n"
                "p = fraud probability from the model, A = transaction amount.")
    st.subheader("Limits")
    st.markdown("- Verification outcomes are not in the data; the verify cost is an expected value under s and d.\n"
                "- The cost parameters come from vendor reports and surveys, mostly about European 3-D Secure.\n"
                "- One chronological split; a live system would need regular re-training and monitoring.\n"
                "- Fraud labels come from reported chargebacks, so unreported fraud is counted as legitimate.\n"
                "- This is a course prototype. It supports a human decision-maker and does not replace one.")
