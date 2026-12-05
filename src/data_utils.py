"""Shared data loading, chronological split, and feature preparation (Team 8, IEOR 242A).

The split follows notebooks/01_EDA.ipynb: sort by (TransactionDT, TransactionID), first 70% train,
next 15% validation, last 15% test. Everything learned from data (medians, category lists,
frequency encodings, scaling) is fit on the training set only.
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIC = ["TransactionAmt", "C1", "C2", "C3", "C4", "C5", "C6", "D1", "D2", "D3", "D4", "D5"]
LOW_CARD = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "M1", "M2", "M3", "M4", "M5", "M6"]
HIGH_CARD = ["card1", "card2", "card3", "card5", "addr1", "addr2"]  # ID-like codes with many levels
USECOLS = ["TransactionID", "isFraud", "TransactionDT"] + NUMERIC + LOW_CARD + HIGH_CARD
MIN_FREQ = 1000  # one-hot levels seen fewer than this many times in training are pooled as "Other"


def load_splits(zip_path):
    with zipfile.ZipFile(zip_path) as z, z.open("train_transaction.csv") as f:
        df = pd.read_csv(f, usecols=USECOLS, low_memory=False)
    df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
    n = len(df)
    a, b = int(n * 0.70), int(n * 0.85)
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()


class FeatureBuilder:
    """Builds two aligned feature matrices: one for linear models, one for tree models."""

    def fit(self, train):
        self.medians = train[NUMERIC].median()
        self.levels = {}
        for c in LOW_CARD:
            vc = train[c].astype("string").fillna("Missing").value_counts()
            self.levels[c] = sorted(vc[vc >= MIN_FREQ].index)
        self.freq = {c: train[c].value_counts(dropna=False, normalize=True) for c in HIGH_CARD}
        base = self._base(train)
        self.mu, self.sd = base.mean(), base.std(ddof=0).replace(0, 1)
        return self

    def _base(self, d):
        X = pd.DataFrame(index=d.index)
        X["log_amt"] = np.log1p(d["TransactionAmt"])
        X["hour"] = (d["TransactionDT"] // 3600) % 24          # hour of day; raw time is not used
        X["hour_sin"] = np.sin(2 * np.pi * X["hour"] / 24)
        X["hour_cos"] = np.cos(2 * np.pi * X["hour"] / 24)
        for c in NUMERIC[1:]:
            X[c + "_missing"] = d[c].isna().astype(int)
            X["log_" + c] = np.log1p(d[c].fillna(self.medians[c]).clip(lower=0))
        for c in HIGH_CARD:                                     # training-set frequency of the code
            X[c + "_freq"] = d[c].map(self.freq[c]).fillna(0.0).values
        return X

    def _onehot(self, d):
        cols = {}
        for c in LOW_CARD:
            s = d[c].astype("string").fillna("Missing")
            for lv in self.levels[c]:
                cols[f"{c}={lv}"] = (s == lv).astype(int).values
            cols[f"{c}=Other"] = (~s.isin(self.levels[c])).astype(int).values
        return pd.DataFrame(cols, index=d.index)

    def linear(self, d):
        base = (self._base(d) - self.mu) / self.sd
        return pd.concat([base.drop(columns="hour"), self._onehot(d)], axis=1).astype(np.float32)

    def tree(self, d):
        base = self._base(d).drop(columns=["hour_sin", "hour_cos"])
        raw = d[HIGH_CARD].fillna(-1).add_suffix("_code")       # trees can also split on the raw codes
        return pd.concat([base, raw, self._onehot(d)], axis=1).astype(np.float32)
