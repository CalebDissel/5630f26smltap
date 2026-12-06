"""
transforms.py
Optional variance-stabilising transforms applied to y before ANY model sees it,
then undone on every forecast and interval so metrics stay on the original scale.

Why: a series whose swings grow with its level (multiplicative seasonality) becomes
additive on the log scale, which is what ARIMA, ETS-additive, trees and networks expect.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import inv_boxcox

TRANSFORMS = {
    "none": "None (model the raw values)",
    "log": "Log: turns growth rates into differences; needs values ≥ 0",
    "boxcox": "Box-Cox: a family of power transforms (log is λ = 0); λ fit per series; needs values > 0",
}


def check_transform(df: pd.DataFrame, method: str) -> str | None:
    """None if the transform is valid for this data, else a message for the user."""
    if method == "log" and (df["y"] < 0).any():
        return "Log needs non-negative values; this series has negatives."
    if method == "boxcox" and (df["y"] <= 0).any():
        return "Box-Cox needs strictly positive values; this series has zeros or negatives. Try Log instead."
    return None


def fit_transform(df: pd.DataFrame, method: str, fit_until=None) -> Tuple[pd.DataFrame, Dict]:
    """Transform y. Box-Cox λ is estimated per series on data up to `fit_until` only,
    so the back-test's test windows don't leak into the transform."""
    out = df.copy()
    params: Dict = {"method": method}
    if method == "none":
        return out, params
    if method == "log":
        # log1p (= log(1 + y)) handles zeros, which count data often has
        out["y"] = np.log1p(out["y"])
        return out, params
    if method == "boxcox":
        lambdas = {}
        for uid, g in out.groupby("unique_id"):
            fit_part = g if fit_until is None else g[g["ds"] <= fit_until]
            _, lam = stats.boxcox(fit_part["y"].to_numpy(dtype=float))
            lambdas[uid] = float(lam)
            out.loc[g.index, "y"] = stats.boxcox(g["y"].to_numpy(dtype=float), lmbda=lam)
        params["lambdas"] = lambdas
        return out, params
    raise ValueError(f"Unknown transform '{method}'")


def inverse_transform(df: pd.DataFrame, columns, params: Dict) -> pd.DataFrame:
    """Undo the transform on forecast and interval columns. Monotone transforms map quantiles to
    quantiles, so an 80% interval on the log scale is still an 80% interval after exp()."""
    method = params.get("method", "none")
    if method == "none":
        return df
    out = df.copy()
    cols = [c for c in columns if c in out.columns]
    if method == "log":
        out[cols] = np.expm1(out[cols])
    elif method == "boxcox":
        for uid, idx in out.groupby("unique_id").groups.items():
            lam = params["lambdas"][uid]
            out.loc[idx, cols] = inv_boxcox(out.loc[idx, cols].to_numpy(dtype=float), lam)
    return out
