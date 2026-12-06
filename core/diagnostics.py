"""
diagnostics.py
Residual checks: if a model has captured the structure, what's left over should
look like white noise (no autocorrelation, centred on zero).
"""

from __future__ import annotations

import warnings
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox


def residual_report(resid: pd.Series, season_length: int) -> Dict:
    """Ljung-Box test plus simple summaries, with a verdict in words.

    Ljung-Box H0: residuals are independent (no autocorrelation up to lag L).
    Small p (< 0.05) → there's pattern left that the model missed.
    L = 2 seasons for seasonal data (10 otherwise), capped at n/5 (the usual rule of thumb).
    """
    r = resid.dropna().to_numpy(dtype=float)
    if len(r) < 10:
        return {"ok": False, "message": "Too few residuals to test."}
    lags = int(min(2 * season_length if season_length > 1 else 10, max(len(r) // 5, 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = acorr_ljungbox(r, lags=[lags], return_df=True)
    lb_p = float(lb["lb_pvalue"].iloc[0])
    jb_stat, jb_p = stats.jarque_bera(r)
    mean, sd = float(np.mean(r)), float(np.std(r, ddof=1))
    t_p = float(stats.ttest_1samp(r, 0.0).pvalue)

    findings = []
    findings.append(f"No significant autocorrelation left (Ljung-Box p = {lb_p:.3f} at lag {lags}): "
                    "the model has used the time structure." if lb_p >= 0.05 else
                    f"Autocorrelation remains (Ljung-Box p = {lb_p:.3f} at lag {lags}): there's pattern the "
                    "model missed. Check the residual ACF for which lags, e.g. a seasonal spike.")
    findings.append("Residuals are centred on zero (no systematic bias)." if t_p >= 0.05 else
                    f"Residuals average {mean:+.3g}, significantly off zero: the model is biased "
                    f"({'under' if mean > 0 else 'over'}-forecasting on average).")
    findings.append("Roughly normal residuals, so the textbook intervals are reasonable." if jb_p >= 0.05 else
                    "Residuals aren't normal (fat tails or skew), so intervals that assume normality may be "
                    "off; compare against the coverage table from the back-test.")
    return {"ok": True, "lags": lags, "lb_p": lb_p, "jb_p": float(jb_p), "mean": mean, "sd": sd,
            "t_p": t_p, "findings": findings}
