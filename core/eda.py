"""
eda.py
Understand the series before modeling it: decomposition, autocorrelation,
stationarity tests with a plain-language verdict, and seasonal profiles.
Everything returns plain DataFrames/dicts; ui/plots.py draws them.
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf


def stl_decompose(y: pd.Series, period: int) -> Optional[pd.DataFrame]:
    """STL: y = trend + seasonal + remainder (Module 3).

    Returns None when the series can't support it (no seasonality, or fewer than two full seasons).
    robust=True stops one-off spikes from bending the trend and season.
    """
    y = y.dropna()
    if period < 2 or len(y) < 2 * period + 1:
        return None
    res = STL(y.to_numpy(dtype=float), period=period, robust=True).fit()
    return pd.DataFrame({"observed": y.values, "trend": res.trend, "seasonal": res.seasonal,
                         "remainder": res.resid}, index=y.index)


def strength(decomp: Optional[pd.DataFrame]) -> Dict[str, float]:
    """Trend and seasonal strength, 0 to 1 (Hyndman & Athanasopoulos, FPP3 §4.3).

    F_trend  = max(0, 1 − Var(remainder) / Var(trend + remainder))
    F_season = max(0, 1 − Var(remainder) / Var(season + remainder))
    Near 1: that component dominates the remainder. Near 0: it's barely there.
    """
    if decomp is None:
        return {}
    r = decomp["remainder"].var()
    return {
        "trend": float(max(0.0, 1 - r / (decomp["trend"] + decomp["remainder"]).var())),
        "seasonal": float(max(0.0, 1 - r / (decomp["seasonal"] + decomp["remainder"]).var())),
    }


def autocorrelation(y: pd.Series, nlags: int) -> pd.DataFrame:
    """ACF and PACF with the ±1.96/√n band: bars outside it are significantly non-zero."""
    y = y.dropna().to_numpy(dtype=float)
    nlags = int(max(1, min(nlags, len(y) // 2 - 1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = acf(y, nlags=nlags, fft=True)
        p = pacf(y, nlags=nlags, method="ywm")
    return pd.DataFrame({"lag": np.arange(nlags + 1), "acf": a, "pacf": p,
                         "band": 1.96 / np.sqrt(len(y))})


def stationarity(y: pd.Series) -> Dict:
    """ADF and KPSS, read together.

    The two tests have OPPOSITE null hypotheses, which is why using both is informative:
      ADF   H0: the series has a unit root (non-stationary). Small p → reject → stationary.
      KPSS  H0: the series is stationary.                    Small p → reject → non-stationary.
    """
    y = y.dropna().to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS warns when p is outside its lookup table (0.01–0.10)
        adf_stat, adf_p, *_ = adfuller(y, autolag="AIC")
        kpss_stat, kpss_p, *_ = kpss(y, regression="c", nlags="auto")
    adf_stationary = adf_p < 0.05
    kpss_stationary = kpss_p >= 0.05
    if adf_stationary and kpss_stationary:
        verdict, advice = "Stationary", "Both tests agree. Models can work on the levels directly (d = 0)."
    elif not adf_stationary and not kpss_stationary:
        verdict, advice = "Non-stationary", ("Both tests agree the level wanders (a trend or unit root). "
                                             "Difference it once (d = 1), or let AutoARIMA choose d.")
    elif adf_stationary and not kpss_stationary:
        verdict, advice = "Difference-stationary? (tests disagree)", (
            "ADF rejects a unit root but KPSS rejects stationarity: often a series that is stationary "
            "after differencing. Try d = 1 and compare.")
    else:
        verdict, advice = "Trend-stationary? (tests disagree)", (
            "Neither test rejects: the sample may be too short to tell, or there's a deterministic trend. "
            "Compare a model with drift against a differenced one.")
    return {"adf_stat": adf_stat, "adf_p": adf_p, "kpss_stat": kpss_stat, "kpss_p": kpss_p,
            "verdict": verdict, "advice": advice}


def seasonal_profile(df: pd.DataFrame, freq: str) -> Optional[pd.DataFrame]:
    """Each year as its own line over the seasonal position (month, week, ...).
    Lets you see whether the seasonal shape is stable or changing from year to year."""
    d = df[["ds", "y"]].copy()
    if freq in ("MS", "M", "ME"):
        d["position"], label = d["ds"].dt.month, "month"
    elif freq.startswith("W"):
        d["position"], label = d["ds"].dt.isocalendar().week.astype(int), "week of year"
    elif freq in ("QS", "Q", "QE"):
        d["position"], label = d["ds"].dt.quarter, "quarter"
    elif freq in ("D", "B"):
        d["position"], label = d["ds"].dt.dayofweek, "day of week"
    else:
        return None
    d["year"] = d["ds"].dt.year.astype(str)
    d.attrs["position_label"] = label
    return d


def transform_preview(y: pd.Series, method: str, diff: int = 0, season_length: int = 1) -> pd.Series:
    """The series after log / Box-Cox and optional differencing, to see the effect before modeling."""
    from scipy import stats
    out = y.astype(float)
    if method == "log":
        out = np.log1p(out)
    elif method == "boxcox":
        out = pd.Series(stats.boxcox(out.to_numpy())[0], index=out.index)
    if diff >= 1:
        out = out.diff()
    if diff >= 2 and season_length > 1:
        out = out.diff(season_length)
    return out


def describe_series(df: pd.DataFrame) -> pd.DataFrame:
    """One summary row per series."""
    g = df.groupby("unique_id")
    return pd.DataFrame({
        "start": g["ds"].min().dt.date, "end": g["ds"].max().dt.date, "periods": g.size(),
        "mean": g["y"].mean(), "min": g["y"].min(), "max": g["y"].max(),
        "zeros": g["y"].apply(lambda s: int((s == 0).sum())),
    })
