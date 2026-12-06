"""
metrics.py
Scoring the back-test: per-window metrics, the leaderboard, interval coverage,
and how error grows with the forecast step.

Metrics (all from utilsforecast.losses, the scorer the three Nixtla libraries share):
  MAE   mean |error|, in the data's units
  RMSE  sqrt(mean error²), punishes big misses more than MAE
  MAPE  mean |error| / |actual|, in %; breaks when actuals are near 0
  sMAPE mean |error| / ((|actual| + |forecast|) / 2), in %, bounded at 200%
  MASE  MAE divided by the in-sample MAE of a seasonal-naive forecast on that window's
        training data. Below 1 = better than "same as last season". Scale-free, so it is the
        fair way to rank across many series.
"""

from __future__ import annotations

from functools import partial
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mae, mape, mase, rmse, smape

KEY_COLS = {"unique_id", "ds", "cutoff", "y"}
METRIC_ORDER = ["MASE", "MAE", "RMSE", "MAPE", "sMAPE"]
LOWER_IS_BETTER = {m: True for m in METRIC_ORDER}


def model_columns(df: pd.DataFrame) -> List[str]:
    """Point-forecast columns: everything that isn't a key column or an interval bound."""
    return [c for c in df.columns if c not in KEY_COLS and "-lo-" not in c and "-hi-" not in c]


def window_metrics(cv: pd.DataFrame, history: pd.DataFrame, models: List[str], season_length: int) -> pd.DataFrame:
    """Long table: one row per (unique_id, cutoff, metric) with a column per model.

    Each window is scored against ITS OWN training data (history up to that cutoff), which is
    what MASE's denominator needs.
    """
    sl = max(int(season_length), 1)
    out = []
    for cutoff, window in cv.groupby("cutoff"):
        train = history[history["ds"] <= cutoff]
        # MASE needs at least one full season of history before the first error can be computed
        metrics = [mae, rmse, mape, smape]
        if train.groupby("unique_id").size().min() > sl:
            metrics.append(partial(mase, seasonality=sl))
        ev = evaluate(window[["unique_id", "ds", "cutoff", "y"] + models], metrics=metrics,
                      models=models, train_df=train[["unique_id", "ds", "y"]])
        if "cutoff" not in ev.columns:
            ev["cutoff"] = cutoff
        out.append(ev)
    wm = pd.concat(out, ignore_index=True)
    wm["metric"] = wm["metric"].replace({"mae": "MAE", "rmse": "RMSE", "mape": "MAPE", "smape": "sMAPE", "mase": "MASE"})
    # utilsforecast returns MAPE as a fraction and sMAPE as |e|/(|y|+|ŷ|); convert to the usual % scales
    wm.loc[wm["metric"] == "MAPE", models] *= 100
    wm.loc[wm["metric"] == "sMAPE", models] *= 200
    wm[models] = wm[models].replace([np.inf, -np.inf], np.nan)
    return wm


def leaderboard(
    wm: pd.DataFrame,
    models: List[str],
    library: Dict[str, str],
    rank_by: str = "MASE",
    benchmark: Optional[str] = "SeasonalNaive",
) -> pd.DataFrame:
    """Average every metric over series and windows, rank, and compare with the benchmark.

    '± windows' is the standard deviation of the model's per-window score: a model that wins on
    average but swings wildly between windows is less trustworthy than its mean suggests.
    """
    # per window: average across series first, so each window counts once
    per_window = wm.groupby(["cutoff", "metric"])[models].mean()
    mean = per_window.groupby("metric").mean().T
    spread = per_window.groupby("metric").std().T

    board = pd.DataFrame({"Model": models, "Library": [library.get(m, "") for m in models]})
    for metric in METRIC_ORDER:
        if metric in mean.columns:
            board[metric] = board["Model"].map(mean[metric])
    if rank_by not in board.columns:
        rank_by = "MAE"
    board[f"{rank_by} ± windows"] = board["Model"].map(spread[rank_by]) if rank_by in spread.columns else np.nan

    if benchmark and benchmark in models and "MAE" in board.columns:
        bench_mae = board.loc[board["Model"] == benchmark, "MAE"].iloc[0]
        board["vs benchmark"] = (1 - board["MAE"] / bench_mae) * 100  # % lower MAE than the benchmark
    board = board.sort_values(rank_by, na_position="last").reset_index(drop=True)
    board.insert(0, "Rank", np.arange(1, len(board) + 1))
    return board


def coverage_table(cv: pd.DataFrame, models: List[str], levels: List[int]) -> pd.DataFrame:
    """Share of actuals that fell inside each model's interval. A calibrated 80% band covers ~80%:
    much lower means the model is overconfident, much higher means its bands are needlessly wide."""
    rows = []
    for m in models:
        row = {"Model": m}
        for lv in levels:
            lo, hi = f"{m}-lo-{lv}", f"{m}-hi-{lv}"
            if lo in cv.columns and hi in cv.columns:
                inside = (cv["y"] >= cv[lo]) & (cv["y"] <= cv[hi])
                row[f"{lv}% band covers"] = inside.mean() * 100
                row[f"{lv}% avg width"] = (cv[hi] - cv[lo]).mean()
        if len(row) > 1:
            rows.append(row)
    return pd.DataFrame(rows)


def horizon_profile(cv: pd.DataFrame, models: List[str]) -> pd.DataFrame:
    """MAE by steps ahead (1 = first forecast period after the cutoff).

    With several series the errors are divided by each series' mean |actual| first, so a big series
    doesn't drown out the small ones; the column is then a relative error.
    """
    df = cv.copy()
    df["step"] = df.groupby(["unique_id", "cutoff"]).cumcount() + 1
    multi = df["unique_id"].nunique() > 1
    scale = df.groupby("unique_id")["y"].transform(lambda s: s.abs().mean()) if multi else 1.0
    for m in models:
        df[m] = (df[m] - df["y"]).abs() / scale
    prof = df.groupby("step")[models].mean().reset_index()
    return prof.melt(id_vars="step", var_name="Model", value_name="relative MAE" if multi else "MAE")


def add_combination(cv: pd.DataFrame, models: List[str], exclude: List[str]) -> tuple[pd.DataFrame, Optional[str]]:
    """Add 'Combo': the plain average of every model except the benchmarks.

    It averages ALL the models (no picking the best ones on these same windows, which would flatter it),
    so its score is honest. Averaging forecasts tends to cancel out individual models' errors."""
    members = [m for m in models if m not in exclude]
    if len(members) < 2:
        return cv, None
    out = cv.copy()
    out["Combo"] = out[members].mean(axis=1)
    return out, "Combo"
