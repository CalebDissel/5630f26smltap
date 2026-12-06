"""
backtest.py
The engine behind the app: runs StatsForecast, MLForecast and NeuralForecast on the
SAME rolling windows, merges their forecasts into one table, and scores them.

    data ──► transform y ──► StatsForecast.cross_validation ─┐
                         ├─► MLForecast.cross_validation ────┼─► merge on (unique_id, ds, cutoff)
                         └─► NeuralForecast.cross_validation ┘        │
                                                         undo transform, score, rank

A library that fails (missing package, too little data) doesn't take the others down:
its error is collected and shown, and the rest of the leaderboard still appears.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from core.config import ForecastConfig
from core.data_loader import DataError, PreparedData, backtest_requirements
from core import metrics as M
from core.transforms import check_transform, fit_transform, inverse_transform
from full_pipeline import df_mlforecast as mlf_mod
from full_pipeline import df_statsforecast as sf_mod

KEYS = ["unique_id", "ds", "cutoff"]


@dataclass
class BacktestResult:
    cv: pd.DataFrame                      # wide: unique_id, ds, cutoff, y, one column per model (+ -lo-/-hi-)
    models: List[str]
    library: Dict[str, str]               # model -> library name
    leaderboard: pd.DataFrame
    window_metrics: pd.DataFrame
    coverage: pd.DataFrame
    horizon: pd.DataFrame
    benchmark: Optional[str]
    notes: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)


@dataclass
class ForecastResult:
    forecasts: pd.DataFrame               # unique_id, ds, model columns (+ intervals)
    fitted: Dict[str, pd.DataFrame]       # model -> unique_id, ds, y, fitted (for residual diagnostics)
    notes: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)


def default_input_size(h: int, season_length: int, min_len: int, held_out: int) -> int:
    """Network look-back window: two seasons (or 2h, whichever is larger), but never so long that
    the first back-test window has nothing left to train on."""
    want = max(2 * season_length, 2 * h, 8)
    room = max(min_len - held_out - h, 4)
    return int(min(want, room, 104))


def ml_spec(cfg: ForecastConfig, data: PreparedData) -> dict:
    """The MLForecast feature recipe for this config.

    Scaling defaults ON for several series: one global model is fit on all of them, and without
    per-series standardisation the biggest series (Stack Overflow's ~100k/month) would dominate the
    loss and the small ones (Cross Validated's ~100/month) would be fit badly.
    """
    scale = cfg.ml_scale if cfg.ml_scale is not None else data.n_series > 1
    return mlf_mod.build_feature_spec(data.season_length, data.freq, cfg.ml_n_lags, cfg.ml_rolling,
                                      cfg.ml_date_features, cfg.ml_differencing, scale=scale)


def _benchmark_key(season_length: int) -> tuple[str, str]:
    return ("seasonal_naive", "SeasonalNaive") if season_length > 1 else ("naive", "Naive")


def _friendly(e: Exception) -> str:
    msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return f"{type(e).__name__}: {msg[:300]}"


def run_backtest(
    data: PreparedData,
    cfg: ForecastConfig,
    progress: Optional[Callable[[str, float], None]] = None,
) -> BacktestResult:
    """Rolling-origin back-test of every selected model, all on identical windows."""
    say = progress or (lambda msg, frac: None)
    df, sl, freq = data.df, data.season_length, data.freq
    h, nw, step = int(cfg.h), int(cfg.n_windows), cfg.effective_step()
    levels = sorted(int(l) for l in cfg.levels) or None
    notes: List[str] = []
    errors: Dict[str, str] = {}
    timings: Dict[str, float] = {}

    held_out = h + step * (nw - 1)
    input_size = cfg.nn_input_size or default_input_size(h, sl, data.min_length, held_out)
    problem = backtest_requirements(data.min_length, h, nw, step, sl,
                                    input_size if cfg.nn_models else 0)
    if problem:
        raise DataError(problem)

    # The benchmark is always on the board: every model has to beat "same as last season".
    bench_key, bench_alias = _benchmark_key(sl)
    stats_keys = list(cfg.stats_models)
    if bench_key not in stats_keys:
        stats_keys.insert(0, bench_key)
        notes.append(f"Added {bench_alias} as the benchmark to beat.")

    # Transform y (Box-Cox λ fit only on data before the first cutoff, so nothing leaks)
    bad = check_transform(df, cfg.transform)
    if bad:
        raise DataError(bad)
    last_ds = df.groupby("unique_id")["ds"].max().min()
    first_cutoff = last_ds - (held_out) * pd.tseries.frequencies.to_offset(freq)
    work, tparams = fit_transform(df, cfg.transform, fit_until=first_cutoff)

    pieces: List[pd.DataFrame] = []
    library: Dict[str, str] = {}

    # --- 1. StatsForecast ---------------------------------------------------
    say("StatsForecast: fitting ARIMA / ETS / benchmarks…", 0.05)
    t0 = time.time()
    try:
        models, n = sf_mod.build_stats_models(stats_keys, sl, tuple(cfg.arima_order), tuple(cfg.arima_seasonal_order))
        notes += n
        cv = sf_mod.cross_validate_stats(work, models, freq, h, nw, step, level=levels, refit=cfg.refit)
        pieces.append(cv)
        library.update({m: "StatsForecast" for m in M.model_columns(cv)})
    except Exception as e:
        errors["StatsForecast"] = _friendly(e)
    timings["StatsForecast"] = time.time() - t0

    # --- 2. MLForecast -------------------------------------------------------
    if cfg.ml_models:
        say("MLForecast: building lag features and training trees…", 0.30)
        t0 = time.time()
        try:
            models = mlf_mod.build_ml_models(cfg.ml_models, n_estimators=cfg.ml_n_estimators, seed=cfg.seed)
            skipped = [k for k in cfg.ml_models if not mlf_mod.ML_MODELS[k]["available"]]
            if skipped:
                notes.append(f"Skipped {', '.join(skipped)}: the package isn't installed on this machine.")
            if models:
                spec = ml_spec(cfg, data)
                cv, n = mlf_mod.cross_validate_ml(work, models, freq, spec, h, nw, step,
                                                  strategy=cfg.ml_strategy, level=levels, refit=cfg.refit)
                notes += n
                pieces.append(cv)
                library.update({m: "MLForecast" for m in M.model_columns(cv)})
        except Exception as e:
            errors["MLForecast"] = _friendly(e)
        timings["MLForecast"] = time.time() - t0

    # --- 3. NeuralForecast (imported lazily: PyTorch is heavy) ------------------
    if cfg.nn_models:
        say("NeuralForecast: training networks (the slow part)…", 0.55)
        t0 = time.time()
        try:
            from full_pipeline import df_neuralforecast as nf_mod
            models = nf_mod.build_neural_models(cfg.nn_models, h, input_size, level=levels,
                                                max_steps=cfg.nn_max_steps, learning_rate=cfg.nn_lr,
                                                hidden_size=cfg.nn_hidden, strategy=cfg.nn_strategy, seed=cfg.seed)
            cv = nf_mod.cross_validate_neural(work, models, freq, nw, step, refit=cfg.refit)
            pieces.append(cv)
            library.update({m: "NeuralForecast" for m in M.model_columns(cv)})
            notes.append(f"Networks look back {input_size} periods (input_size) and train for {cfg.nn_max_steps} steps.")
        except Exception as e:
            errors["NeuralForecast"] = _friendly(e)
        timings["NeuralForecast"] = time.time() - t0

    if not pieces:
        raise RuntimeError("Every library failed: " + " | ".join(f"{k}: {v}" for k, v in errors.items()))

    # --- merge on the shared windows ------------------------------------------
    say("Scoring…", 0.90)
    merged = pieces[0].drop(columns=["y"])
    for p in pieces[1:]:
        merged = merged.merge(p.drop(columns=["y"]), on=KEYS, how="inner")
    # undo the transform on every forecast/interval column, then attach the ORIGINAL actuals
    value_cols = [c for c in merged.columns if c not in KEYS]
    merged = inverse_transform(merged, value_cols, tparams)
    merged = merged.merge(df[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left")
    merged = merged.sort_values(KEYS).reset_index(drop=True)

    models = [m for m in M.model_columns(merged)]
    benchmark = bench_alias if bench_alias in models else None
    merged, combo = M.add_combination(merged, models, exclude=[bench_alias, "Naive", "SeasonalNaive", "RWDrift"])
    if combo:
        models.append(combo)
        library[combo] = "Combination"

    wm = M.window_metrics(merged, df, models, sl)
    board = M.leaderboard(wm, models, library, rank_by=cfg.rank_by, benchmark=benchmark)
    cov = M.coverage_table(merged, models, levels or [])
    prof = M.horizon_profile(merged, models)
    say("Done", 1.0)
    return BacktestResult(cv=merged, models=models, library=library, leaderboard=board, window_metrics=wm,
                          coverage=cov, horizon=prof, benchmark=benchmark, notes=notes, errors=errors,
                          timings=timings)


def run_forecast(
    data: PreparedData,
    cfg: ForecastConfig,
    models_wanted: List[str],
    library: Dict[str, str],
    progress: Optional[Callable[[str, float], None]] = None,
) -> ForecastResult:
    """Refit the chosen models on ALL the data and forecast h periods into the real future."""
    say = progress or (lambda msg, frac: None)
    df, sl, freq, h = data.df, data.season_length, data.freq, int(cfg.h)
    levels = sorted(int(l) for l in cfg.levels) or None
    work, tparams = fit_transform(df, cfg.transform)
    pieces, fitted, notes, errors = [], {}, [], {}
    wanted_by_lib = {lib: [m for m in models_wanted if library.get(m) == lib] for lib in set(library.values())}

    # map aliases back to the app's model keys
    def keys_for(registry, aliases):
        return [k for k, v in registry.items() if v["alias"] in aliases]

    if wanted_by_lib.get("StatsForecast"):
        say("Refitting StatsForecast models…", 0.1)
        try:
            aliases = wanted_by_lib["StatsForecast"]
            keys = keys_for(sf_mod.STATS_MODELS, aliases) + (["arima"] if any(a.startswith("ARIMA(") for a in aliases) else [])
            ms, n = sf_mod.build_stats_models(list(dict.fromkeys(keys)), sl, tuple(cfg.arima_order), tuple(cfg.arima_seasonal_order))
            fc, fit = sf_mod.forecast_stats(work, ms, freq, h, level=levels)
            pieces.append(fc)
            for m in M.model_columns(fc):
                if m in fit.columns:
                    fitted[m] = fit[["unique_id", "ds", "y", m]].rename(columns={m: "fitted"})
        except Exception as e:
            errors["StatsForecast"] = _friendly(e)

    if wanted_by_lib.get("MLForecast"):
        say("Refitting MLForecast models…", 0.4)
        try:
            ms = mlf_mod.build_ml_models(keys_for(mlf_mod.ML_MODELS, wanted_by_lib["MLForecast"]),
                                         n_estimators=cfg.ml_n_estimators, seed=cfg.seed)
            spec = ml_spec(cfg, data)
            fc, fit, n = mlf_mod.forecast_ml(work, ms, freq, spec, h, strategy=cfg.ml_strategy, level=levels)
            notes += n
            pieces.append(fc)
            if fit is not None:
                for m in M.model_columns(fc):
                    if m in fit.columns:
                        fitted[m] = fit[["unique_id", "ds", "y", m]].rename(columns={m: "fitted"})
        except Exception as e:
            errors["MLForecast"] = _friendly(e)

    if wanted_by_lib.get("NeuralForecast"):
        say("Retraining networks on all the data…", 0.6)
        try:
            from full_pipeline import df_neuralforecast as nf_mod
            input_size = cfg.nn_input_size or default_input_size(h, sl, data.min_length, h)
            ms = nf_mod.build_neural_models(keys_for(nf_mod.NEURAL_MODELS, wanted_by_lib["NeuralForecast"]), h,
                                            input_size, level=levels, max_steps=cfg.nn_max_steps,
                                            learning_rate=cfg.nn_lr, hidden_size=cfg.nn_hidden,
                                            strategy=cfg.nn_strategy, seed=cfg.seed)
            pieces.append(nf_mod.forecast_neural(work, ms, freq))
        except Exception as e:
            errors["NeuralForecast"] = _friendly(e)

    if not pieces:
        raise RuntimeError("No model could be refit: " + " | ".join(f"{k}: {v}" for k, v in errors.items()))
    merged = pieces[0]
    for p in pieces[1:]:
        merged = merged.merge(p, on=["unique_id", "ds"], how="outer")
    value_cols = [c for c in merged.columns if c not in ("unique_id", "ds")]
    merged = inverse_transform(merged, value_cols, tparams)
    # fitted values were produced on the transformed scale too
    for m, f in fitted.items():
        f = inverse_transform(f.rename(columns={"fitted": m}), [m], tparams).rename(columns={m: "fitted"})
        f["y"] = f[["unique_id", "ds"]].merge(df, on=["unique_id", "ds"], how="left")["y"].values
        fitted[m] = f
    if "Combo" in models_wanted:
        members = [m for m in M.model_columns(merged) if m not in ("SeasonalNaive", "Naive", "RWDrift")]
        if len(members) >= 2:
            merged["Combo"] = merged[members].mean(axis=1)
    say("Done", 1.0)
    return ForecastResult(forecasts=merged.sort_values(["unique_id", "ds"]).reset_index(drop=True),
                          fitted=fitted, notes=notes, errors=errors)


def run_seed_study(
    data: PreparedData,
    cfg: ForecastConfig,
    nn_key: str,
    seeds: List[int],
    progress: Optional[Callable[[str, float], None]] = None,
) -> pd.DataFrame:
    """Train the same network with different random seeds on the same windows.

    Returns one row per (seed, unique_id, ds, cutoff) with the forecast and actual. The spread across
    seeds shows how much of a network's score is luck of initialisation rather than skill.
    """
    from full_pipeline import df_neuralforecast as nf_mod
    say = progress or (lambda msg, frac: None)
    df, sl, freq = data.df, data.season_length, data.freq
    h, nw, step = int(cfg.h), int(cfg.n_windows), cfg.effective_step()
    input_size = cfg.nn_input_size or default_input_size(h, sl, data.min_length, h + step * (nw - 1))
    last_ds = df.groupby("unique_id")["ds"].max().min()
    first_cutoff = last_ds - (h + step * (nw - 1)) * pd.tseries.frequencies.to_offset(freq)
    work, tparams = fit_transform(df, cfg.transform, fit_until=first_cutoff)
    alias = nf_mod.NEURAL_MODELS[nn_key]["alias"]
    runs = []
    for i, seed in enumerate(seeds):
        say(f"Seed {seed} ({i + 1}/{len(seeds)})…", i / len(seeds))
        models = nf_mod.build_neural_models([nn_key], h, input_size, level=None, max_steps=cfg.nn_max_steps,
                                            learning_rate=cfg.nn_lr, hidden_size=cfg.nn_hidden,
                                            strategy=cfg.nn_strategy, seed=int(seed))
        cv = nf_mod.cross_validate_neural(work, models, freq, nw, step, refit=cfg.refit)
        cv = inverse_transform(cv, [alias], tparams).drop(columns=["y"])
        cv = cv.merge(df, on=["unique_id", "ds"], how="left").rename(columns={alias: "forecast"})
        cv["seed"] = int(seed)
        runs.append(cv)
    say("Done", 1.0)
    return pd.concat(runs, ignore_index=True)
