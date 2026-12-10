"""
backtest.py
The engine behind the app: runs StatsForecast, MLForecast and NeuralForecast on the
SAME rolling windows, merges their forecasts into one table, and scores them.

    data ──► transform y ──► StatsForecast.cross_validation ────────────┐
                         ├─► MLForecast.cross_validation  (each strategy)┼─► check every run has the same
                         └─► networks, window by window  (each strategy, ┘   forecast points, merge on
                              each seed)                                     (unique_id, ds, cutoff)
                                                                                     │
                                                       undo transform, average seeds, score, rank

Apples to apples. Everything that can be held identical across models is: the windows and
test points (checked, not assumed), the horizon, the transform, the refit rule (every model
retrained from scratch at each cutoff), the metric and the benchmark. The multi-step strategy
is matched through cfg.output_setup, and each network's score is averaged over several seeds.
What still differs between libraries (inputs, loss, local vs global fit, interval method) is
written down per model in core/design.py and shown next to the leaderboard.

A library that fails (missing package, too little data) doesn't take the others down:
its error is collected and shown, and the rest of the leaderboard still appears.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from core import metrics as M
from core import seeds as S
from core.config import ForecastConfig
from core.data_loader import DataError, PreparedData, backtest_requirements
from core.design import (BENCHMARK_NAMES, RULES, STRATEGY_LABEL, ModelSpec, design_table, group_of,
                         stats_key, strategy_verdict, tag)
from core.transforms import check_transform, fit_transform, inverse_transform
from full_pipeline import df_mlforecast as mlf_mod
from full_pipeline import df_statsforecast as sf_mod

KEYS = ["unique_id", "ds", "cutoff"]


@dataclass
class BacktestResult:
    cv: pd.DataFrame                      # wide: unique_id, ds, cutoff, y, one column per model (+ -lo-/-hi-, + seed runs)
    models: List[str]                     # leaderboard models (a network = its seeds combined)
    library: Dict[str, str]               # model -> library name
    leaderboard: pd.DataFrame
    window_metrics: pd.DataFrame
    coverage: pd.DataFrame
    horizon: pd.DataFrame
    benchmark: Optional[str]
    notes: List[str] = field(default_factory=list)
    errors: Dict[str, str] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)
    specs: Dict[str, ModelSpec] = field(default_factory=dict)       # model -> what it did
    design: pd.DataFrame = field(default_factory=pd.DataFrame)      # "How the comparison was set up"
    verdict: dict = field(default_factory=dict)                     # is the strategy matched?
    alignment: pd.DataFrame = field(default_factory=pd.DataFrame)   # forecast points per library run
    strategy_effect: pd.DataFrame = field(default_factory=pd.DataFrame)
    seed_groups: Dict[str, List[str]] = field(default_factory=dict)  # network -> its seed columns in cv
    seed_table: pd.DataFrame = field(default_factory=pd.DataFrame)   # one row per (network, seed)
    seed_summary: pd.DataFrame = field(default_factory=pd.DataFrame) # mean / median / SD / ... per network
    input_size: Optional[int] = None
    ml_spec: Optional[dict] = None
    rank_by: str = "MASE"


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


def network_trainings(cfg: ForecastConfig) -> int:
    """How many networks a back-test trains (the slow part): models × strategies × seeds × refits."""
    if not cfg.nn_models:
        return 0
    fits = int(cfg.n_windows) if cfg.refit else 1
    return len(cfg.nn_models) * len(cfg.strategies()["nn"]) * len(cfg.seed_list()) * fits


def _benchmark_key(season_length: int) -> tuple[str, str]:
    return ("seasonal_naive", "SeasonalNaive") if season_length > 1 else ("naive", "Naive")


def _friendly(e: Exception) -> str:
    msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return f"{type(e).__name__}: {msg[:300]}"


def _median_seeds(df: pd.DataFrame, groups: Dict[str, List[str]], levels: List[int]) -> pd.DataFrame:
    """Each network's line (and band) = the per-point median across its seeds."""
    out = df.copy()
    for base, cols in groups.items():
        out[base] = out[cols].median(axis=1)
        for lv in levels:
            for side in ("lo", "hi"):
                bounds = [f"{c}-{side}-{lv}" for c in cols if f"{c}-{side}-{lv}" in out.columns]
                if bounds:
                    out[f"{base}-{side}-{lv}"] = out[bounds].median(axis=1)
    return out


def _alignment(pieces: List[tuple], n_series: int, nw: int, h: int) -> tuple[pd.DataFrame, List[str]]:
    """Every library run must have forecast exactly the same (series, date, cutoff) points.

    The merge below is an inner join, so a mismatch would otherwise silently shrink the test set
    for everyone. Here it is counted and reported instead."""
    sets = {label: set(map(tuple, p[KEYS].astype(str).to_numpy())) for label, p in pieces}
    common = set.intersection(*sets.values())
    expected = n_series * nw * h
    rows, notes = [], []
    for label, p in pieces:
        rows.append({"Run": label, "Forecast points": len(sets[label]), "Windows": p["cutoff"].nunique(),
                     "First cutoff": pd.Timestamp(p["cutoff"].min()).date(),
                     "Last cutoff": pd.Timestamp(p["cutoff"].max()).date(),
                     "Identical to every other run": sets[label] == common})
        extra = len(sets[label] - common)
        if extra:
            notes.append(f"⚠️ {label} forecast {extra} point(s) the other runs didn't; they were left out so every "
                         "model is scored on the same points.")
    if len(common) != expected:
        notes.append(f"⚠️ {len(common)} forecast points are shared by every model, not the {expected} expected "
                     f"({n_series} series × {nw} windows × {h} steps).")
    return pd.DataFrame(rows), notes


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
    strategies = cfg.strategies()
    seeds = cfg.seed_list()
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

    pieces: List[tuple] = []                 # (run label, cv table)
    specs: Dict[str, ModelSpec] = {}
    spec_ml = ml_spec(cfg, data) if cfg.ml_models else None
    ml_interval_ok = True

    # --- 1. StatsForecast (recursive by construction) -------------------------
    say("StatsForecast: fitting ARIMA / ETS / benchmarks…", 0.05)
    t0 = time.time()
    try:
        models, n = sf_mod.build_stats_models(stats_keys, sl, tuple(cfg.arima_order), tuple(cfg.arima_seasonal_order))
        notes += n
        cv = sf_mod.cross_validate_stats(work, models, freq, h, nw, step, level=levels, refit=cfg.refit)
        pieces.append(("StatsForecast", cv))
        for m in M.model_columns(cv):
            key = stats_key(m, sf_mod.STATS_MODELS)
            specs[m] = ModelSpec(m, "StatsForecast", key, "rule" if key in RULES else "recursive")
    except Exception as e:
        errors["StatsForecast"] = _friendly(e)
    timings["StatsForecast"] = time.time() - t0

    # --- 2. MLForecast, once per strategy ------------------------------------
    if cfg.ml_models:
        t0 = time.time()
        skipped = [k for k in cfg.ml_models if not mlf_mod.ML_MODELS[k]["available"]]
        if skipped:
            notes.append(f"Skipped {', '.join(skipped)}: the package isn't installed on this machine.")
        key_of = {v["alias"]: k for k, v in mlf_mod.ML_MODELS.items()}
        ml_strats = strategies["ml"]
        for st in ml_strats:
            say(f"MLForecast ({st}): building lag features and training trees…", 0.30)
            label = f"MLForecast ({st})" if len(ml_strats) > 1 else "MLForecast"
            try:
                base = mlf_mod.build_ml_models(cfg.ml_models, n_estimators=cfg.ml_n_estimators, seed=cfg.seed)
                if not base:
                    break
                sfx = tag("MLForecast", st, len(ml_strats))
                cv, n = mlf_mod.cross_validate_ml(work, {a + sfx: m for a, m in base.items()}, freq, spec_ml, h, nw,
                                                  step, strategy=st, level=levels, refit=cfg.refit)
                ml_interval_ok = ml_interval_ok and not any("intervals skipped" in x for x in n)
                notes += n
                pieces.append((label, cv))
                for a in base:
                    specs[a + sfx] = ModelSpec(a + sfx, "MLForecast", key_of[a], st)
            except Exception as e:
                errors[label] = _friendly(e)
        timings["MLForecast"] = time.time() - t0

    # --- 3. Networks, once per strategy, every seed (PyTorch imported lazily) ---
    if cfg.nn_models:
        t0 = time.time()
        nn_strats = strategies["nn"]
        try:
            from full_pipeline import df_neuralforecast as nf_mod
        except Exception as e:
            nf_mod = None
            errors["NeuralForecast"] = _friendly(e)
        for si, st in enumerate(nn_strats if nf_mod else []):
            label = f"NeuralForecast ({st})" if len(nn_strats) > 1 else "NeuralForecast"
            sfx = tag("NeuralForecast", st, len(nn_strats))

            def sub(msg, frac, si=si, st=st):
                say(f"Networks ({'multi-output' if st == 'direct' else st}): {msg}",
                    0.55 + 0.35 * (si + frac) / len(nn_strats))
            try:
                models = nf_mod.build_neural_models(cfg.nn_models, h, input_size, level=levels,
                                                    max_steps=cfg.nn_max_steps, learning_rate=cfg.nn_lr,
                                                    hidden_size=cfg.nn_hidden, strategy=st, seeds=seeds,
                                                    name_suffix=sfx)
                cv = nf_mod.cross_validate_neural(work, models, freq, h, nw, step, strategy=st,
                                                  refit=cfg.refit, progress=sub)
                pieces.append((label, cv))
                for key in cfg.nn_models:
                    name = nf_mod.NEURAL_MODELS[key]["alias"] + sfx
                    specs[name] = ModelSpec(name, "NeuralForecast", key, st, seeds=list(seeds))
            except Exception as e:
                errors[label] = _friendly(e)
        if nf_mod:
            notes.append(f"Networks look back {input_size} periods (input_size), train for {cfg.nn_max_steps} steps, "
                         f"and are trained with {len(seeds)} seed(s) ({seeds[0]}–{seeds[-1]}). Every refit starts "
                         "from the network's initial weights, like the classical and ML models' refits.")
        timings["NeuralForecast"] = time.time() - t0

    if not pieces:
        raise RuntimeError("Every library failed: " + " | ".join(f"{k}: {v}" for k, v in errors.items()))

    # --- check the windows line up, then merge -----------------------------------
    say("Scoring…", 0.92)
    alignment, align_notes = _alignment(pieces, data.n_series, nw, h)
    notes += align_notes
    merged = pieces[0][1].drop(columns=["y"])
    for _, p in pieces[1:]:
        merged = merged.merge(p.drop(columns=["y"]), on=KEYS, how="inner")
    # undo the transform on every forecast/interval column, then attach the ORIGINAL actuals
    value_cols = [c for c in merged.columns if c not in KEYS]
    merged = inverse_transform(merged, value_cols, tparams)
    merged = merged.merge(df[["unique_id", "ds", "y"]], on=["unique_id", "ds"], how="left")
    merged = merged.sort_values(KEYS).reset_index(drop=True)

    # --- seeds: each network's runs, and its median line for the charts ---------------
    seed_groups: Dict[str, List[str]] = {}
    if cfg.nn_models and len(seeds) > 1:
        from full_pipeline.df_neuralforecast import seed_alias
        for name, sp in specs.items():
            if sp.library == "NeuralForecast":
                cols = [seed_alias(name, s) for s in sp.seeds if seed_alias(name, s) in merged.columns]
                if cols:
                    seed_groups[name] = cols
        merged = _median_seeds(merged, seed_groups, levels or [])
    models = [m for m in specs if m in merged.columns]
    benchmark = bench_alias if bench_alias in models else None

    # --- combinations: one per matched setup, so 'Both' doesn't double-count a model ---
    classical = [m for m in models if specs[m].library == "StatsForecast" and m not in BENCHMARK_NAMES]
    learned = {st: [m for m in models if specs[m].library in ("MLForecast", "NeuralForecast")
                    and specs[m].strategy == st] for st in ("recursive", "direct")}
    if cfg.output_setup == "both":
        combos = {"Combo-rec": (classical + learned["recursive"], "recursive"),
                  "Combo-dir": (classical + learned["direct"], "direct")}
    else:
        groups = [st for st in ("recursive", "direct") if learned[st]]
        combos = {"Combo": (classical + learned["recursive"] + learned["direct"],
                            groups[0] if len(groups) == 1 else ("mixed" if groups else "recursive"))}
    for cname, (members, st) in combos.items():
        merged, added = M.add_combination(merged, members, cname)
        if added:
            models.append(cname)
            specs[cname] = ModelSpec(cname, "Combination", "", st, members=list(members))
    library = {m: specs[m].library for m in models}

    # --- score: every seed run on its own, then each network = the mean over its seeds ---
    seed_cols = [c for cs in seed_groups.values() for c in cs]
    score_cols = [m for m in models if m not in seed_groups] + seed_cols
    wm_all = M.window_metrics(merged, df, score_cols, sl)
    wm = S.collapse_wide(wm_all, seed_groups)
    wm = wm[[c for c in wm.columns if c not in models] + models]
    board = M.leaderboard(wm, models, library, rank_by=cfg.rank_by, benchmark=benchmark)
    rank_by = cfg.rank_by if cfg.rank_by in board.columns else "MAE"
    board.insert(3, "Strategy", board["Model"].map(lambda m: STRATEGY_LABEL.get(specs[m].strategy, "")))

    setups = ({g: [m for m in models if g in group_of(specs[m])] for g in ("recursive", "direct")}
              if cfg.output_setup == "both" else None)
    seed_table, seed_summary = S.seed_statistics(S.seed_scores(wm_all, seed_groups), board, rank_by,
                                                 benchmark, int(cfg.seed), groups=setups)
    if any(sp.library == "NeuralForecast" for sp in specs.values()):
        board["Seeds"] = board["Model"].map(
            lambda m: len(specs[m].seeds) if specs[m].library == "NeuralForecast" else np.nan)
    if not seed_summary.empty:
        by_net = seed_summary.set_index("Network")
        board[f"{rank_by} median (seeds)"] = board["Model"].map(by_net["Median"])
        board[f"{rank_by} SD (seeds)"] = board["Model"].map(by_net["SD"])

    cov = S.collapse_long(M.coverage_table(merged, score_cols, levels or []), seed_groups, by=[])
    prof = S.collapse_long(M.horizon_profile(merged, score_cols), seed_groups, by=["step"])

    ordered = [specs[m] for m in models]
    design = design_table(ordered, h, data.n_series, input_size if cfg.nn_models else None, spec_ml,
                          levels or [], ml_interval_ok)
    effect = M.strategy_effect(board, wm, specs, rank_by)
    say("Done", 1.0)
    return BacktestResult(cv=merged, models=models, library=library, leaderboard=board, window_metrics=wm,
                          coverage=cov, horizon=prof, benchmark=benchmark, notes=notes, errors=errors,
                          timings=timings, specs=specs, design=design,
                          verdict=strategy_verdict(list(specs.values()), cfg.output_setup),
                          alignment=alignment, strategy_effect=effect, seed_groups=seed_groups,
                          seed_table=seed_table, seed_summary=seed_summary,
                          input_size=input_size if cfg.nn_models else None, ml_spec=spec_ml, rank_by=rank_by)


def run_forecast(
    data: PreparedData,
    cfg: ForecastConfig,
    models_wanted: List[str],
    result: BacktestResult,
    progress: Optional[Callable[[str, float], None]] = None,
) -> ForecastResult:
    """Refit the chosen models on ALL the data and forecast h periods into the real future.

    Each model is rebuilt exactly as it was back-tested: same strategy, same network look-back,
    the same seeds (a network's forecast is the median across them), and a Combo averages the
    same members it averaged in the back-test, whether or not those were picked here.
    """
    say = progress or (lambda msg, frac: None)
    df, sl, freq, h = data.df, data.season_length, data.freq, int(cfg.h)
    levels = sorted(int(l) for l in cfg.levels) or None
    specs = result.specs
    work, tparams = fit_transform(df, cfg.transform)
    pieces, fitted, notes, errors = [], {}, [], {}

    needed = list(models_wanted)
    for m in models_wanted:
        if m in specs and specs[m].library == "Combination":
            needed += specs[m].members
    needed = [m for m in dict.fromkeys(needed) if m in specs]
    by_lib = {lib: [specs[m] for m in needed if specs[m].library == lib]
              for lib in ("StatsForecast", "MLForecast", "NeuralForecast")}

    if by_lib["StatsForecast"]:
        say("Refitting StatsForecast models…", 0.1)
        try:
            keys = list(dict.fromkeys(s.key for s in by_lib["StatsForecast"]))
            ms, n = sf_mod.build_stats_models(keys, sl, tuple(cfg.arima_order), tuple(cfg.arima_seasonal_order))
            fc, fit = sf_mod.forecast_stats(work, ms, freq, h, level=levels)
            pieces.append(fc)
            for m in M.model_columns(fc):
                if m in fit.columns:
                    fitted[m] = fit[["unique_id", "ds", "y", m]].rename(columns={m: "fitted"})
        except Exception as e:
            errors["StatsForecast"] = _friendly(e)

    for st in ("recursive", "direct"):
        group = [s for s in by_lib["MLForecast"] if s.strategy == st]
        if not group:
            continue
        say(f"Refitting MLForecast models ({st})…", 0.4)
        try:
            base = mlf_mod.build_ml_models([s.key for s in group], n_estimators=cfg.ml_n_estimators, seed=cfg.seed)
            alias_of = {s.key: mlf_mod.ML_MODELS[s.key]["alias"] for s in group}
            ms = {s.name: base[alias_of[s.key]] for s in group if alias_of[s.key] in base}
            fc, fit, n = mlf_mod.forecast_ml(work, ms, freq, result.ml_spec or ml_spec(cfg, data), h,
                                             strategy=st, level=levels)
            notes += n
            pieces.append(fc)
            if fit is not None:
                for m in ms:
                    if m in fit.columns:
                        fitted[m] = fit[["unique_id", "ds", "y", m]].rename(columns={m: "fitted"})
        except Exception as e:
            errors[f"MLForecast ({st})"] = _friendly(e)

    for st in ("recursive", "direct"):
        group = [s for s in by_lib["NeuralForecast"] if s.strategy == st]
        if not group:
            continue
        say(f"Retraining networks on all the data ({st})…", 0.6)
        try:
            from full_pipeline import df_neuralforecast as nf_mod
            seeds = group[0].seeds or [cfg.seed]
            sfx = group[0].name[len(nf_mod.NEURAL_MODELS[group[0].key]["alias"]):]
            input_size = result.input_size or cfg.nn_input_size or default_input_size(h, sl, data.min_length, h)
            ms = nf_mod.build_neural_models([s.key for s in group], h, input_size, level=levels,
                                            max_steps=cfg.nn_max_steps, learning_rate=cfg.nn_lr,
                                            hidden_size=cfg.nn_hidden, strategy=st, seeds=seeds, name_suffix=sfx)
            fc = nf_mod.forecast_neural(work, ms, freq, h=h, strategy=st)
            if len(seeds) > 1:
                groups = {s.name: [nf_mod.seed_alias(s.name, x) for x in seeds] for s in group}
                fc = _median_seeds(fc, groups, levels or [])
                fc = fc.drop(columns=[c for c in fc.columns if nf_mod.SEED_TAG in c])
            pieces.append(fc)
        except Exception as e:
            errors[f"NeuralForecast ({st})"] = _friendly(e)

    if not pieces:
        raise RuntimeError("No model could be refit: " + " | ".join(f"{k}: {v}" for k, v in errors.items()))
    merged = pieces[0]
    for p in pieces[1:]:
        merged = merged.merge(p, on=["unique_id", "ds"], how="outer")
    value_cols = [c for c in merged.columns if c not in ("unique_id", "ds")]
    merged = inverse_transform(merged, value_cols, tparams)
    for m in models_wanted:
        if m in specs and specs[m].library == "Combination":
            members = [x for x in specs[m].members if x in merged.columns]
            if len(members) >= 2:
                merged[m] = merged[members].mean(axis=1)
                if len(members) < len(specs[m].members):
                    notes.append(f"{m}: averaged {len(members)} of its {len(specs[m].members)} back-test members "
                                 "(the others couldn't be refit).")
    # keep only what was asked for (members pulled in for a Combo stay hidden)
    keep = ["unique_id", "ds"] + [c for c in merged.columns if c not in ("unique_id", "ds")
                                  and (c in models_wanted or c.split("-lo-")[0] in models_wanted
                                       or c.split("-hi-")[0] in models_wanted)]
    merged = merged[keep]
    # fitted values were produced on the transformed scale too
    out_fitted = {}
    for m, f in fitted.items():
        if m not in models_wanted:
            continue
        f = inverse_transform(f.rename(columns={"fitted": m}), [m], tparams).rename(columns={m: "fitted"})
        f["y"] = f[["unique_id", "ds"]].merge(df, on=["unique_id", "ds"], how="left")["y"].values
        out_fitted[m] = f
    say("Done", 1.0)
    return ForecastResult(forecasts=merged.sort_values(["unique_id", "ds"]).reset_index(drop=True),
                          fitted=out_fitted, notes=notes, errors=errors)
