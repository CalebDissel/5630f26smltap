"""
codegen.py
"Show me the code": turn the current settings into a standalone script that
reproduces the back-test with the Nixtla libraries directly (no app code needed),
ready to paste into a notebook.
"""

from __future__ import annotations

from core.backtest import default_input_size
from core.config import ForecastConfig
from core.data_loader import PreparedData
from full_pipeline.df_mlforecast import ML_MODELS, build_feature_spec

_ML_IMPORTS = {
    "lightgbm": ("from lightgbm import LGBMRegressor",
                 "LGBMRegressor(n_estimators={n}, learning_rate=0.05, min_child_samples=5, random_state={seed}, verbose=-1)"),
    "xgboost": ("from xgboost import XGBRegressor",
                "XGBRegressor(n_estimators={n}, learning_rate=0.05, max_depth=6, random_state={seed})"),
    "random_forest": ("from sklearn.ensemble import RandomForestRegressor",
                      "RandomForestRegressor(n_estimators={n}, min_samples_leaf=2, random_state={seed})"),
    "ridge": ("from sklearn.linear_model import Ridge", "Ridge(alpha=1.0)"),
}

_SF = {
    "seasonal_naive": "SeasonalNaive(season_length={sl})",
    "naive": "Naive()",
    "rw_drift": "RandomWalkWithDrift()",
    "auto_arima": "AutoARIMA(season_length={sl})",
    "auto_ets": "AutoETS(season_length={sl})",
    "auto_theta": "AutoTheta(season_length={sl})",
    "mstl": "MSTL(season_length={sl}, trend_forecaster=AutoETS(model='ZZN'))",
}

_NF = {"lstm": "LSTM", "gru": "GRU", "mlp": "MLP", "nhits": "NHITS", "nbeats": "NBEATS"}


def generate_script(cfg: ForecastConfig, data: PreparedData, csv_name: str = "your_data.csv") -> str:
    sl, freq, h = data.season_length, data.freq, cfg.h
    step = cfg.effective_step()
    strategies = cfg.strategies()
    levels = list(cfg.levels)
    lines = [
        '"""Back-test reproduced from the Nixtla Forecast Studio settings."""',
        "import pandas as pd",
        "from statsforecast import StatsForecast",
    ]
    sf_names = sorted({_SF[k].split("(")[0] for k in cfg.stats_models if k in _SF} | {"SeasonalNaive"}
                      | ({"ARIMA"} if "arima" in cfg.stats_models else set()) | ({"AutoETS"} if "mstl" in cfg.stats_models else set()))
    lines.append(f"from statsforecast.models import {', '.join(sf_names)}")
    if cfg.ml_models:
        lines += ["from mlforecast import MLForecast", "from mlforecast.lag_transforms import RollingMean",
                  "from mlforecast.target_transforms import Differences, LocalStandardScaler", "from mlforecast.utils import PredictionIntervals"]
        lines += sorted({_ML_IMPORTS[k][0] for k in cfg.ml_models if k in _ML_IMPORTS})
    if cfg.nn_models:
        lines += ["from neuralforecast import NeuralForecast",
                  f"from neuralforecast.models import {', '.join(_NF[k] for k in cfg.nn_models)}",
                  "from neuralforecast.losses.pytorch import MAE, MQLoss"]
    lines += [
        "",
        "# 1. Data in Nixtla's long format: unique_id, ds, y",
        f"df = pd.read_csv('{csv_name}')",
        f"df = df.rename(columns={{'{cfg.date_col or 'date'}': 'ds', '{cfg.target_col or 'value'}': 'y'}})",
        "df['ds'] = pd.to_datetime(df['ds'])",
        f"df['unique_id'] = {repr('series_1') if not cfg.id_col else f'df[{cfg.id_col!r}]'}",
        "df = df[['unique_id', 'ds', 'y']].sort_values(['unique_id', 'ds'])",
    ]
    if cfg.transform == "log":
        lines += ["import numpy as np", "df['y'] = np.log1p(df['y'])  # remember np.expm1() on the forecasts"]
    lines += [
        "",
        f"H, N_WINDOWS, STEP = {h}, {cfg.n_windows}, {step}   # horizon, rolling windows, periods between cutoffs",
        f"LEVELS = {levels}",
        "",
        "# 2. StatsForecast: classical models",
    ]
    sf_models = [_SF[k].format(sl=sl) for k in cfg.stats_models if k in _SF]
    if "seasonal_naive" not in cfg.stats_models:
        sf_models.insert(0, f"SeasonalNaive(season_length={sl})")
    if "arima" in cfg.stats_models:
        sf_models.append(f"ARIMA(order={tuple(cfg.arima_order)}, season_length={sl}, "
                         f"seasonal_order={tuple(cfg.arima_seasonal_order)})")
    lines += [
        f"sf = StatsForecast(models=[{', '.join(sf_models)}], freq='{freq}')",
        f"cv = sf.cross_validation(df=df, h=H, n_windows=N_WINDOWS, step_size=STEP, level=LEVELS, refit={cfg.refit})",
    ]
    if cfg.ml_models:
        spec = build_feature_spec(sl, freq, cfg.ml_n_lags, cfg.ml_rolling, cfg.ml_date_features, cfg.ml_differencing,
                                  scale=cfg.ml_scale if cfg.ml_scale is not None else data.n_series > 1)
        diffs = {"none": [], "first": [1], "seasonal": [sl], "both": [1, sl]}[cfg.ml_differencing]
        ml_strats = strategies["ml"]
        lines += ["", "# 3. MLForecast: models on lag features (one shared feature table for all models)",
                  "#    recursive: one model, its forecasts fed back as lags; direct: max_horizon=H trains one model per step"]
        for st in ml_strats:
            sfx = {"recursive": "-rec", "direct": "-dir"}[st] if len(ml_strats) > 1 else ""
            ml = ", ".join(f"'{ML_MODELS[k]['alias']}{sfx}': " + _ML_IMPORTS[k][1].format(n=cfg.ml_n_estimators, seed=cfg.seed)
                           for k in cfg.ml_models if k in _ML_IMPORTS)
            var = f"cv_ml_{st[:3]}"
            lines += [
                "mlf = MLForecast(",
                f"    models={{{ml}}},",
                f"    freq='{freq}',",
                f"    lags={spec['lags']},",
                f"    lag_transforms={{1: [{', '.join(f'RollingMean(window_size={w})' for w in spec['rolling_windows'])}]}},",
                f"    date_features={spec['date_features']},",
                f"    target_transforms={([f'Differences({diffs})'] if diffs else []) + (['LocalStandardScaler()'] if spec['scale'] else [])},".replace("'", ""),
                ")",
                f"{var} = mlf.cross_validation(df=df, n_windows=N_WINDOWS, h=H, step_size=STEP, refit={cfg.refit},"
                + (" max_horizon=H," if st == "direct" else ""),
                "                             prediction_intervals=PredictionIntervals(n_windows=2, h=H), level=LEVELS)",
                f"cv = cv.merge({var}.drop(columns='y'), on=['unique_id', 'ds', 'cutoff'])",
            ]
    if cfg.nn_models:
        input_size = cfg.nn_input_size or default_input_size(h, sl, data.min_length, h + step * (cfg.n_windows - 1))
        hs = cfg.nn_hidden
        ctor = {
            "lstm": f"LSTM(**common, encoder_n_layers=1, encoder_hidden_size={hs}, decoder_hidden_size={hs}, alias=f'LSTM{{suffix}}#s{{s}}')",
            "gru": f"GRU(**common, encoder_n_layers=1, encoder_hidden_size={hs}, decoder_hidden_size={hs}, alias=f'GRU{{suffix}}#s{{s}}')",
            "mlp": f"MLP(**common, num_layers=2, hidden_size={hs * 2}, alias=f'MLP{{suffix}}#s{{s}}')",
            "nhits": f"NHITS(**common, mlp_units=[[{hs * 2}, {hs * 2}]] * 3, alias=f'NHITS{{suffix}}#s{{s}}')",
            "nbeats": f"NBEATS(**common, stack_types=['identity', 'trend', 'seasonality'], mlp_units=[[{hs * 2}, {hs * 2}]] * 3, alias=f'NBEATS{{suffix}}#s{{s}}')",
        }
        loss = "MQLoss(level=LEVELS)" if levels else "MAE()"
        nn_strats = strategies["nn"]
        lines += [
            "",
            "# 4. Networks: every model x strategy x seed. Each refit starts from the network's initial weights",
            "#    (NeuralForecast.cross_validation would warm-start from the previous window instead).",
            "import copy",
            "from utilsforecast.processing import backtest_splits",
            f"SEEDS = {cfg.seed_list()}",
            "",
            "def build_nets(h_out, suffix):",
            "    nets = []",
            "    for s in SEEDS:",
            f"        common = dict(h=h_out, input_size={input_size}, loss={loss}, max_steps={cfg.nn_max_steps}, "
            f"learning_rate={cfg.nn_lr}, scaler_type='robust', random_seed=s, batch_size=32)",
            f"        nets += [{', '.join(ctor[k] for k in cfg.nn_models)}]",
            "    return nets",
            "",
            "def backtest_nets(models, recursive):",
            "    out = []",
            "    for m in models:",
            "        name, nf, rows = m.alias, None, []",
            f"        for i, (cutoffs, train, _) in enumerate(backtest_splits(df, n_windows=N_WINDOWS, h=H, id_col='unique_id', "
            f"time_col='ds', freq='{freq}', step_size=STEP)):",
            f"            if nf is None or {cfg.refit}:",
            f"                nf = NeuralForecast(models=[copy.deepcopy(m)], freq='{freq}')",
            "                nf.fit(train)",
            "            if not recursive:               # multi-output: all H steps in one pass",
            "                path = nf.predict(df=train)",
            "            else:                           # recursive: one-step network fed its own median H times",
            "                hist, steps = train[['unique_id', 'ds', 'y']], []",
            "                for _ in range(H):",
            "                    p = nf.predict(df=hist).rename(columns={name + '-median': name})[['unique_id', 'ds', name]]",
            "                    steps.append(p)",
            "                    hist = pd.concat([hist, p.rename(columns={name: 'y'})])",
            "                path = pd.concat(steps)",
            "            rows.append(path.rename(columns=lambda c: c.replace('-median', '')).merge(cutoffs, on='unique_id'))",
            "        out.append(pd.concat(rows))",
            "    res = out[0]",
            "    for o in out[1:]:",
            "        res = res.merge(o, on=['unique_id', 'ds', 'cutoff'])",
            "    return res",
            "",
        ]
        for st in nn_strats:
            sfx = {"recursive": "-rec", "direct": "-MO"}[st] if len(nn_strats) > 1 else ""
            h_out = "1" if st == "recursive" else "H"
            lines.append(f"cv = cv.merge(backtest_nets(build_nets({h_out}, '{sfx}'), recursive={st == 'recursive'}), "
                         "on=['unique_id', 'ds', 'cutoff'])")
    lines += [
        "",
        "# 5. Score every model on every window",
        "from functools import partial",
        "from utilsforecast.evaluation import evaluate",
        "from utilsforecast.losses import mae, rmse, mase",
        "models = [c for c in cv.columns if c not in ('unique_id', 'ds', 'cutoff', 'y') and '-lo-' not in c and '-hi-' not in c]",
        f"scores = evaluate(cv, metrics=[mae, rmse, partial(mase, seasonality={sl})], models=models, train_df=df)",
        "per_run = scores.groupby('metric')[models].mean().T   # one row per model (and per network seed)",
        "per_run['model'] = per_run.index.str.split('#s').str[0]",
        "board = per_run.groupby('model')[['mae', 'rmse', 'mase']].mean().sort_values('mase')",
        "print(board)                                           # a network's score = the mean over its seeds",
        "seeds = per_run[per_run.index.str.contains('#s')]",
        "if len(seeds):",
        "    print(seeds.groupby('model')['mase'].describe())   # count, mean, std, min, quartiles, max",
        "# (the app computes MASE per window with that window's own training data; this one-line version",
        "#  uses the full series for MASE's scale, so the numbers differ slightly)",
    ]
    return "\n".join(lines) + "\n"
