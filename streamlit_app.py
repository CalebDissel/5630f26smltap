"""
Nixtla Forecast Studio
A Streamlit app that back-tests StatsForecast, MLForecast and NeuralForecast models
side by side on any CSV, ranks them honestly, and explains what the numbers mean.

This file is ONLY the user interface. The forecasting lives in full_pipeline/
(the course's three Nixtla modules, extended) and core/ (data, back-test, metrics, EDA).

Run locally:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import io
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

from core import eda
from core.backtest import default_input_size, run_backtest, run_forecast, run_seed_study
from core.codegen import generate_script
from core.config import ForecastConfig
from core.data_loader import (MISSING_METHODS, DataError, backtest_requirements, date_candidates,
                              filter_date_range, id_candidates, numeric_candidates, prepare_series, read_csv)
from core.diagnostics import residual_report
from core.narrative import llm_summary, rule_based_summary
from core.samples import available_samples, sample_path
from core.transforms import TRANSFORMS, check_transform
from full_pipeline.df_mlforecast import ML_MODELS, MLF_DOCS
from full_pipeline.df_statsforecast import STATS_MODELS
from ui import jobs, plots

st.set_page_config(page_title="Nixtla Forecast Studio", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

# Network model metadata without importing PyTorch at startup (keeps the app light until it's needed)
NEURAL_MODELS = {
    "lstm": ("LSTM", "Long short-term memory network: gates decide what to remember across time steps."),
    "gru": ("GRU", "A lighter LSTM with two gates. Often as accurate, faster to train."),
    "mlp": ("MLP", "Feed-forward network on the last input_size values. No notion of order beyond the window."),
    "nhits": ("NHITS", "Stacks of MLPs, each forecasting at a different time scale, added together."),
    "nbeats": ("NBEATS", "Trend + seasonality stacks that output polynomial and Fourier curves."),
}
NF_DOCS = "https://nixtlaverse.nixtla.io/neuralforecast/models.{}.html"
METRIC_HELP = {
    "MASE": "Mean Absolute Scaled Error: MAE ÷ the in-sample MAE of a seasonal-naive forecast. "
            "< 1 beats 'same as last season'. Scale-free, so it's fair across series. Default ranking.",
    "MAE": "Mean Absolute Error, in the data's units.",
    "RMSE": "Root Mean Squared Error: like MAE but big misses count more.",
    "MAPE": "Mean Absolute Percentage Error (%). Undefined when actuals are 0; inflated when they're small.",
    "sMAPE": "Symmetric MAPE (%), bounded at 200%. Less explosive than MAPE near zero.",
}

# ---------------------------------------------------------------------------
# Session state: every setting has a widget key, so a saved JSON config can set them all
# ---------------------------------------------------------------------------
DEFAULT = ForecastConfig()
WIDGET_FIELDS = ["h", "n_windows", "step_size", "refit", "levels", "rank_by", "transform", "stats_models",
                 "arima_order", "arima_seasonal_order", "ml_models", "ml_strategy", "ml_n_lags", "ml_differencing",
                 "ml_date_features", "ml_n_estimators", "nn_models", "nn_strategy", "nn_input_size", "nn_max_steps",
                 "nn_hidden", "nn_lr", "seed", "missing"]


def init_state() -> None:
    # widgets can't hold None: 0 means "automatic" for lags / input size, and step defaults to h
    none_as = {"step_size": DEFAULT.h, "nn_input_size": 0, "ml_n_lags": 0}
    for f in WIDGET_FIELDS:
        v = getattr(DEFAULT, f)
        st.session_state.setdefault(f"w_{f}", none_as.get(f, v) if v is None else v)
    st.session_state.setdefault("bt", None)
    st.session_state.setdefault("fc", None)
    st.session_state.setdefault("seed_runs", None)
    st.session_state.setdefault("data_sig", None)


def apply_config_upload() -> None:
    """Callback: runs before the rerun, so it may set widget state freely."""
    up = st.session_state.get("cfg_upload")
    if up is None:
        return
    try:
        cfg = ForecastConfig.from_json(up.getvalue().decode("utf-8"))
    except Exception as e:
        st.session_state["cfg_msg"] = ("error", f"Couldn't load that configuration: {e}")
        return
    for f in WIDGET_FIELDS:
        v = getattr(cfg, f)
        if f in ("step_size",) and v is None:
            v = cfg.h
        if f in ("nn_input_size", "ml_n_lags") and v is None:
            v = 0
        st.session_state[f"w_{f}"] = v
    for col in ("date_col", "target_col", "id_col"):
        st.session_state[f"pending_{col}"] = getattr(cfg, col)
    st.session_state["pending_range"] = (cfg.start, cfg.end)
    st.session_state["cfg_just_loaded"] = True
    st.session_state["cfg_msg"] = ("success", "Configuration loaded. Settings below now match the file.")


def current_config(cols: dict, date_range: tuple) -> ForecastConfig:
    ss = st.session_state
    return ForecastConfig(
        date_col=cols.get("date"), target_col=cols.get("target"), id_col=cols.get("id"),
        missing=ss.w_missing, start=str(date_range[0]) if date_range[0] else None,
        end=str(date_range[1]) if date_range[1] else None, transform=ss.w_transform,
        h=int(ss.w_h), n_windows=int(ss.w_n_windows), step_size=int(ss.w_step_size), refit=bool(ss.w_refit),
        levels=sorted(int(x) for x in ss.w_levels), rank_by=ss.w_rank_by,
        stats_models=list(ss.w_stats_models), arima_order=list(ss.w_arima_order),
        arima_seasonal_order=list(ss.w_arima_seasonal_order),
        ml_models=list(ss.w_ml_models), ml_strategy=ss.w_ml_strategy,
        ml_n_lags=int(ss.w_ml_n_lags) or None, ml_differencing=ss.w_ml_differencing,
        ml_date_features=bool(ss.w_ml_date_features), ml_n_estimators=int(ss.w_ml_n_estimators),
        nn_models=list(ss.w_nn_models), nn_strategy=ss.w_nn_strategy,
        nn_input_size=int(ss.w_nn_input_size) or None, nn_max_steps=int(ss.w_nn_max_steps),
        nn_hidden=int(ss.w_nn_hidden), nn_lr=float(ss.w_nn_lr), seed=int(ss.w_seed),
    )


@st.cache_data(show_spinner=False)
def load_raw(source: str, upload_bytes: bytes | None) -> pd.DataFrame:
    if source == "upload":
        return read_csv(io.BytesIO(upload_bytes))
    return read_csv(str(sample_path(source)))


@st.cache_data(show_spinner=False)
def cached_prepare(raw: pd.DataFrame, date_col, target_col, id_col, missing, schema: int = 2):
    # schema: bump when PreparedData gains fields, so old cached copies are never returned
    return prepare_series(raw, date_col, target_col, id_col, missing=missing)


@st.cache_data(show_spinner=False)
def cached_eda(y: pd.Series, season_length: int):
    decomp = eda.stl_decompose(y, season_length)
    return decomp, eda.strength(decomp), eda.autocorrelation(y, max(2 * season_length, 24)), eda.stationarity(y)


def series_picker(container, label: str, uids: list, key: str):
    """Series selector that opens on the dataset's focus series (e.g. Mathematics) when there is one."""
    if len(uids) == 1:
        return uids[0]
    focus = meta.get("focus")
    return container.selectbox(label, uids, index=uids.index(focus) if focus in uids else 0, key=key)


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", theme=None)


def wide_range(df: pd.DataFrame) -> bool:
    """True when the values span > ~1.5 orders of magnitude: a log axis then shows the shape far better."""
    y = df["y"][df["y"] > 0]
    return len(y) > 0 and y.max() / max(y.min(), 1e-9) > 30


def fmt_table(df: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    out = df.copy()
    for c in out.select_dtypes("number").columns:
        if c != "Rank":
            out[c] = out[c].round(digits)
    return out


init_state()
WATCH: list = []   # (placeholder, job, label) for runs still going; watched at the end of the script

# ===========================================================================
# Sidebar: data source + configuration save/load
# ===========================================================================
samples = available_samples()
with st.sidebar:
    st.header("📈 Forecast Studio")
    st.caption("StatsForecast · MLForecast · NeuralForecast, back-tested side by side.")
    source_labels = {k: v["label"] for k, v in samples.items()} | {"upload": "Upload your own CSV"}
    source = st.radio("Data", list(source_labels), format_func=source_labels.get, key="w_source")
    upload = None
    if source == "upload":
        upload = st.file_uploader("CSV file", type=["csv", "txt"], key="w_upload",
                                  help="One row per date. Needs a date column and a numeric column; an optional "
                                       "text column can label several series (a 'unique_id').")

    st.divider()
    st.subheader("Configuration")
    msg = st.session_state.pop("cfg_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])
    st.file_uploader("Load a saved configuration (.json)", type=["json"], key="cfg_upload",
                     on_change=apply_config_upload)
    cfg_slot = st.empty()   # the download button is filled in once the current settings are known

    st.divider()
    st.caption("Built on Dr. Pedram Jahangiry's DATA 5630 Nixtla template · "
               "[Nixtla docs](https://nixtlaverse.nixtla.io)")

# ===========================================================================
# Load + prepare data (errors are shown in the Data tab, never as a crash)
# ===========================================================================
raw, data, data_error, cols = None, None, None, {}
meta = samples.get(source, {})
try:
    if source == "upload":
        if upload is not None:
            raw = load_raw("upload", upload.getvalue())
    else:
        raw = load_raw(source, None)
except DataError as e:
    data_error = str(e)
except Exception as e:  # anything unexpected while reading still gets a readable message
    data_error = f"That file couldn't be read: {e}"

st.title("Nixtla Forecast Studio")
st.caption("Upload a time series, explore it, back-test classical, machine-learning and deep-learning models "
           "on the same rolling windows, and see which one you should actually trust.")

tab_data, tab_eda, tab_models, tab_results, tab_fc, tab_diag, tab_code, tab_about = st.tabs(
    ["📄 Data", "🔍 Explore", "⚙️ Models", "🏁 Back-test results", "🔮 Forecast", "🩺 Diagnostics",
     "🧾 Code", "ℹ️ About"])

# ---------------------------------------------------------------------------
# DATA TAB
# ---------------------------------------------------------------------------
with tab_data:
    if raw is None and data_error is None:
        st.info("Upload a CSV in the sidebar, or pick one of the built-in datasets.")
    if data_error:
        st.error(data_error)
    if raw is not None:
        if meta.get("about"):
            st.markdown(f"**About this dataset.** {meta['about']}")
        dcands = date_candidates(raw)
        if not dcands:
            st.error("No column in this file looks like dates (e.g. 2024-01-31, 01/31/2024, Jan 2024, or a year). "
                     "Add a date column and upload again.")
        else:
            ncands = numeric_candidates(raw, exclude=dcands)
            if not ncands:
                st.error("No numeric column found besides the dates. The target must be numbers.")
            else:
                c1, c2, c3, c4 = st.columns(4)

                def pick(container, label, options, default, key, **kw):
                    """A selectbox that keeps a valid value when the dataset (and so the options) change."""
                    pending = st.session_state.pop(f"pending_{key}", None)
                    if pending in options:
                        st.session_state[f"w_{key}"] = pending
                    if st.session_state.get(f"w_{key}") not in options:
                        st.session_state[f"w_{key}"] = default if default in options else options[0]
                    return container.selectbox(label, options, key=f"w_{key}", **kw)

                cols["date"] = pick(c1, "Date column", dcands, meta.get("date_col"), "date_col")
                cols["target"] = pick(c2, "Target (what to forecast)", ncands, meta.get("target_col"), "target_col")
                id_opts = ["(single series)"] + id_candidates(raw, exclude=[cols["date"], cols["target"]])
                chosen_id = pick(c3, "Series ID (optional)", id_opts, meta.get("id_col") or "(single series)", "id_col",
                                 help="For panel data: a column naming each series. All series are modeled together "
                                      "(one global ML/neural model; one classical model per series).")
                cols["id"] = None if chosen_id == "(single series)" else chosen_id
                c4.selectbox("Missing periods", list(MISSING_METHODS), format_func=MISSING_METHODS.get,
                             key="w_missing", help="Nixtla needs every period present. Gaps are filled this way, "
                                                   "and the report below says how many.")
                try:
                    full = cached_prepare(raw, cols["date"], cols["target"], cols["id"], st.session_state.w_missing)
                except DataError as e:
                    st.error(str(e))
                    full = None

                if full is not None:
                    # date-range filter: e.g. train only on the post-ChatGPT regime
                    lo, hi = full.df["ds"].min().date(), full.df["ds"].max().date()
                    pending = st.session_state.pop("pending_range", None)
                    if pending and pending[0]:
                        st.session_state["w_range"] = (max(lo, pd.Timestamp(pending[0]).date()),
                                                       min(hi, pd.Timestamp(pending[1] or hi).date()))
                    if "w_range" not in st.session_state or st.session_state.get("range_bounds") != (lo, hi):
                        st.session_state["w_range"] = (lo, hi)
                        st.session_state["range_bounds"] = (lo, hi)
                    rng = st.slider("Date range to use", min_value=lo, max_value=hi, key="w_range",
                                    help="Everything outside this range is ignored by every tab. Narrow it to "
                                         "model only one regime (e.g. after a structural break).")
                    try:
                        data = filter_date_range(full, rng[0] if rng[0] > lo else None, rng[1] if rng[1] < hi else None)
                    except DataError as e:
                        st.error(str(e))
                        data = None

                if data is not None:
                    sig = (source, cols["date"], cols["target"], cols["id"], data.freq)
                    if st.session_state.data_sig != sig:
                        # new dataset: horizon & step follow its frequency; old results no longer apply
                        if not st.session_state.pop("cfg_just_loaded", False):
                            st.session_state.w_h = data.default_h
                            st.session_state.w_step_size = data.default_h
                            # a built-in dataset can suggest its own starting settings
                            for k, v in meta.get("defaults", {}).items():
                                st.session_state[f"w_{k}"] = v
                            if "h" in meta.get("defaults", {}):
                                st.session_state.w_step_size = meta["defaults"]["h"]
                        st.session_state.data_sig = sig
                        st.session_state.bt = st.session_state.fc = st.session_state.seed_runs = None
                        st.session_state.bt_job = st.session_state.fc_job = st.session_state.seed_job = None

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Frequency", data.freq_label, help=f"pandas alias '{data.freq}'")
                    m2.metric("Season length", data.season_length)
                    m3.metric("Series", data.n_series)
                    m4.metric("Periods (shortest series)", data.min_length)
                    for w in getattr(data, "warnings", []):  # tolerate an object from an older module version
                        st.warning(w)
                    with st.expander("What was done to the data", expanded=bool(len(data.report) > 1)):
                        for line in data.report:
                            st.markdown(f"- {line}")
                    log_data = st.toggle("Log scale", value=wide_range(data.df), key="data_log",
                                         help="Equal steps on a log axis are equal percentage changes, so small and "
                                              "large series (or a collapse) stay readable on one chart.")
                    show(plots.series_chart(data.df, title=f"{cols['target']} over time",
                                            events=meta.get("events"), y_label=cols["target"], log_y=log_data))
                    if data.n_series > 1:
                        st.dataframe(fmt_table(eda.describe_series(data.df), 1), width="stretch")
                    with st.expander("Raw data (first 200 rows)"):
                        st.dataframe(raw.head(200), width="stretch")

# Settings snapshot for the sidebar download button
date_range = (st.session_state.get("w_range", (None, None)) if data is not None else (None, None))
if data is not None:
    lo_hi = st.session_state.get("range_bounds", (None, None))
    date_range = (date_range[0] if date_range[0] != lo_hi[0] else None,
                  date_range[1] if date_range[1] != lo_hi[1] else None)

# ---------------------------------------------------------------------------
# EXPLORE TAB
# ---------------------------------------------------------------------------
with tab_eda:
    if data is None:
        st.info("Load data in the Data tab first.")
    else:
        uids = list(data.df["unique_id"].unique())
        uid = series_picker(st, "Series", uids, "eda_uid")
        s = data.df[data.df["unique_id"] == uid].set_index("ds")["y"]
        decomp, strg, ac, stat = cached_eda(s, data.season_length)

        st.subheader("Is it stationary?")
        k1, k2, k3 = st.columns([1, 1, 2])
        k1.metric("ADF p-value", f"{stat['adf_p']:.3f}", help="H0: unit root (non-stationary). p < 0.05 → stationary.")
        k2.metric("KPSS p-value", f"{stat['kpss_p']:.3f}", help="H0: stationary. p < 0.05 → non-stationary. "
                                                                "(KPSS reports p only between 0.01 and 0.10.)")
        k3.markdown(f"**Verdict: {stat['verdict']}**  \n{stat['advice']}")

        st.subheader("Trend and seasonality")
        if decomp is None:
            st.info("Not enough data (or no seasonal period) for an STL decomposition: it needs two full seasons.")
        else:
            a, b = st.columns(2)
            a.metric("Trend strength", f"{strg['trend']:.2f}", help="0 = no trend, 1 = trend dominates the noise.")
            b.metric("Seasonal strength", f"{strg['seasonal']:.2f}",
                     help="0 = no seasonality, 1 = the seasonal pattern dominates the noise. Above ~0.6 a seasonal "
                          "model (or seasonal lags) should clearly beat a non-seasonal one.")
            show(plots.stl_chart(decomp))
        prof = eda.seasonal_profile(data.df[data.df["unique_id"] == uid], data.freq)
        if prof is not None and prof["year"].nunique() > 1:
            show(plots.seasonal_chart(prof))

        st.subheader("Autocorrelation")
        st.caption("ACF: correlation with each past lag. PACF: the same, after removing the shorter lags' effect. "
                   "A slowly fading ACF means non-stationary; a PACF that cuts off after lag p suggests AR(p).")
        a, b = st.columns(2)
        with a:
            show(plots.acf_chart(ac, "acf", data.season_length))
        with b:
            show(plots.acf_chart(ac, "pacf", data.season_length))

        st.subheader("Try a transformation")
        t1, t2 = st.columns(2)
        tm = t1.selectbox("Transform", list(TRANSFORMS), format_func=TRANSFORMS.get, key="eda_tf")
        dm = t2.selectbox("Differencing", [0, 1, 2], key="eda_diff",
                          format_func={0: "None", 1: "First difference", 2: "First + seasonal difference"}.get)
        problem = check_transform(data.df[data.df["unique_id"] == uid], tm)
        if problem:
            st.warning(problem)
        else:
            show(plots.transform_chart(s, eda.transform_preview(s, tm, dm, data.season_length),
                                       f"{TRANSFORMS[tm].split(':')[0]}" + (f", differenced ×{dm}" if dm else "")))
            st.caption("To model on a transformed scale, choose it under Models → Back-test settings. "
                       "Forecasts are transformed back before scoring, so metrics stay in the original units.")

# ---------------------------------------------------------------------------
# MODELS TAB
# ---------------------------------------------------------------------------
with tab_models:
    if data is None:
        st.info("Load data in the Data tab first.")
    else:
        st.subheader("Back-test settings")
        st.caption("A rolling-origin back-test: train up to a cutoff, forecast the next h periods, score, move the "
                   "cutoff forward, repeat. Several windows give a spread of errors instead of one lucky number.")
        b1, b2, b3, b4 = st.columns(4)
        b1.number_input("Horizon h (periods ahead)", 1, 260, key="w_h")
        b2.slider("Windows", 1, 10, key="w_n_windows")
        b3.number_input("Step between cutoffs", 1, 260, key="w_step_size",
                        help="Equal to h → windows don't overlap. Smaller → more, overlapping windows.")
        b4.selectbox("Rank models by", list(METRIC_HELP), key="w_rank_by", help=METRIC_HELP["MASE"])
        b5, b6, b7, b8 = st.columns(4)
        b5.toggle("Retrain at every cutoff", key="w_refit",
                  help="On: each window's models learn from all data up to that cutoff (honest, slower). "
                       "Off: train once on the first window and slide forward.")
        b6.multiselect("Prediction intervals", [50, 80, 90, 95, 99], key="w_levels")
        b7.selectbox("Transform y before modeling", list(TRANSFORMS), key="w_transform",
                     format_func=lambda k: TRANSFORMS[k].split(":")[0])
        b8.number_input("Random seed", 0, 10_000, key="w_seed")
        tproblem = check_transform(data.df, st.session_state.w_transform)
        if tproblem:
            st.warning(tproblem)

        st.subheader("Models")
        cs, cm, cn = st.columns(3)
        with cs:
            st.markdown("**StatsForecast** · classical")
            st.multiselect("Models", list(STATS_MODELS), key="w_stats_models",
                           format_func=lambda k: STATS_MODELS[k]["label"], label_visibility="collapsed")
            if "arima" in st.session_state.w_stats_models:
                st.caption("Custom ARIMA (p, d, q)(P, D, Q)")
                o = st.session_state.w_arima_order
                so = st.session_state.w_arima_seasonal_order
                r1 = st.columns(3)
                p = r1[0].number_input("p", 0, 5, int(o[0]), key="ar_p")
                d = r1[1].number_input("d", 0, 2, int(o[1]), key="ar_d")
                q = r1[2].number_input("q", 0, 5, int(o[2]), key="ar_q")
                r2 = st.columns(3)
                P = r2[0].number_input("P", 0, 2, int(so[0]), key="ar_P")
                D = r2[1].number_input("D", 0, 1, int(so[1]), key="ar_D")
                Q = r2[2].number_input("Q", 0, 2, int(so[2]), key="ar_Q")
                st.session_state.w_arima_order = [p, d, q]
                st.session_state.w_arima_seasonal_order = [P, D, Q]
        with cm:
            st.markdown("**MLForecast** · machine learning")
            st.multiselect("Models", [k for k, v in ML_MODELS.items() if v["available"]], key="w_ml_models",
                           format_func=lambda k: ML_MODELS[k]["label"], label_visibility="collapsed")
            st.radio("Strategy", ["recursive", "direct"], key="w_ml_strategy", horizontal=True,
                     format_func={"recursive": "Recursive (1 model, fed back)", "direct": "Direct (h models)"}.get)
            st.selectbox("Difference the target", ["none", "first", "seasonal", "both"], key="w_ml_differencing",
                         help="Trees can't predict outside the range they saw. Differencing makes them predict "
                              "changes instead of levels, so trends carry forward.")
            st.number_input("Number of lags (0 = one season)", 0, 104, key="w_ml_n_lags")
            st.toggle("Calendar features (month, …)", key="w_ml_date_features")
            st.number_input("Trees (estimators)", 50, 2000, step=50, key="w_ml_n_estimators")
        with cn:
            st.markdown("**NeuralForecast** · deep learning")
            st.multiselect("Models", list(NEURAL_MODELS), key="w_nn_models",
                           format_func=lambda k: NEURAL_MODELS[k][0], label_visibility="collapsed")
            st.radio("Strategy", ["multi_output", "recursive"], key="w_nn_strategy", horizontal=True,
                     format_func={"multi_output": "Multi-output (h at once)", "recursive": "Recursive (LSTM/GRU)"}.get)
            held = int(st.session_state.w_h) + int(st.session_state.w_step_size) * (int(st.session_state.w_n_windows) - 1)
            auto_in = default_input_size(int(st.session_state.w_h), data.season_length, data.min_length, held)
            st.number_input(f"Input size (0 = auto, {auto_in})", 0, 520, key="w_nn_input_size",
                            help="How many past periods each network sees.")
            st.number_input("Training steps", 50, 3000, step=50, key="w_nn_max_steps")
            st.select_slider("Hidden size", [16, 32, 64, 128, 256], key="w_nn_hidden")
            st.select_slider("Learning rate", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], key="w_nn_lr",
                             format_func=lambda v: f"{v:g}")

        n_s, n_m, n_n = (len(st.session_state.w_stats_models), len(st.session_state.w_ml_models),
                         len(st.session_state.w_nn_models))
        if n_s + n_m + n_n == 0:
            st.warning("Pick at least one model.")

        with st.expander("📚 What each model does (with documentation links)"):
            st.markdown("**StatsForecast**")
            for k, v in STATS_MODELS.items():
                st.markdown(f"- [{v['label']}]({v['docs']}): {v['about']}")
            st.markdown(f"**MLForecast** ([library docs]({MLF_DOCS}))")
            for k, v in ML_MODELS.items():
                st.markdown(f"- [{v['label']}]({v['docs']}): {v['about']}")
            st.markdown("**NeuralForecast**")
            for k, (label, about) in NEURAL_MODELS.items():
                st.markdown(f"- [{label}]({NF_DOCS.format(k)}): {about}")

        cfg = current_config(cols, date_range)
        problem = backtest_requirements(data.min_length, cfg.h, cfg.n_windows, cfg.effective_step(),
                                        data.season_length, (cfg.nn_input_size or auto_in) if cfg.nn_models else 0)
        if problem:
            st.error(problem)
        run = st.button("▶ Run back-test", type="primary", disabled=bool(problem) or (n_s + n_m + n_n == 0))
        st.caption("Takes about 1–2 minutes on Streamlit Cloud. It runs on the server, so you can switch tabs, "
                   "change a setting or even close the page: the results are saved and waiting when you come back. "
                   "Re-running the same settings is instant.")
        bt_slot = st.empty()
        bt_key = jobs.job_key("backtest", data.df, data.freq, cfg.to_json())
        if run:
            jobs.start(bt_key, lambda p, d=data, c=cfg: run_backtest(d, c, progress=p), cfg=cfg)
            st.session_state.bt_job = bt_key
        elif not st.session_state.get("bt_job") and st.session_state.bt is None and jobs.get(bt_key):
            st.session_state.bt_job = bt_key   # these exact settings already ran (or are running) on the server
        job = jobs.get(st.session_state.get("bt_job"))
        if job is not None:
            if job["status"] == "running":
                WATCH.append((bt_slot, job, "Back-test"))
            elif job["status"] == "done":
                res = job["result"]
                if (st.session_state.bt or {}).get("key") != job["key"]:
                    st.session_state.bt = {"result": res, "cfg": job["cfg"], "key": job["key"]}
                    st.session_state.fc = st.session_state.seed_runs = None
                    st.session_state.fc_job = st.session_state.seed_job = None
                bt_slot.success(f"Done: {len(res.models)} models scored in {jobs.elapsed(job):.0f}s. "
                                "Open the Back-test results tab.")
            else:
                err = job["error"]
                bt_slot.error(str(err) if isinstance(err, DataError) else f"The back-test failed: {err}")
                if not isinstance(err, DataError):
                    with st.expander("Technical details"):
                        st.code(job.get("trace", ""))
                st.session_state.bt_job = None

# Sidebar: save the current configuration (now that every widget exists)
if data is not None:
    cfg_slot.download_button("💾 Save this configuration", current_config(cols, date_range).to_json(),
                             file_name="forecast_config.json", mime="application/json")

# ---------------------------------------------------------------------------
# RESULTS TAB
# ---------------------------------------------------------------------------
bt = st.session_state.bt
with tab_results:
    if bt is None:
        st.info("Run a back-test from the Models tab.")
    else:
        res, rcfg = bt["result"], bt["cfg"]
        if data is not None and current_config(cols, date_range) != rcfg:
            st.caption("⚠️ Settings have changed since this run. Re-run from the Models tab to update.")
        for lib, err in res.errors.items():
            st.error(f"**{lib} failed**, so its models are missing from the board. {err}")
        colors = plots.model_colors(res.models)
        board = res.leaderboard
        rank_by = rcfg.rank_by if rcfg.rank_by in board.columns else "MAE"

        st.subheader("What the back-test says")
        for line in rule_based_summary(board, res.coverage, res.horizon, res.benchmark, rank_by, rcfg.h,
                                       data.freq_label if data is not None else ""):
            st.markdown(f"- {line}")
        api_key = None
        try:
            api_key = st.secrets.get("ANTHROPIC_API_KEY")
        except Exception:
            pass
        if api_key and st.button("✨ Explain with Claude"):
            with st.spinner("Writing…"):
                try:
                    facts = {"leaderboard": fmt_table(board).to_dict("records"),
                             "coverage": fmt_table(res.coverage, 1).to_dict("records"),
                             "horizon_h": rcfg.h, "frequency": data.freq_label if data is not None else "",
                             "benchmark": res.benchmark, "ranked_by": rank_by}
                    st.markdown(llm_summary(api_key, facts))
                except Exception as e:
                    st.warning(f"The AI explanation isn't available right now ({e}). The summary above still stands.")

        st.subheader("Leaderboard")
        st.caption(f"Averaged over {rcfg.n_windows} window(s) × {rcfg.h} periods"
                   + (f" × {data.n_series} series" if data is not None and data.n_series > 1 else "")
                   + f". Ranked by {rank_by}. '{rank_by} ± windows' = how much the score moves between windows. "
                     "'vs benchmark' = % lower MAE than the benchmark.")
        st.dataframe(fmt_table(board), width="stretch", hide_index=True,
                     column_config={"vs benchmark": st.column_config.NumberColumn(format="%.1f%%"),
                                    "MAPE": st.column_config.NumberColumn(format="%.2f%%"),
                                    "sMAPE": st.column_config.NumberColumn(format="%.2f%%")})
        show(plots.leaderboard_chart(board, rank_by, res.benchmark))

        st.subheader("Top models against the actuals")
        uids = list(res.cv["unique_id"].unique())
        top = [m for m in board["Model"] if m != res.benchmark][:3]
        c1, c2 = st.columns([3, 1])
        picked = c1.multiselect("Models to plot", res.models, default=top + ([res.benchmark] if res.benchmark else []),
                                key="res_models")
        uid = series_picker(c2, "Series", uids, "res_uid")
        log_bt = c2.toggle("Log scale", value=False, key="res_log")
        if picked:
            show(plots.backtest_chart(res.cv, data.df if data is not None else res.cv, picked, colors, uid,
                                      rcfg.levels, events=meta.get("events"), lookback=1, log_y=log_bt))

        a, b = st.columns(2)
        with a:
            show(plots.window_chart(res.window_metrics, picked or top, rank_by, colors))
        with b:
            show(plots.horizon_chart(res.horizon, picked or top, colors))

        if len(uids) > 1 and "MASE" in res.window_metrics["metric"].values:
            st.subheader("Best model for each series")
            per = res.window_metrics[res.window_metrics["metric"] == "MASE"].groupby("unique_id")[res.models].mean()
            winners = pd.DataFrame({"best model": per.idxmin(axis=1), "its MASE": per.min(axis=1).round(3)})
            if res.benchmark:
                winners[f"{res.benchmark} MASE"] = per[res.benchmark].round(3)
            st.dataframe(winners, width="stretch")

        if not res.coverage.empty:
            st.subheader("Are the intervals honest?")
            st.caption("Share of actuals inside each model's band during the back-test. A calibrated 80% band "
                       "covers about 80%; far less means overconfident, far more means needlessly wide.")
            st.dataframe(fmt_table(res.coverage, 1), width="stretch", hide_index=True)

        with st.expander("Notes and timings"):
            for n in res.notes:
                st.markdown(f"- {n}")
            st.markdown("- " + ", ".join(f"{k}: {v:.1f}s" for k, v in res.timings.items()))
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Leaderboard (CSV)", board.to_csv(index=False), "leaderboard.csv", "text/csv")
        d2.download_button("⬇ All back-test forecasts (CSV)", res.cv.to_csv(index=False), "backtest_forecasts.csv",
                           "text/csv")

# ---------------------------------------------------------------------------
# FORECAST TAB
# ---------------------------------------------------------------------------
with tab_fc:
    if bt is None or data is None:
        st.info("Run a back-test first: the forecast refits the models you choose on all the data.")
    else:
        res, rcfg = bt["result"], bt["cfg"]
        colors = plots.model_colors(res.models)
        top = [m for m in res.leaderboard["Model"] if m != res.benchmark][:3]
        chosen = st.multiselect("Models to forecast with", res.models,
                                default=top + ([res.benchmark] if res.benchmark else []), key="fc_models")
        go = st.button("🔮 Forecast the future", type="primary", disabled=not chosen)
        fc_slot = st.empty()
        fkey = jobs.job_key("forecast", data.df, data.freq, rcfg.to_json(), sorted(chosen))
        if go:
            jobs.start(fkey, lambda p, d=data, c=rcfg, ch=list(chosen), lib=dict(res.library):
                       run_forecast(d, c, ch, lib, progress=p))
            st.session_state.fc_job = fkey
        elif not st.session_state.get("fc_job") and st.session_state.fc is None and jobs.get(fkey):
            st.session_state.fc_job = fkey
        fjob = jobs.get(st.session_state.get("fc_job"))
        if fjob is not None:
            if fjob["status"] == "running":
                WATCH.append((fc_slot, fjob, "Forecast"))
            elif fjob["status"] == "done":
                st.session_state.fc = fjob["result"]
                fc_slot.success(f"Forecast ready ({jobs.elapsed(fjob):.0f}s).")
            else:
                fc_slot.error(f"Forecast failed: {fjob['error']}")
                st.session_state.fc_job = None
        fc = st.session_state.fc
        if fc is not None:
            for lib, err in fc.errors.items():
                st.error(f"{lib}: {err}")
            avail = [m for m in chosen if m in fc.forecasts.columns]
            uids = list(fc.forecasts["unique_id"].unique())
            c1, c2, c3 = st.columns(3)
            uid = series_picker(c1, "Series", uids, "fc_uid")
            band = c2.selectbox("Show intervals for", avail, key="fc_band") if avail else None
            default_tail = min(int(data.min_length), max(4 * data.season_length, 24))
            tail = c3.slider("History to show (periods)", 12, int(data.min_length), default_tail, key="fc_tail")
            log_fc = c3.toggle("Log scale", value=False, key="fc_log")
            show(plots.forecast_chart(data.df, fc.forecasts, avail, colors, uid, rcfg.levels, band, tail, log_y=log_fc))
            table = fc.forecasts[fc.forecasts["unique_id"] == uid].copy()
            table["ds"] = table["ds"].dt.date
            # point forecasts first, then the interval columns
            point = [c for c in table.columns if c not in ("unique_id", "ds") and "-lo-" not in c and "-hi-" not in c]
            bands = [c for c in table.columns if "-lo-" in c or "-hi-" in c]
            st.dataframe(fmt_table(table[["ds"] + point + sorted(bands)], 1), width="stretch", hide_index=True)
            st.download_button("⬇ Forecasts (CSV)", fc.forecasts.to_csv(index=False), "forecasts.csv", "text/csv")

# ---------------------------------------------------------------------------
# DIAGNOSTICS TAB
# ---------------------------------------------------------------------------
with tab_diag:
    if bt is None or data is None:
        st.info("Run a back-test first.")
    else:
        res, rcfg = bt["result"], bt["cfg"]
        colors = plots.model_colors(res.models)
        st.subheader("Residual diagnostics")
        st.caption("If a model has captured the structure, what's left (actual − fitted) should look like noise: "
                   "no autocorrelation, centred on zero.")
        fc = st.session_state.fc
        if fc is None or not fc.fitted:
            st.info("Make a forecast in the Forecast tab first: residuals come from the models refit on all the data. "
                    "(Networks and direct-strategy ML models don't produce in-sample fits; judge them by the "
                    "back-test errors instead.)")
        else:
            c1, c2 = st.columns(2)
            m = c1.selectbox("Model", list(fc.fitted), key="diag_model")
            f_all = fc.fitted[m]
            uids = list(f_all["unique_id"].unique())
            uid = series_picker(c2, "Series", uids, "diag_uid")
            f = f_all[f_all["unique_id"] == uid].reset_index(drop=True)
            rep = residual_report(f["y"] - f["fitted"], data.season_length)
            if rep.get("ok"):
                k1, k2, k3 = st.columns(3)
                k1.metric("Ljung-Box p", f"{rep['lb_p']:.3f}", help=f"H0: no autocorrelation up to lag {rep['lags']}.")
                k2.metric("Mean residual", f"{rep['mean']:.3g}")
                k3.metric("Jarque-Bera p (normality)", f"{rep['jb_p']:.3f}")
                for line in rep["findings"]:
                    st.markdown(f"- {line}")
                show(plots.residual_charts(f, data.season_length, m, colors.get(m, plots.SERIES[0])))
            else:
                st.info(rep.get("message"))

        st.subheader("Network variability")
        st.caption("A network starts from random weights. Train the same network with several seeds on the same "
                   "windows: if the band is wide, one run's score says more about luck than skill.")
        nn_in_run = [k for k in rcfg.nn_models]
        if not nn_in_run:
            st.info("Include a network in the back-test to study its variability.")
        else:
            c1, c2 = st.columns(2)
            key = c1.selectbox("Network", nn_in_run, format_func=lambda k: NEURAL_MODELS[k][0], key="seed_net")
            n_seeds = c2.slider("Seeds", 3, 10, 5, key="seed_n")
            seeds_go = st.button("🎲 Train with different seeds")
            seed_slot = st.empty()
            skey = jobs.job_key("seeds", data.df, data.freq, rcfg.to_json(), key, n_seeds)
            if seeds_go:
                jobs.start(skey, lambda p, d=data, c=rcfg, k=key, n=n_seeds:
                           run_seed_study(d, c, k, list(range(1, n + 1)), progress=p), net=key)
                st.session_state.seed_job = skey
            sjob = jobs.get(st.session_state.get("seed_job"))
            if sjob is not None:
                if sjob["status"] == "running":
                    WATCH.append((seed_slot, sjob, "Seed study"))
                elif sjob["status"] == "done":
                    st.session_state.seed_runs = {"key": sjob["net"], "runs": sjob["result"]}
                else:
                    seed_slot.error(f"Seed study failed: {sjob['error']}")
                    st.session_state.seed_job = None
            sr = st.session_state.seed_runs
            if sr is not None:
                runs = sr["runs"]
                label = NEURAL_MODELS[sr["key"]][0]
                uids = list(runs["unique_id"].unique())
                uid = series_picker(st, "Series ", uids, "seed_uid")
                show(plots.seed_chart(runs, data.df, uid, colors.get(label, plots.SERIES[0]), label))
                per_seed = (runs.assign(err=(runs["forecast"] - runs["y"]).abs())
                            .groupby("seed")["err"].mean().rename("MAE"))
                k1, k2, k3 = st.columns(3)
                k1.metric("Mean MAE across seeds", f"{per_seed.mean():,.3g}")
                k2.metric("Best / worst seed", f"{per_seed.min():,.3g} / {per_seed.max():,.3g}")
                k3.metric("Spread (worst ÷ best)", f"{per_seed.max() / per_seed.min():.2f}×")

# ---------------------------------------------------------------------------
# CODE TAB
# ---------------------------------------------------------------------------
with tab_code:
    if data is None:
        st.info("Load data first.")
    else:
        st.subheader("Show me the code")
        st.caption("The current settings as a standalone script using the Nixtla libraries directly. "
                   "Paste it into a notebook to reproduce the back-test outside the app.")
        script = generate_script(current_config(cols, date_range), data,
                                 csv_name=(upload.name if upload is not None else
                                           (meta.get("file") or "your_data.csv")))
        st.code(script, language="python")
        st.download_button("⬇ Download script", script, "backtest.py", "text/x-python")

# ---------------------------------------------------------------------------
# ABOUT TAB
# ---------------------------------------------------------------------------
with tab_about:
    about = Path(__file__).resolve().parent / "ABOUT.md"
    st.markdown(about.read_text(encoding="utf-8") if about.exists() else "See README.md.")

# ---------------------------------------------------------------------------
# Live progress for anything still running (after every tab has rendered)
# ---------------------------------------------------------------------------
jobs.watch(WATCH)
