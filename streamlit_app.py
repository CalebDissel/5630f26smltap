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
from core.backtest import default_input_size, network_trainings, run_backtest, run_forecast
from core.codegen import generate_script
from core.config import OUTPUT_SETUPS, ForecastConfig
from core.design import STRATEGY_LABEL, group_of
from core import metrics as M
from core.seeds import seed_findings
from core import runtime
from core.results_io import data_fingerprint, load_result, save_result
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
# heavy studies computed ahead of time with run_local.py, one per built-in dataset (see core/samples.py)
PRECOMPUTED = {"stackexchange_monthly": "showcase_results_both_5seeds.zip"}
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
WIDGET_FIELDS = ["output_setup", "nn_seeds",
                 "h", "n_windows", "step_size", "refit", "levels", "rank_by", "transform", "stats_models",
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


def where_computed(man: dict) -> str:
    c = man.get("computed_on") or "another machine"
    return {"local": "a local computer (run_local.py)", "cloud": "the cloud server"}.get(c, c)


def load_results_blob(blob: bytes, key: str) -> None:
    res, cfg, man = load_result(blob)
    st.session_state.bt = {"result": res, "cfg": cfg, "key": key, "source": man}
    st.session_state.bt_job = st.session_state.fc_job = None
    st.session_state.fc = None


def apply_results_upload() -> None:
    """Callback: load a results .zip written by run_local.py (or saved from this app)."""
    up = st.session_state.get("res_upload")
    if up is None:
        return
    try:
        res, cfg, man = load_result(up.getvalue())
    except Exception as e:
        st.session_state["res_msg"] = ("error", f"Couldn't load those results: {e}")
        return
    st.session_state.bt = {"result": res, "cfg": cfg, "key": f"file-{up.file_id}", "source": man}
    st.session_state.bt_job = st.session_state.fc_job = None
    st.session_state.fc = None
    machine = man.get("machine", {})
    st.session_state["res_msg"] = ("success", f"Loaded {len(res.models)} models, computed on {where_computed(man)}"
                                   f" ({machine.get('platform', '?')}, {machine.get('cpus', '?')} CPUs). "
                                   "Open the Back-test results tab.")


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
        output_setup=ss.w_output_setup, nn_seeds=int(ss.w_nn_seeds),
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
    st.caption(runtime.describe())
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

    st.subheader("Back-test results")
    msg = st.session_state.pop("res_msg", None)
    if msg:
        getattr(st, msg[0])(msg[1])
    st.file_uploader("Load back-test results (.zip)", type=["zip"], key="res_upload", on_change=apply_results_upload,
                     help="A results file from `python run_local.py backtest ...` on your own computer, or one saved "
                          "from the Back-test results tab. Heavy runs (many seeds, both strategies) can be trained "
                          "locally and viewed here.")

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

        s1, s2 = st.columns([3, 1])
        s1.selectbox("Multi-step strategy (how every ML and network model produces its h steps)",
                     list(OUTPUT_SETUPS), format_func=OUTPUT_SETUPS.get, key="w_output_setup",
                     help="Recursive: a one-step model is fed its own forecasts h times, which is how ARIMA and "
                          "ETS work, so this is the one setup where EVERY model matches. Direct / multi-output: "
                          "the h-step targets are learned directly (MLForecast: one model per step; networks: h "
                          "output nodes); StatsForecast has no such mode. Both: every ML and network model runs "
                          "both ways, so you can see what the strategy itself is worth. At h = 1 all of these "
                          "are the same thing.")
        s2.number_input("Seeds per network", 1, 20, key="w_nn_seeds",
                        help="Each network is trained this many times (seeds = the random seed above, +1, +2, ...). "
                             "Its leaderboard score is the MEAN over seeds, with the median and standard deviation "
                             "next to it. 1 = a single training run, which says little on its own.")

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
            if st.session_state.w_output_setup == "custom":
                st.radio("Strategy", ["recursive", "direct"], key="w_ml_strategy", horizontal=True,
                         format_func={"recursive": "Recursive (1 model, fed back)", "direct": "Direct (h models)"}.get)
            else:
                ml_st = ForecastConfig(output_setup=st.session_state.w_output_setup).strategies()["ml"]
                st.caption("Strategy: " + " + ".join({"recursive": "recursive (1 model, fed back)",
                                                     "direct": "direct (h models)"}[x] for x in ml_st)
                           + ", set by Multi-step strategy above.")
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
            if st.session_state.w_output_setup == "custom":
                st.radio("Strategy", ["multi_output", "recursive"], key="w_nn_strategy", horizontal=True,
                         format_func={"multi_output": "Multi-output (h at once)",
                                      "recursive": "Recursive (one-step loop)"}.get)
            else:
                nn_st = ForecastConfig(output_setup=st.session_state.w_output_setup).strategies()["nn"]
                st.caption("Strategy: " + " + ".join({"recursive": "recursive (one-step network, fed back)",
                                                     "direct": "multi-output (h at once)"}[x] for x in nn_st)
                           + ", set by Multi-step strategy above.")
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
        n_fits = network_trainings(cfg)
        if n_fits:
            st.caption(f"This back-test trains **{n_fits} networks** ({len(cfg.nn_models)} model(s) × "
                       f"{len(cfg.strategies()['nn'])} strategy × {len(cfg.seed_list())} seed(s)"
                       + (f" × {cfg.n_windows} windows" if cfg.refit else "") + "). Each takes a few seconds.")
        problem = backtest_requirements(data.min_length, cfg.h, cfg.n_windows, cfg.effective_step(),
                                        data.season_length, (cfg.nn_input_size or auto_in) if cfg.nn_models else 0)
        if problem:
            st.error(problem)
        run = st.button("▶ Run back-test", type="primary", disabled=bool(problem) or (n_s + n_m + n_n == 0))
        if meta.get("results") or PRECOMPUTED.get(source):
            st.caption("📂 In a hurry? The Back-test results tab can load a precomputed study of this dataset "
                       "(both strategies, 5 seeds) instantly.")
        st.caption(("About a minute without networks; on the free cloud server each network training takes ~15 s. "
                    if n_fits else "About a minute on Streamlit Cloud. ") + "It runs on the server, so you can switch tabs, "
                   "change a setting or even close the page: the results are saved and waiting when you come back. "
                   "Re-running the same settings is instant.")
        heavy = runtime.where() == "cloud" and n_fits > runtime.HEAVY_RUN
        if heavy:
            st.warning(f"{n_fits} network trainings is a heavy run for the free cloud server (several minutes). "
                       "It will work, but you can also run it on your own computer, below.")
        with st.expander("💻 Run this back-test on your own computer", expanded=heavy):
            data_arg = (f"--sample {source}" if source != "upload"
                        else f'--data "{upload.name if upload is not None else "your_data.csv"}"')
            st.markdown("1. Download these settings: ")
            st.download_button("⬇ forecast_config.json", cfg.to_json(), "forecast_config.json",
                               "application/json", key="cfg_local_dl")
            st.markdown("2. In a terminal (once: clone the repo and install; Python 3.12):")
            st.code(f"git clone {runtime.REPO_URL}\ncd {runtime.REPO_URL.rsplit('/', 1)[1]}\n"
                    "pip install -r requirements.txt\n"
                    f"python run_local.py backtest --config ~/Downloads/forecast_config.json {data_arg}",
                    language="bash")
            st.markdown("3. Upload the `results.zip` it writes in the sidebar under **Load back-test results**.")
            st.caption("Go heavier than the cloud allows by adding `--seeds 10` or `--setup both`. "
                       + ("For an uploaded CSV, run the command next to that file. " if source == "upload" else "")
                       + "To use the whole app on your computer instead: `python run_local.py app`.")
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
    pre = meta.get("results") or PRECOMPUTED.get(source)
    pre_path = Path(__file__).resolve().parent / "data" / pre if pre else None
    if pre_path is not None and pre_path.exists() and (bt is None or bt.get("key") != f"precomputed-{pre}"):
        st.markdown("**Skip the wait:** this dataset comes with a heavy study computed ahead of time with "
                    "`run_local.py`: every ML and network model run **both** ways (recursive and direct / "
                    "multi-output), every network trained with **5 seeds**. About 60 network trainings, which would "
                    "take the free cloud server roughly 20 minutes.")
        if st.button("📂 Load the precomputed study (instant)", key="load_pre"):
            try:
                load_results_blob(pre_path.read_bytes(), f"precomputed-{pre}")
                st.rerun()
            except Exception as e:
                st.error(f"Couldn't load the precomputed study: {e}")
        st.divider()
    if bt is None:
        st.info("Run a back-test from the Models tab, or load a results file (sidebar).")
    else:
        res, rcfg = bt["result"], bt["cfg"]
        src = bt.get("source")
        if src:
            st.info(f"Results loaded from a file computed on {where_computed(src)} "
                    f"({src.get('machine', {}).get('platform', '?')}) on {src.get('created', '?')[:10]}, "
                    f"dataset: {src.get('dataset') or '?'}.")
            if data is not None and src.get("data_fingerprint") != data_fingerprint(data.df):
                st.warning("Those results were computed on different data (or a different date range) than the "
                           "dataset loaded now. The tables are the file's own; charts draw the current history.")
        elif data is not None and current_config(cols, date_range).to_json() != rcfg.to_json():
            st.caption("⚠️ Settings have changed since this run. Re-run from the Models tab to update.")
        for lib, err in res.errors.items():
            st.error(f"**{lib} failed**, so its models are missing from the board. {err}")
        colors = plots.model_colors(res.models)
        board = res.leaderboard
        rank_by = rcfg.rank_by if rcfg.rank_by in board.columns else "MAE"

        rank_by = getattr(res, "rank_by", rank_by)
        seed_lines = seed_findings(res.seed_summary, board, rank_by, res.benchmark)
        st.subheader("What the back-test says")
        for line in rule_based_summary(board, res.coverage, res.horizon, res.benchmark, rank_by, rcfg.h,
                                       data.freq_label if data is not None else "", verdict=res.verdict,
                                       seed_lines=seed_lines):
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

        # ---- is the comparison apples to apples? ----
        st.subheader("Is this an apples-to-apples comparison?")
        al = res.alignment
        n_points = int(al["Forecast points"].iloc[0]) if not al.empty else len(res.cv)
        same_points = bool(al["Identical to every other run"].all()) if not al.empty else True
        n_series = res.cv["unique_id"].nunique()
        checks = [
            ("✅" if same_points else "⚠️",
             f"**Same test points for every model:** {n_points} forecasts each ({n_series} series × "
             f"{rcfg.n_windows} windows × {rcfg.h} steps), checked across all {len(al)} library runs, "
             f"cutoffs {al['First cutoff'].min() if not al.empty else '?'} → {al['Last cutoff'].max() if not al.empty else '?'}."),
            ("✅", f"**Same data treatment:** transform '{rcfg.transform}' for every model, undone before scoring; "
                  "every model scored per window against that window's own training data, against the same benchmark."),
            ("✅", "**Same refit rule:** " + ("every model, networks included, retrained from scratch at every cutoff."
                                               if rcfg.refit else "every model trained once, on the first window's data.")),
            ({"ok": "✅", "info": "ℹ️", "warn": "⚠️"}.get(res.verdict.get("level"), "ℹ️"),
             "**Multi-step strategy:** " + res.verdict.get("text", "")),
        ]
        nets = [m for m in res.models if res.library.get(m) == "NeuralForecast"]
        if nets:
            k = len(rcfg.seed_list()) if hasattr(rcfg, "seed_list") else 1
            checks.append(("✅" if k >= 3 else "⚠️",
                           f"**Seeds:** each network trained with {k} seed(s); its score is the mean over seeds "
                           "(median and SD beside it)." if k > 1 else
                           "**Seeds:** each network was trained ONCE, so its score is one draw. Set Seeds per network "
                           "≥ 3 (5 is better) for a mean and median."))
        checks.append(("ℹ️", "**Still different by design:** what each model sees (whole history vs lags vs a look-back "
                             "window), the loss it was trained on, local (per series) vs global fits, and how its "
                             "intervals are made. The table below lists them per model."))
        for icon, text in checks:
            st.markdown(f"{icon} {text}")
        with st.expander("How each model was set up (strategy, inputs, loss, fit, intervals, seeds)"):
            st.dataframe(res.design, width="stretch", hide_index=True)
            st.caption("Forecast points per library run (every model must be scored on the same points):")
            st.dataframe(res.alignment, width="stretch", hide_index=True)

        st.subheader("Leaderboard")
        view = "all"
        if getattr(rcfg, "output_setup", "") == "both":
            view = st.radio("Show", ["all", "recursive", "direct"], horizontal=True, key="res_view",
                            format_func={"all": "All models", "recursive": "Recursive setup only",
                                         "direct": "Direct / multi-output setup only"}.get,
                            help="Each matched view keeps the classical models and benchmarks (recursive by "
                                 "construction) and one version of every ML and network model.")
        if view != "all":
            board = board[board["Model"].map(lambda m: view in group_of(res.specs[m]))].copy()
            board["Rank"] = np.arange(1, len(board) + 1)
        st.caption(f"Averaged over {rcfg.n_windows} window(s) × {rcfg.h} periods"
                   + (f" × {data.n_series} series" if data is not None and data.n_series > 1 else "")
                   + f". Ranked by {rank_by}. '{rank_by} ± windows' = how much the score moves between windows. "
                     f"'vs benchmark' = % lower {rank_by} than the benchmark."
                   + (" Networks: every number is the mean over their seeds." if not res.seed_summary.empty else ""))
        shown = fmt_table(board)
        for c in [c for c in shown.columns if c == "Seeds" or c.endswith("(seeds)")]:
            shown[c] = shown[c].map(lambda v: "—" if pd.isna(v) else (f"{int(v)}" if c == "Seeds" else f"{v:.3f}"))
        st.dataframe(shown, width="stretch", hide_index=True,
                     column_config={"vs benchmark": st.column_config.NumberColumn(format="%.1f%%"),
                                    "MAPE": st.column_config.NumberColumn(format="%.2f%%"),
                                    "sMAPE": st.column_config.NumberColumn(format="%.2f%%")})
        show(plots.leaderboard_chart(board, rank_by, res.benchmark))

        if not res.strategy_effect.empty:
            st.subheader("What the strategy itself is worth")
            st.caption("The same model, the same windows, only the multi-step strategy changes. 'Direct better in' "
                       "is a paired count over series × windows, so a hard window counts against both versions.")
            st.dataframe(fmt_table(res.strategy_effect), width="stretch", hide_index=True,
                         column_config={"% change": st.column_config.NumberColumn(format="%.1f%%")})

        if not res.seed_summary.empty:
            st.subheader("Networks across seeds")
            st.caption(f"All numbers in {rank_by}. Each seed is one full training run scored exactly like every model "
                       "on the board" + (", and compared only with models in its own matched setup" if
                                         getattr(rcfg, "output_setup", "") == "both" else "") + ". Mean = the expected score of one run (what the leaderboard shows); median = the "
                       "typical run; SD and Q1–Q3 = how much the seed matters; the 95% CI is for the mean over seeds.")
            st.dataframe(fmt_table(res.seed_summary), width="stretch", hide_index=True,
                         column_config={"CV %": st.column_config.NumberColumn(format="%.1f%%")})
            show(plots.seed_score_chart(res.seed_table, res.leaderboard, rank_by, colors, res.benchmark))
        elif nets:
            st.info("Each network was trained once (1 seed), so its row is a single draw. Set **Seeds per network** "
                    "to 3 or more under Models to get the mean, median and spread across seeds.")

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
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ Leaderboard (CSV)", res.leaderboard.to_csv(index=False), "leaderboard.csv", "text/csv")
        d2.download_button("⬇ All back-test forecasts, every seed (CSV)", res.cv.to_csv(index=False),
                           "backtest_forecasts.csv", "text/csv")
        if not src and data is not None:
            d3.download_button("⬇ Save these results (.zip)",
                               save_result(res, rcfg, data.df, dataset_label=meta.get("label", "uploaded CSV"),
                                           where=runtime.where()),
                               "results.zip", "application/zip",
                               help="Reload it later (sidebar → Load back-test results) without re-training.")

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
            jobs.start(fkey, lambda p, d=data, c=rcfg, ch=list(chosen), r=res:
                       run_forecast(d, c, ch, r, progress=p))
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
        st.caption("A network starts from random weights. The back-test trains each network with several seeds on "
                   "the same windows: if the runs disagree a lot, one run's score says more about luck than skill.")
        nn_in_run = [m for m in res.models if res.library.get(m) == "NeuralForecast"]
        if not nn_in_run:
            st.info("Include a network in the back-test to study its variability.")
        elif not res.seed_groups:
            st.info("This back-test trained each network once. Set **Seeds per network** to 3 or more under Models "
                    "and re-run: the spread across seeds then appears here and next to the leaderboard.")
        else:
            c1, c2 = st.columns(2)
            net = c1.selectbox("Network", list(res.seed_groups), key="seed_net")
            seed_cols = res.seed_groups[net]
            runs = (res.cv[["unique_id", "ds", "cutoff", "y"] + seed_cols]
                    .melt(id_vars=["unique_id", "ds", "cutoff", "y"], var_name="run", value_name="forecast"))
            runs["seed"] = runs["run"].str.rsplit("#s", n=1).str[1].astype(int)
            uids = list(runs["unique_id"].unique())
            uid = series_picker(c2, "Series ", uids, "seed_uid")
            net_color = colors.get(net, plots.SERIES[0])
            if net_color == plots.MUTED:     # more than 8 models on the board: give the network a real color here
                net_color = plots.SERIES[list(res.seed_groups).index(net) % len(plots.SERIES)]
            show(plots.seed_chart(runs, data.df, uid, net_color, net))
            for line in seed_findings(res.seed_summary[res.seed_summary["Network"] == net], res.leaderboard,
                                      res.rank_by, res.benchmark):
                st.markdown(f"- {line}")
            st.caption("Every seed, scored like the leaderboard scores a model:")
            st.dataframe(fmt_table(res.seed_table[res.seed_table["Model"] == net]), width="stretch", hide_index=True)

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
