"""
samples.py
Built-in datasets. Each entry says which columns to pre-select and which events to
mark on the charts, so a sample loads ready to run with one click.
"""

from __future__ import annotations

from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SAMPLES = {
    "stackexchange_monthly": {
        "label": "Showcase: Stack Exchange questions per month (Math, MathOverflow, Cross Validated, Stack Overflow)",
        "file": "stackexchange_monthly.csv",
        "date_col": "month", "target_col": "questions", "id_col": "site",
        "events": {"ChatGPT released": "2022-11-30"},
        "focus": "Mathematics",   # series the per-series views open on
        # a heavy study computed ahead of time with run_local.py (both strategies, 5 seeds per network),
        # so it can be seen without waiting ~20 minutes for the free cloud server to train 60 networks
        "results": "showcase_results_both_5seeds.zip",
        # settings applied when this dataset is first loaded (the app's defaults otherwise)
        "defaults": {"transform": "log", "h": 12, "n_windows": 3,
                     "stats_models": ["seasonal_naive", "naive", "auto_arima", "auto_ets", "auto_theta", "mstl"],
                     "ml_models": ["lightgbm", "ridge"], "nn_models": ["nhits", "lstm"],
                     "output_setup": "recursive", "nn_seeds": 5},
        "about": (
            "New questions asked each month on four Stack Exchange sites, from the official Stack Exchange API. "
            "Math Stack Exchange is homework-to-undergrad level; MathOverflow is research mathematics; "
            "Cross Validated is statistics; Stack Overflow is programming. Every site shows academic-calendar "
            "seasonality, and every site breaks after ChatGPT's release (Nov 30, 2022), but not equally fast. "
            "Counts are questions that still exist today: deleted questions aren't in the API, and the most "
            "recent months haven't had their full time to be deleted yet."
        ),
    },
    "stackexchange_weekly": {
        "label": "Showcase (weekly): Stack Exchange questions per week",
        "file": "stackexchange_weekly.csv",
        "date_col": "week", "target_col": "questions", "id_col": "site",
        "events": {"ChatGPT released": "2022-11-30"},
        "focus": "Mathematics",
        "defaults": {"transform": "log", "h": 13, "n_windows": 4,
                     "stats_models": ["seasonal_naive", "naive", "auto_ets", "auto_theta", "mstl"],
                     "ml_models": ["lightgbm"], "nn_models": ["nhits"],
                     "output_setup": "recursive", "nn_seeds": 3},
        "about": "The same four sites at weekly resolution: more data points, and a 52-week season.",
    },
    "airline": {
        "label": "Classic: airline passengers 1949–1960",
        "file": "airline_passengers.csv",
        "date_col": "Month", "target_col": "Passengers", "id_col": None,
        "events": {},
        "about": "Box & Jenkins' monthly international airline passengers: trend plus multiplicative seasonality. "
                 "The textbook test case (and the course's running example).",
    },
    "messy_demo": {
        "label": "Demo: a deliberately messy CSV (to show input checks)",
        "file": "messy_demo.csv",
        "date_col": "date", "target_col": "sales", "id_col": None,
        "events": {},
        "about": "Mixed date formats, a duplicate month, a missing month, a value typed as text, "
                 "and a '$' in a number. The Data tab reports how each problem was handled.",
    },
}


def available_samples() -> dict:
    """Only the samples whose CSV is actually in data/."""
    return {k: v for k, v in SAMPLES.items() if (DATA_DIR / v["file"]).exists()}


def sample_path(key: str) -> Path:
    return DATA_DIR / SAMPLES[key]["file"]
