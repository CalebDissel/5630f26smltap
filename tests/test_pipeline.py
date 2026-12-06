"""
Smoke tests for the parts that must never break: input validation and the back-test engine.
Run with:  pytest -q        (networks are skipped unless RUN_NN=1, they're slow)
"""

import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.backtest import run_backtest, run_forecast            # noqa: E402
from core.config import ForecastConfig                          # noqa: E402
from core.data_loader import DataError, prepare_series, read_csv  # noqa: E402


def csv_bytes(text: str) -> io.BytesIO:
    return io.BytesIO(text.encode("utf-8"))


# --- bad input is caught with a readable message ---------------------------

def test_empty_file():
    with pytest.raises(DataError, match="empty"):
        read_csv(csv_bytes(""))


def test_single_column():
    with pytest.raises(DataError, match="two columns"):
        read_csv(csv_bytes("a\n1\n2\n"))


def test_no_dates():
    df = pd.DataFrame({"x": ["a", "b", "c"] * 10, "y": range(30)})
    with pytest.raises(DataError, match="dates"):
        prepare_series(df, "x", "y")


def test_non_numeric_target():
    df = pd.DataFrame({"d": pd.date_range("2020-01-01", periods=30, freq="MS"), "y": ["high", "low"] * 15})
    with pytest.raises(DataError, match="no numbers|text"):
        prepare_series(df, "d", "y")


def test_too_short():
    df = pd.DataFrame({"d": pd.date_range("2020-01-01", periods=6, freq="MS"), "y": range(6)})
    with pytest.raises(DataError, match="at least"):
        prepare_series(df, "d", "y")


def test_messy_csv_is_repaired():
    data = prepare_series(read_csv(str(ROOT / "data" / "messy_demo.csv")), "date", "sales")
    assert data.freq == "MS" and data.season_length == 12
    assert data.df["y"].notna().all()
    assert data.df["ds"].diff().dropna().dt.days.between(28, 31).all()   # regular monthly grid
    report = " ".join(data.report)
    assert "duplicate" in report and "missing" in report.lower()


# --- the engine --------------------------------------------------------------

@pytest.fixture(scope="module")
def airline():
    return prepare_series(read_csv(str(ROOT / "data" / "airline_passengers.csv")), "Month", "Passengers")


def test_backtest_stats_and_ml(airline):
    cfg = ForecastConfig(h=12, n_windows=2, stats_models=["auto_ets", "auto_theta"],
                         ml_models=["lightgbm", "ridge"], nn_models=[])
    res = run_backtest(airline, cfg)
    assert not res.errors
    assert "SeasonalNaive" in res.models                       # benchmark always added
    assert res.cv["cutoff"].nunique() == 2
    assert len(res.cv) == 2 * 12
    board = res.leaderboard
    assert board["MASE"].notna().all() and board["Rank"].tolist() == list(range(1, len(board) + 1))
    # the best model should beat seasonal naive on this textbook series
    assert board.iloc[0]["MASE"] < board.loc[board["Model"] == "SeasonalNaive", "MASE"].iloc[0]


def test_log_transform_scores_on_original_scale(airline):
    cfg = ForecastConfig(h=6, n_windows=2, transform="log", stats_models=["auto_ets"], ml_models=[], nn_models=[])
    res = run_backtest(airline, cfg)
    # forecasts must be back on the passenger scale (hundreds), not the log scale (~6)
    assert res.cv["AutoETS"].between(200, 800).all()


def test_forecast_future(airline):
    cfg = ForecastConfig(h=6, n_windows=1, stats_models=["auto_ets"], ml_models=["ridge"], nn_models=[])
    res = run_backtest(airline, cfg)
    fc = run_forecast(airline, cfg, ["AutoETS", "Ridge"], res.library)
    assert len(fc.forecasts) == 6
    assert fc.forecasts["ds"].min() > airline.df["ds"].max()
    assert "AutoETS" in fc.fitted


def test_panel_data():
    raw = read_csv(str(ROOT / "data" / "stackexchange_monthly.csv"))
    data = prepare_series(raw, "month", "questions", "site")
    assert data.n_series == 4
    cfg = ForecastConfig(h=6, n_windows=1, stats_models=["auto_ets"], ml_models=["ridge"], nn_models=[])
    res = run_backtest(data, cfg)
    assert set(res.cv["unique_id"]) == set(raw["site"])


@pytest.mark.skipif(os.environ.get("RUN_NN") != "1", reason="set RUN_NN=1 to train networks")
def test_backtest_networks(airline):
    cfg = ForecastConfig(h=6, n_windows=1, stats_models=[], ml_models=[], nn_models=["mlp"], nn_max_steps=50)
    res = run_backtest(airline, cfg)
    assert "MLP" in res.models and not res.errors


def test_real_date_column_beats_attribute_years():
    """A housing-style file: 'Year Built' parses as dates but isn't the timeline."""
    df = pd.DataFrame({"Year Built": [1990 + i % 30 for i in range(60)],
                       "sale_date": pd.date_range("2020-01-01", periods=60, freq="MS").astype(str),
                       "price": np.arange(60.0)})
    from core.data_loader import date_candidates
    assert date_candidates(df)[0] == "sale_date"


def test_cross_sectional_data_is_flagged():
    """Many rows per date (one row per house, store, ...) gets a visible warning."""
    d = pd.date_range("2015-01-01", periods=24, freq="MS")
    df = pd.DataFrame({"month": np.repeat(d, 10), "value": np.arange(240.0)})
    data = prepare_series(df, "month", "value")
    assert any("cross-sectional" in w for w in data.warnings)
