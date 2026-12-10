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
    fc = run_forecast(airline, cfg, ["AutoETS", "Ridge"], res)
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


# --- apples to apples: strategies, alignment, seeds ---------------------------

def test_old_config_loads_as_it_ran():
    """A config saved before output_setup/nn_seeds existed reproduces its own (custom, 1-seed) run."""
    old = '{"app": "nixtla-forecast-studio", "version": 1, "config": {"h": 6, "nn_strategy": "multi_output"}}'
    cfg = ForecastConfig.from_json(old)
    assert cfg.output_setup == "custom" and cfg.nn_seeds == 1
    assert cfg.strategies() == {"ml": ["recursive"], "nn": ["direct"]}
    assert ForecastConfig.from_json(ForecastConfig(nn_seeds=5).to_json()).nn_seeds == 5


def test_strategies_per_setup():
    assert ForecastConfig(output_setup="recursive").strategies() == {"ml": ["recursive"], "nn": ["recursive"]}
    assert ForecastConfig(output_setup="direct").strategies() == {"ml": ["direct"], "nn": ["direct"]}
    assert ForecastConfig(output_setup="both").strategies()["nn"] == ["recursive", "direct"]
    assert ForecastConfig(seed=7, nn_seeds=3).seed_list() == [7, 8, 9]


def test_matched_recursive_board(airline):
    cfg = ForecastConfig(h=6, n_windows=2, output_setup="recursive", stats_models=["auto_ets"],
                         ml_models=["ridge"], nn_models=[])
    res = run_backtest(airline, cfg)
    assert res.specs["Ridge"].strategy == "recursive" and res.specs["AutoETS"].strategy == "recursive"
    assert res.verdict["level"] == "ok"
    assert res.alignment["Identical to every other run"].all() and (res.alignment["Forecast points"] == 12).all()
    assert set(res.design["Model"]) == set(res.models)
    assert "Strategy" in res.leaderboard.columns


def test_both_strategies_side_by_side(airline):
    cfg = ForecastConfig(h=6, n_windows=2, output_setup="both", stats_models=["auto_ets"],
                         ml_models=["ridge", "lightgbm"], nn_models=[])
    res = run_backtest(airline, cfg)
    for m in ("Ridge-rec", "Ridge-dir", "LightGBM-rec", "LightGBM-dir", "Combo-rec", "Combo-dir"):
        assert m in res.models
    assert res.specs["Combo-rec"].members == ["AutoETS", "Ridge-rec", "LightGBM-rec"]
    assert set(res.strategy_effect["Model"]) == {"Ridge", "LightGBM"}
    assert len(res.cv) == 12                                 # still one row per forecast point
    fc = run_forecast(airline, cfg, ["Combo-dir"], res)      # pulls in its members, shows only the combo
    assert "Combo-dir" in fc.forecasts.columns and "Ridge-dir" not in fc.forecasts.columns


def test_mixed_strategies_are_flagged():
    from core.design import ModelSpec, strategy_verdict
    specs = [ModelSpec("AutoETS", "StatsForecast", "auto_ets", "recursive"),
             ModelSpec("LightGBM", "MLForecast", "lightgbm", "recursive"),
             ModelSpec("NHITS", "NeuralForecast", "nhits", "direct", seeds=[42])]
    assert strategy_verdict(specs, "custom")["level"] == "warn"
    specs[2].strategy = "recursive"
    assert strategy_verdict(specs, "recursive")["level"] == "ok"


def test_alignment_catches_missing_windows():
    from core.backtest import _alignment
    full = pd.DataFrame({"unique_id": "a", "ds": pd.date_range("2020-01-01", periods=6, freq="MS"),
                         "cutoff": [pd.Timestamp("2019-12-01")] * 3 + [pd.Timestamp("2020-03-01")] * 3})
    table, notes = _alignment([("A", full), ("B", full.iloc[:3])], n_series=1, nw=2, h=3)
    assert not table["Identical to every other run"].all()
    assert any("left out" in n for n in notes) and any("not the 6 expected" in n for n in notes)


def test_vs_benchmark_uses_ranking_metric(airline):
    cfg = ForecastConfig(h=6, n_windows=2, stats_models=["auto_ets"], ml_models=[], nn_models=[])
    b = run_backtest(airline, cfg).leaderboard.set_index("Model")
    expected = (1 - b.loc["AutoETS", "MASE"] / b.loc["SeasonalNaive", "MASE"]) * 100
    assert abs(b.loc["AutoETS", "vs benchmark"] - expected) < 1e-9


def test_seed_statistics():
    from core.seeds import seed_statistics
    board = pd.DataFrame({"Model": ["NHITS", "Ridge", "SeasonalNaive"],
                          "Library": ["NeuralForecast", "MLForecast", "StatsForecast"], "MASE": [0.5, 0.45, 1.2]})
    seeds = pd.DataFrame({"Model": "NHITS", "Seed": [42, 43, 44, 45, 46], "MASE": [0.40, 0.42, 0.50, 0.55, 0.63]})
    table, summary = seed_statistics(seeds, board, "MASE", "SeasonalNaive", base_seed=42)
    r = summary.iloc[0]
    assert r["Seeds"] == 5 and abs(r["Mean"] - 0.5) < 1e-12 and r["Median"] == 0.5
    assert abs(r["SD"] - np.std(seeds["MASE"], ddof=1)) < 1e-12
    assert r["95% CI low"] < 0.5 < r["95% CI high"]
    assert r["Best non-network rival"] == "Ridge" and r["Beats that rival"] == "2/5" and r["Beats SeasonalNaive"] == "5/5"
    assert (r["Best rank"], r["Worst rank"]) == (1, 2) and r["Seed 42 alone"] == 0.40
    # with models run both ways, a network is only compared within its own matched setup
    board2 = pd.concat([board, pd.DataFrame({"Model": ["Ridge-dir"], "Library": ["MLForecast"], "MASE": [0.30]})])
    _, s2 = seed_statistics(seeds, board2, "MASE", "SeasonalNaive", 42,
                            groups={"recursive": ["NHITS", "Ridge", "SeasonalNaive"],
                                    "direct": ["Ridge-dir", "SeasonalNaive"]})
    assert s2.iloc[0]["Best non-network rival"] == "Ridge"


def test_results_file_roundtrip(airline):
    from core.results_io import ResultsFileError, load_result, save_result
    cfg = ForecastConfig(date_col="Month", target_col="Passengers", h=6, n_windows=2, output_setup="both",
                         stats_models=["auto_ets"], ml_models=["ridge"], nn_models=[])
    res = run_backtest(airline, cfg)
    res2, cfg2, man = load_result(save_result(res, cfg, airline.df, "airline", where="local"))
    assert cfg2 == cfg and res2.models == res.models and man["computed_on"] == "local"
    pd.testing.assert_frame_equal(res2.leaderboard, res.leaderboard.reset_index(drop=True), check_dtype=False)
    fc = run_forecast(airline, cfg2, ["Ridge-rec"], res2)     # a loaded result can still be refit
    assert len(fc.forecasts) == 6
    with pytest.raises(ResultsFileError):
        load_result(b"not a zip")


@pytest.mark.skipif(os.environ.get("RUN_NN") != "1", reason="set RUN_NN=1 to train networks")
def test_backtest_networks(airline):
    cfg = ForecastConfig(h=6, n_windows=1, stats_models=[], ml_models=[], nn_models=["mlp"], nn_max_steps=50,
                         nn_seeds=1)
    res = run_backtest(airline, cfg)
    assert "MLP" in res.models and not res.errors and res.leaderboard["Seeds"].dropna().tolist() == [1]


@pytest.mark.skipif(os.environ.get("RUN_NN") != "1", reason="set RUN_NN=1 to train networks")
def test_networks_seeds_and_both_strategies(airline):
    cfg = ForecastConfig(h=6, n_windows=2, output_setup="both", stats_models=["auto_ets"], ml_models=["ridge"],
                         nn_models=["mlp"], nn_max_steps=30, nn_seeds=3)
    res = run_backtest(airline, cfg)
    assert not res.errors and res.alignment["Identical to every other run"].all()
    assert res.seed_groups["MLP-rec"] == ["MLP-rec#s42", "MLP-rec#s43", "MLP-rec#s44"]
    assert set(res.seed_summary["Network"]) == {"MLP-rec", "MLP-MO"}
    # the network's leaderboard score is the mean of its seeds' scores
    b = res.leaderboard.set_index("Model")
    for net in ("MLP-rec", "MLP-MO"):
        seeds = res.seed_table[res.seed_table["Model"] == net]["MASE"]
        assert abs(b.loc[net, "MASE"] - seeds.mean()) < 1e-9
        assert abs(b.loc[net, "MASE median (seeds)"] - seeds.median()) < 1e-9
    assert "MLP-rec-lo-80" not in res.cv.columns and "MLP-MO-lo-80" in res.cv.columns   # no recursive bands
    # same seed → same network: rerunning reproduces the scores
    again = run_backtest(airline, cfg).leaderboard.set_index("Model")
    assert abs(again.loc["MLP-MO", "MASE"] - b.loc["MLP-MO", "MASE"]) < 1e-6
    fc = run_forecast(airline, cfg, ["MLP-rec", "MLP-MO"], res)
    assert fc.forecasts[["MLP-rec", "MLP-MO"]].notna().all().all() and len(fc.forecasts) == 6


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
