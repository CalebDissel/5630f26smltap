# Nixtla Forecast Studio

**Did AI eat the homework question?** A Streamlit app that back-tests classical, machine-learning and
deep-learning forecasting models side by side on the same rolling windows, using all three of
[Nixtla](https://nixtlaverse.nixtla.io)'s libraries, and explains which model you should actually trust.

The showcase dataset is the monthly number of new questions on Math Stack Exchange, MathOverflow,
Cross Validated and Stack Overflow from 2008 to 2026. Every site has an academic-calendar season, and every
site breaks after ChatGPT's release in November 2022. The homework-level site broke fastest.
The app works on **any** CSV with a date column and a numeric column, one series or many.

> DATA 5630 Deep Forecasting final project (Track 2: Advanced Nixtla App), Utah State University.
> Built on Dr. Pedram Jahangiry's Nixtla + Streamlit template.

**Live app:** https://nixtla-forecast-studio.streamlit.app

---

## What it does

| Tab | What you get |
|---|---|
| **Data** | Upload a CSV (or pick a built-in dataset), choose the date / target / optional series-ID columns, pick how gaps are filled, and filter the date range. Every cleaning step is reported in plain language. |
| **Explore** | STL decomposition with trend and seasonal strength, ADF + KPSS stationarity tests with a combined verdict, ACF/PACF, a seasonal profile by year, and a before/after preview of log, Box-Cox and differencing. |
| **Models** | Back-test settings (horizon, windows, step, refit, interval levels, transform) and model choices from all three libraries, each linked to its documentation. Custom ARIMA orders sit next to AutoARIMA. |
| **Back-test results** | A leaderboard averaged over windows, with the Seasonal Naive benchmark always present, a forecast combination, a plain-English summary, the top models plotted against the actuals, error by window and by forecast step, interval coverage, and the best model per series. |
| **Forecast** | Refit the chosen models on all the data and forecast the real future with 80/95% bands. |
| **Diagnostics** | Residual plot, residual ACF, Ljung-Box and normality tests with a verdict, plus **network variability**: the same network trained with several seeds. |
| **Code** | "Show me the code": the current settings as a standalone Nixtla script. |
| Sidebar | Save and reload the full configuration as JSON. |

## Architecture

```
streamlit_app.py            the user interface only (tabs, widgets, charts)
│
├── full_pipeline/          Dr. Jahangiry's three modules, each extended with a MULTI-MODEL API section
│   ├── df_statsforecast.py     build_stats_models · cross_validate_stats · forecast_stats
│   ├── df_mlforecast.py        build_ml_models · build_feature_spec · cross_validate_ml · forecast_ml
│   └── df_neuralforecast.py    build_neural_models · cross_validate_neural · forecast_neural
│
├── core/                   everything that isn't a model or a widget
│   ├── data_loader.py          read any CSV → validated, regular unique_id/ds/y table (DataError messages)
│   ├── backtest.py             runs the three libraries on identical windows, merges, scores
│   ├── metrics.py              per-window MAE/RMSE/MAPE/sMAPE/MASE, leaderboard, coverage, error by step
│   ├── transforms.py           log / Box-Cox applied before modeling and undone before scoring
│   ├── eda.py                  STL, strength, ACF/PACF, ADF+KPSS verdict, seasonal profile
│   ├── diagnostics.py          Ljung-Box, bias and normality checks on residuals
│   ├── narrative.py            rule-based "what the back-test says" (+ optional Claude write-up)
│   ├── codegen.py              settings → reproducible Nixtla script
│   ├── config.py               every setting in one dataclass ↔ JSON
│   └── samples.py              built-in datasets
├── ui/plots.py             all Plotly charts (one palette; a model keeps its color everywhere)
├── ui/jobs.py              long runs as server-side background jobs that survive reloads
├── scripts/fetch_stackexchange.py   rebuilds the showcase data from the Stack Exchange API
├── data/                   showcase + sample CSVs
└── tests/                  pytest checks for data validation and the back-test engine
```

### How the three Nixtla packages fit together

All three read the same long table, `unique_id | ds | y`, and all three expose the same
`cross_validation(h, n_windows, step_size)`. That shared interface is what makes a fair comparison possible:

1. **StatsForecast** fits one classical model *per series* (AutoARIMA, AutoETS, Theta, MSTL, naive benchmarks).
   Forecasts are multi-step recursive. Intervals come from each model's own error distribution.
2. **MLForecast** turns the series into a supervised table (lags, rolling means, calendar features, optional
   differencing) and trains **one global model** across all series. *Recursive* feeds each forecast back in as a
   lag; *direct* trains one model per step ahead (`max_horizon=h`). Intervals are conformal: errors measured on
   held-back windows.
3. **NeuralForecast** trains **one global network** on sliding input windows. Multi-output networks emit all
   *h* steps at once; LSTM/GRU can also run recursively (`recurrent=True`). Intervals come from training on a
   multi-quantile loss (`MQLoss`), so one fit produces the median and the bands.

`core/backtest.py` calls each library's `cross_validation` with the same `h`, `n_windows` and `step_size`,
merges the results on `(unique_id, ds, cutoff)`, and scores everything with **utilsforecast**, the scorer the
three share. MASE uses each window's own training data for its scale, so no test data leaks into the metric.

### Design choices worth knowing

- **Seasonal Naive is always on the leaderboard.** If a model can't beat "same as last season", it isn't
  adding anything.
- **MASE is the default ranking.** It's scale-free, so with several series the biggest one doesn't decide
  everything, and it doesn't break on zeros like MAPE.
- **"± windows" next to the score.** A gap between #1 and #2 that is smaller than the window-to-window spread
  is a tie, and the narrative says so.
- **Transforms are undone before scoring**, and Box-Cox λ is estimated only on data before the first cutoff.
- **One library failing doesn't take the app down.** Its error is shown and the other libraries' results still appear.
- **PyTorch is imported only when a network is selected**, which keeps the app light on Streamlit Cloud.
- **Long runs are server-side jobs** (`ui/jobs.py`). A back-test, forecast or seed study runs in a background
  thread and saves its result keyed by the data and settings. Closing the tab, a dropped connection or a
  widget change mid-run doesn't lose it, and re-running identical settings is instant.

## Run it locally

```bash
git clone https://github.com/CalebDissel/5630f26smltap.git
cd 5630f26smltap
conda create -n nixtla python=3.12 -y && conda activate nixtla
pip install -r requirements.txt
streamlit run streamlit_app.py
```

On a Mac, if XGBoost or LightGBM fail to import with `libomp.dylib`, run `brew install libomp`
(see the course's [Nixtla setup guide](https://github.com/PJalgotrader/Deep_forecasting-USU/tree/main/Lectures%20and%20codes/miscellaneous/nixtla)).
Networks run on the CPU; on Apple Silicon the module already forces `accelerator="cpu"` and one PyTorch thread.

Run the tests with `pytest -q`.

## Deploy to Streamlit Community Cloud

1. Push this repo to GitHub (public).
2. On [share.streamlit.io](https://share.streamlit.io), **Create app → from GitHub**, pick the repo, branch `main`,
   file `streamlit_app.py`.
3. Under **Advanced settings**, choose **Python 3.12**. `requirements.txt` pulls the CPU-only PyTorch build so the
   app fits the free tier's memory.
4. Optional: to turn on **Explain with Claude**, add `ANTHROPIC_API_KEY = "..."` under **Secrets**. The key lives
   only in Streamlit's secrets store, never in the code or the repo (`.streamlit/secrets.toml` is git-ignored).

## Refresh the showcase data

```bash
export SE_API_KEY=your_key       # free: https://stackapps.com/apps/oauth/register
python scripts/fetch_stackexchange.py --freq monthly
python scripts/fetch_stackexchange.py --freq weekly
```

## Data notes

Counts come from the Stack Exchange API (`/questions` with `filter=total`) and include only questions that
still exist. Deleted questions are excluded, and the most recent months haven't had their full time to be
cleaned up, so they read slightly high relative to older months. Stack Exchange content is licensed CC BY-SA;
these are aggregate counts only.
