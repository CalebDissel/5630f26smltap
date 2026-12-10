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
| **Back-test results** | An **apples-to-apples check** (same test points, transform, refit rule and strategy for every model, plus a per-model table of what still differs), a leaderboard averaged over windows with each model's multi-step strategy, the Seasonal Naive benchmark always present, a forecast combination, **seed statistics for every network** (mean, median, SD, quartiles, 95% CI, rank range), what the strategy itself is worth when models run both ways, the top models against the actuals, error by window and by step, interval coverage, and the best model per series. |
| **Forecast** | Refit the chosen models on all the data and forecast the real future with 80/95% bands. |
| **Diagnostics** | Residual plot, residual ACF, Ljung-Box and normality tests with a verdict, plus **network variability**: every seed's forecasts and scores from the back-test. |
| **Code** | "Show me the code": the current settings as a standalone Nixtla script. |
| Sidebar | Where the app is computing (cloud or your computer), save/reload the configuration as JSON, and load a results file computed on your own machine. |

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
│   ├── backtest.py             runs the three libraries on identical (checked) windows, merges, scores
│   ├── design.py               what each model did: strategy, inputs, loss, fit, intervals, seeds
│   ├── seeds.py                seed statistics for the networks
│   ├── results_io.py           save / load a finished back-test as a safe .zip (JSON + Parquet)
│   ├── runtime.py              cloud or local?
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
├── run_local.py            run the app, or a heavy back-test, on your own computer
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
   *h* steps at once; recursive networks are one-step networks (h=1) fed their own median forecast *h* times,
   the same loop the course template uses for MLP/NHITS. Intervals come from training on a multi-quantile loss
   (`MQLoss`), so one fit produces the median and the bands.

`core/backtest.py` runs every library on the same `h`, `n_windows` and `step_size`, **checks** that every run
forecast exactly the same `(unique_id, ds, cutoff)` points (instead of letting an inner join silently drop
some), merges them, and scores everything with **utilsforecast**, the scorer the three share. MASE uses each
window's own training data for its scale, so no test data leaks into the metric.

### Apples to apples: multi-step strategy and seeds

A model can turn one fit into an *h*-step forecast in two ways. **Recursive**: forecast one step, feed that
forecast back in, repeat *h* times. **Direct / multi-output**: learn the *h*-step targets directly (MLForecast
trains one model per step; a network has *h* output nodes). At *h* = 1 they are the same thing.

ARIMA and ETS are recursive by construction and StatsForecast has no direct mode, so a leaderboard that mixes
a recursive LightGBM with a multi-output NHITS compares the strategy as much as the model. The **Multi-step
strategy** setting fixes that:

| Setting | ML models | Networks | Classical |
|---|---|---|---|
| Recursive for every model (default) | recursive | one-step network, fed back | recursive |
| Direct / multi-output | one model per step | *h* outputs | recursive (no direct mode exists) |
| Both, side by side | both (`-rec`, `-dir`) | both (`-rec`, `-MO`) | recursive |
| Custom | per-library switch | per-library switch | recursive |

The leaderboard shows each model's strategy, the app says whether the board is matched, and **Both** adds a
table of what the strategy is worth for each model (a paired comparison on the same windows) plus a view of
each matched setup on its own.

**Seeds.** A network starts from random weights, so one training run is one draw. Each network is trained with
*N* seeds (seed, seed+1, …); every seed is scored exactly like any other model, and the network's leaderboard
score is the **mean over seeds**, with the median and SD beside it. A seed table adds quartiles, range, a 95%
confidence interval for the mean, the rank each single run would have had, and how often the network beats the
benchmark and the best non-network model.

**Refits.** NeuralForecast's own `cross_validation(refit=True)` warm-starts each window from the previous
window's weights, while StatsForecast and MLForecast refit from scratch. The app runs the network windows itself
(with utilsforecast's `backtest_splits`, the same splitter) so every refit starts from the network's initial
weights, like everyone else's.

Still different by design, and listed per model in the app: what each model sees (whole history, lags, or a
look-back window), the loss it was trained on, local vs global fits, and how its intervals are made.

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
python run_local.py app          # same as: streamlit run streamlit_app.py
```

### Heavy back-tests on your computer, viewed in the deployed app

Many seeds × both strategies can take several minutes on the free cloud server. Run them on your own machine:

1. In the app, set up the run and click **Save this configuration** (or the download in **Models → Run this
   back-test on your own computer**, which also shows the exact command).
2. ```bash
   python run_local.py backtest --config ~/Downloads/forecast_config.json --sample stackexchange_monthly
   # or --data my_data.csv; add --seeds 10 or --setup both to go heavier
   ```
3. Upload the `results.zip` it writes in the deployed app: **sidebar → Load back-test results**. The
   leaderboard, seed statistics, charts and diagnostics all appear, and the Forecast tab can still refit.

The showcase dataset ships with one such file (`data/showcase_results_both_5seeds.zip`: both strategies,
5 seeds per network, about 60 network trainings), loadable in one click from the Back-test results tab.

The file is JSON + Parquet only (nothing in it is executed), so loading an uploaded file is safe. Any back-test
run in the app can also be saved the same way from the Back-test results tab.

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
