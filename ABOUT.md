## About this app

**Nixtla Forecast Studio** back-tests classical, machine-learning and deep-learning forecasting models on the
*same* rolling windows, ranks them against a benchmark, and explains what the numbers mean. It runs on any CSV
with a date column and a numeric column, and on several series at once.

### The showcase dataset: did AI eat the homework question?

Monthly counts of new questions on four Stack Exchange sites, pulled from the official Stack Exchange API:

| Site | Who asks there |
|---|---|
| **Mathematics** (math.stackexchange.com) | students, homework to undergraduate level |
| **MathOverflow** | research mathematicians |
| **Cross Validated** | statistics and machine learning |
| **Stack Overflow** | programmers |

Every series has an academic-calendar rhythm (semesters up, summers and holidays down), and every series breaks
after ChatGPT's release on **November 30, 2022**. The break is the point: a forecasting model trained on the
old regime is being asked to predict a world that changed underneath it. The back-test shows which model
families adapt and which keep forecasting the past.

*Caveat:* the API counts questions that still exist. Deleted questions are excluded, and the most recent months
haven't had their full time to be cleaned up yet, so recent counts are slightly inflated relative to older ones.

### How the evaluation works

**Rolling-origin back-test.** Pick a horizon *h* and a number of windows. For each window the models train on
everything up to a cutoff, forecast the next *h* periods, and are scored against what actually happened. Then
the cutoff moves forward and it repeats. Several windows give a spread of errors instead of one lucky (or
unlucky) test set. All three Nixtla libraries call the same `cross_validation(h, n_windows, step_size)`, so
every model is scored on identical windows.

**Apples to apples.** Every model is scored on the same forecast points (checked, not assumed), with the
same transform, the same refit rule and the same metric. The **multi-step strategy** is matched too: by default
every model forecasts *recursively*, one step at a time feeding its own forecasts forward, which is how ARIMA
and ETS work. Choose *Direct / multi-output* or *Both* under Models to see what learning the *h*-step targets
directly is worth. The results tab lists, per model, what still differs by design (inputs, loss, local vs global
fit, intervals).

**Seeds.** A network's score depends on its random starting weights, so each network is trained with several
seeds. Its leaderboard score is the mean over seeds; the median, standard deviation, quartiles, range and a 95%
confidence interval sit next to it, with the rank each single run would have had.

**The benchmark.** Seasonal Naive ("next January = last January") is always on the board. A model that can't
beat it isn't adding anything.

**Combo.** The plain average of every non-benchmark model. It averages *all* of them, without picking the best
on these same windows, so its score isn't flattered.

### How to read the metrics

| Metric | Meaning | Good is |
|---|---|---|
| **MASE** | MAE ÷ the in-sample MAE of a seasonal-naive forecast | below 1 |
| **MAE** | average absolute miss, in the data's units | low |
| **RMSE** | like MAE but big misses count more | low |
| **MAPE** | average % miss; unreliable near zero | low |
| **sMAPE** | symmetric % miss, bounded at 200% | low |

MASE is the default ranking because it is scale-free: with several series of very different sizes, averaging
MAE would let the biggest series decide everything.

**± windows** is how much a model's score moves between windows. If #1 and #2 are closer together than that,
treat them as a tie.

**Interval coverage.** An 80% band should contain about 80% of the actuals. Much less means the model is
overconfident; much more means its bands are needlessly wide.

### How to read the charts

- **Back-test chart:** black is the actual series; shaded blocks are the test windows; colored lines are each
  model's forecasts made *without* seeing that block.
- **Error by step:** error usually grows with distance from the cutoff. A flat line means the model's errors
  don't compound.
- **Residual diagnostics:** what's left after the model. It should look like noise; a significant Ljung-Box test
  means the model missed structure.
- **Network variability:** the same network trained with different random seeds. A wide band means one run's
  score is partly luck. The seed chart puts every run's score next to the other models': if the dots straddle
  a rival's line, the network isn't reliably better than it.

### The models

- **StatsForecast:** Seasonal Naive, Naive, Random Walk with Drift, AutoARIMA, Custom ARIMA, AutoETS, AutoTheta, MSTL
- **MLForecast:** LightGBM, XGBoost, Random Forest, Ridge, on lag, rolling-mean and calendar features,
  with recursive or direct (one model per step) strategies
- **NeuralForecast:** LSTM, GRU, MLP, NHITS, NBEATS, multi-output or recursive (one-step network fed back),
  several seeds each, with intervals from a multi-quantile loss

Built by Caleb Dissel for DATA 5630 Deep Forecasting (Dr. Pedram Jahangiry, Utah State University), on the
course's Nixtla + Streamlit template.
