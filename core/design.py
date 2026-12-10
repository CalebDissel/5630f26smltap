"""
design.py
What exactly each model on the leaderboard did, so a comparison can be checked for
"apples to apples" instead of taken on trust.

Every model gets a ModelSpec: its library, its multi-step strategy (recursive or
direct/multi-output), and for networks the seeds it was trained with. design_table()
turns the specs into the "How the comparison was set up" table in the app, and
fairness_checks() lists what was held identical across every model and what wasn't.

Recursive vs direct, in one line each:
  recursive  a model that forecasts ONE step is applied h times, each time fed its own
             previous forecast (ARIMA and ETS work this way by construction)
  direct     the h-step targets are learned directly: MLForecast trains one model per
             step (max_horizon=h); a network has h output nodes (multi-output)
At h = 1 the two are the same thing, so the strategy only matters for h > 1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import pandas as pd

STRATEGY_LABEL = {
    "recursive": "Recursive",
    "direct": "Direct / multi-output",
    "rule": "Rule (same either way)",
    "mixed": "Mixed",
}

# Column-name tags when a model runs both ways side by side ('LightGBM-rec', 'NHITS-MO')
TAGS = {
    "MLForecast": {"recursive": "-rec", "direct": "-dir"},
    "NeuralForecast": {"recursive": "-rec", "direct": "-MO"},
}

RULES = {"naive", "seasonal_naive", "rw_drift"}     # benchmarks: a fixed rule, nothing is iterated
BENCHMARK_NAMES = {"SeasonalNaive", "Naive", "RWDrift"}


@dataclass
class ModelSpec:
    name: str                     # the column name in every results table
    library: str                  # StatsForecast | MLForecast | NeuralForecast | Combination
    key: str                      # the app's model key ('lightgbm', 'nhits', ...); '' for a combination
    strategy: str                 # recursive | direct | rule | mixed
    seeds: List[int] = field(default_factory=list)      # networks: every seed trained
    members: List[str] = field(default_factory=list)    # combinations: the averaged models

    def to_dict(self) -> dict:
        return asdict(self)


def tag(library: str, strategy: str, n_strategies: int) -> str:
    """Suffix added to a model's name only when it runs under more than one strategy."""
    return TAGS[library][strategy] if n_strategies > 1 else ""


def stats_key(alias: str, registry: Dict[str, dict]) -> str:
    if alias.startswith("ARIMA("):
        return "arima"
    for k, v in registry.items():
        if v["alias"] == alias:
            return k
    return ""


def group_of(spec: ModelSpec) -> List[str]:
    """Which matched setups a model belongs to. Classical models and rules are recursive by
    construction, so they appear in both the recursive and the direct view."""
    if spec.library == "StatsForecast":
        return ["recursive", "direct"]
    if spec.strategy in ("recursive", "direct"):
        return [spec.strategy]
    if spec.library == "Combination" and spec.strategy in ("recursive", "direct"):
        return [spec.strategy]
    return ["recursive", "direct"]


# ---------------------------------------------------------------------------
# The design table
# ---------------------------------------------------------------------------

_STATS_TEXT = {
    "auto_arima": ("Its ARIMA equation is rolled forward h steps, each step using the previous forecast",
                   "Likelihood of 1-step errors (≈ squared error)"),
    "arima": ("Its ARIMA equation is rolled forward h steps, each step using the previous forecast",
              "Likelihood of 1-step errors (≈ squared error)"),
    "auto_ets": ("Its smoothing equations are rolled forward h steps",
                 "Likelihood of 1-step errors"),
    "auto_theta": ("Theta line plus smoothing, rolled forward h steps", "Squared 1-step error"),
    "mstl": ("Repeats the season; the trend is an ETS rolled forward h steps", "STL fit + ETS likelihood"),
    "naive": ("Fixed rule: every step = the last value", "Nothing to fit"),
    "seasonal_naive": ("Fixed rule: each step = the value one season earlier", "Nothing to fit"),
    "rw_drift": ("Fixed rule: last value + the average change per period", "Only the average change"),
}


def _ml_lookback(ml_spec: Optional[dict]) -> str:
    if not ml_spec:
        return ""
    parts = [f"lags {ml_spec['lags']}"]
    if ml_spec.get("rolling_windows"):
        parts.append(f"rolling means {ml_spec['rolling_windows']}")
    if ml_spec.get("date_features"):
        parts.append("calendar " + ", ".join(ml_spec["date_features"]))
    diff = {"none": "", "first": "; target = change from last period",
            "seasonal": "; target = change from one season ago", "both": "; target = first + seasonal change"}
    return ", ".join(parts) + diff.get(ml_spec.get("differencing", "none"), "")


def design_table(specs: List[ModelSpec], h: int, n_series: int, input_size: Optional[int],
                 ml_spec: Optional[dict], levels: List[int], ml_interval_ok: bool = True) -> pd.DataFrame:
    """One row per leaderboard model: how it made its h-step forecast and what it was trained on."""
    fit_global = f"Global: one model for all {n_series} series" if n_series > 1 else "One series"
    rows = []
    for s in specs:
        if s.library == "StatsForecast":
            how, loss = _STATS_TEXT.get(s.key, ("Model rolled forward h steps", "Likelihood of 1-step errors"))
            rows.append(dict(how=how, loss=loss, sees="The whole training history",
                             fit="Local: one model per series" if n_series > 1 else "One series",
                             intervals="Model-based (from the fitted error variance)" if levels else "—",
                             seeds="— (deterministic)"))
        elif s.library == "MLForecast":
            penalty = " + L2 penalty" if s.key == "ridge" else ""
            if s.strategy == "recursive":
                how = "One model predicts 1 step; that forecast becomes a lag for the next step, h times"
                loss = f"Squared error{penalty}, 1 step ahead"
            else:
                how = f"{h} separate models: model k predicts k steps ahead from the same lags"
                loss = f"Squared error{penalty}, at each step k"
            if s.key == "random_forest":
                seeds = "Fixed seed (a random forest is seed-dependent)"
            elif s.key == "ridge":
                seeds = "— (deterministic)"
            else:
                seeds = "Fixed seed (deterministic with these settings)"
            rows.append(dict(how=how, loss=loss, sees=_ml_lookback(ml_spec), fit=fit_global,
                             intervals=("Conformal: quantiles of its own errors on 2 extra held-back windows"
                                        if levels and ml_interval_ok else "—"),
                             seeds=seeds))
        elif s.library == "NeuralForecast":
            qloss = "Quantile (pinball) loss: median + interval quantiles" if levels else "Absolute error (→ median)"
            if s.strategy == "recursive":
                how = "A one-step network (h=1) is fed its own median forecast, h times"
                loss = f"{qloss}, 1 step ahead"
                intervals = "None: one-step bands fed their own forecasts ignore compounding error" if levels else "—"
            else:
                how = f"One network with {h} outputs: every step in one forward pass"
                loss = f"{qloss}, summed over all {h} steps"
                intervals = "Learned quantiles (MQLoss)" if levels else "—"
            n = len(s.seeds)
            seeds = (f"{n} seeds ({min(s.seeds)}–{max(s.seeds)}): every score is the mean over seeds"
                     if n > 1 else f"1 seed ({s.seeds[0] if s.seeds else '?'}): one training run")
            rows.append(dict(how=how, loss=loss, sees=f"The last {input_size} periods", fit=fit_global,
                             intervals=intervals, seeds=seeds))
        else:  # Combination
            rows.append(dict(how="Plain average of: " + ", ".join(s.members), loss="—", sees="—", fit="—",
                             intervals="None", seeds="Networks enter as their median across seeds"))
    table = pd.DataFrame(rows)
    table.insert(0, "Multi-step strategy", [STRATEGY_LABEL.get(s.strategy, s.strategy) for s in specs])
    table.insert(0, "Library", [s.library for s in specs])
    table.insert(0, "Model", [s.name for s in specs])
    return table.rename(columns={"how": "How the h steps are made", "loss": "Trained to minimise",
                                 "sees": "Inputs", "fit": "Fit", "intervals": "Intervals", "seeds": "Seeds"})


def strategy_verdict(specs: List[ModelSpec], output_setup: str) -> dict:
    """Is the leaderboard apples to apples on strategy? Returns {'level': 'ok'|'warn', 'text': ...}."""
    learned = [s for s in specs if s.library in ("MLForecast", "NeuralForecast")]
    strategies = {s.strategy for s in learned}
    n_classical = sum(s.library == "StatsForecast" and s.strategy != "rule" for s in specs)
    if not learned:
        return {"level": "ok", "text": "Only classical models: every one is recursive by construction."}
    if output_setup == "both":
        return {"level": "ok",
                "text": "Every ML and network model ran BOTH ways on the same windows ('-rec' = recursive, "
                        "'-dir' / '-MO' = direct / multi-output). Use the leaderboard view to compare within "
                        "one setup, and the strategy table to see what each strategy is worth."}
    if strategies == {"recursive"}:
        return {"level": "ok",
                "text": "Matched: every model forecasts recursively, one step at a time, feeding its own "
                        "forecasts forward. That includes the classical models, which only work that way, so "
                        "differences on the board come from the models, not from how they produce h steps."}
    if strategies == {"direct"}:
        txt = ("Matched among the ML and network models: all of them learn the h-step targets directly "
               "(MLForecast: one model per step; networks: h outputs).")
        if n_classical:
            txt += (" The classical models are still recursive: StatsForecast has no direct mode (the course "
                    "template raises NotImplementedError for it), so a classical-vs-learned gap here mixes "
                    "the model with the strategy.")
        return {"level": "ok" if not n_classical else "info", "text": txt}
    by = {st: [s.name for s in learned if s.strategy == st] for st in sorted(strategies)}
    return {"level": "warn",
            "text": "Mixed strategies: " + "; ".join(f"{STRATEGY_LABEL[k].lower()}: {', '.join(v)}" for k, v in by.items())
                    + ". A gap between these groups mixes the model with the strategy. Choose a matched "
                      "setup (or 'Both') under Models → Back-test settings for an apples-to-apples board."}
