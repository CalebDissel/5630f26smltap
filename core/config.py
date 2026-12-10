"""
config.py
Every setting in the app lives in one dataclass, so a run can be saved to JSON,
reloaded later, and turned into a reproducible Python script (see codegen.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import List, Optional

CONFIG_VERSION = 2

# How every ML and network model turns one fitted model into an h-step forecast.
#   recursive: one-step models fed their own forecasts (what ARIMA/ETS do, so ALL models match)
#   direct:    h-step targets learned directly (ML: one model per step; networks: h outputs)
#   both:      every ML/network model runs both ways, side by side, on the same windows
#   custom:    use ml_strategy / nn_strategy below (the per-library switches)
OUTPUT_SETUPS = {
    "recursive": "Recursive for every model (matched)",
    "direct": "Direct / multi-output for every ML and network model (matched)",
    "both": "Both, side by side (shows what the strategy itself is worth)",
    "custom": "Custom: set each library separately (can be mixed)",
}


@dataclass
class ForecastConfig:
    # --- data -------------------------------------------------------------
    date_col: Optional[str] = None
    target_col: Optional[str] = None
    id_col: Optional[str] = None            # set for many-series (panel) data
    missing: str = "interpolate"            # interpolate | ffill | zero
    start: Optional[str] = None             # ISO date: only use data from here...
    end: Optional[str] = None               # ...to here
    transform: str = "none"                 # none | log | boxcox  (applied to y for every model)

    # --- back-test --------------------------------------------------------
    output_setup: str = "recursive"         # recursive | direct | both | custom  (see OUTPUT_SETUPS)
    h: int = 12                             # forecast horizon (periods)
    n_windows: int = 3                      # rolling-origin windows
    step_size: Optional[int] = None         # periods between cutoffs; None = h (windows don't overlap)
    refit: bool = True                      # retrain at every cutoff
    levels: List[int] = field(default_factory=lambda: [80, 95])
    rank_by: str = "MASE"

    # --- StatsForecast ----------------------------------------------------
    stats_models: List[str] = field(default_factory=lambda: ["seasonal_naive", "auto_arima", "auto_ets"])
    arima_order: List[int] = field(default_factory=lambda: [1, 1, 1])
    arima_seasonal_order: List[int] = field(default_factory=lambda: [0, 1, 1])

    # --- MLForecast -------------------------------------------------------
    ml_models: List[str] = field(default_factory=lambda: ["lightgbm"])
    ml_strategy: str = "recursive"          # recursive | direct   (used when output_setup = custom)
    ml_n_lags: Optional[int] = None         # None = one season of lags (capped at 12)
    ml_rolling: Optional[List[int]] = None  # rolling-mean windows on lag 1; None = automatic
    ml_date_features: bool = True
    ml_differencing: str = "first"          # none | first | seasonal | both
    ml_scale: Optional[bool] = None         # standardise each series; None = on when there are several series
    ml_n_estimators: int = 300

    # --- NeuralForecast ---------------------------------------------------
    nn_models: List[str] = field(default_factory=lambda: ["lstm"])
    nn_strategy: str = "multi_output"       # multi_output | recursive   (used when output_setup = custom)
    nn_seeds: int = 3                       # each network is trained with seeds seed, seed+1, ...
    nn_input_size: Optional[int] = None     # None = 2 seasons (or 2*h if larger), capped by data
    nn_max_steps: int = 300
    nn_hidden: int = 64
    nn_lr: float = 1e-3

    seed: int = 42

    # ------------------------------------------------------------------
    def effective_step(self) -> int:
        return int(self.step_size or self.h)

    def strategies(self) -> dict:
        """{'ml': [...], 'nn': [...]} with 'recursive' and/or 'direct' for each library."""
        if self.output_setup == "both":
            return {"ml": ["recursive", "direct"], "nn": ["recursive", "direct"]}
        if self.output_setup in ("recursive", "direct"):
            return {"ml": [self.output_setup], "nn": [self.output_setup]}
        return {"ml": [self.ml_strategy],
                "nn": ["recursive" if self.nn_strategy == "recursive" else "direct"]}

    def seed_list(self) -> List[int]:
        """The seeds every network is trained with: the base seed and the next nn_seeds - 1."""
        return [int(self.seed) + i for i in range(max(int(self.nn_seeds), 1))]

    def to_json(self) -> str:
        return json.dumps({"app": "nixtla-forecast-studio", "version": CONFIG_VERSION, "config": asdict(self)},
                          indent=2)

    @classmethod
    def from_json(cls, text: str) -> "ForecastConfig":
        """Load a saved config. Unknown keys are ignored and missing keys keep their defaults,
        so configs saved by older versions of the app still load."""
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"That file isn't valid JSON ({e.msg} at line {e.lineno}).") from e
        raw = payload.get("config", payload) if isinstance(payload, dict) else None
        if not isinstance(raw, dict):
            raise ValueError("That JSON doesn't look like a saved forecast configuration.")
        known = {f.name for f in fields(cls)}
        version = payload.get("version", 1) if isinstance(payload, dict) else 1
        if version < 2:
            # saved before the matched output setup and seed statistics existed: reproduce that run
            raw = {**raw, "output_setup": raw.get("output_setup", "custom"), "nn_seeds": raw.get("nn_seeds", 1)}
        cfg = cls(**{k: v for k, v in raw.items() if k in known})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Basic sanity checks with readable messages (the UI widgets enforce the rest)."""
        if not (1 <= int(self.h) <= 500):
            raise ValueError("Horizon must be between 1 and 500.")
        if not (1 <= int(self.n_windows) <= 20):
            raise ValueError("Use between 1 and 20 back-test windows.")
        if self.transform not in ("none", "log", "boxcox"):
            raise ValueError(f"Unknown transform '{self.transform}'.")
        if self.ml_strategy not in ("recursive", "direct"):
            raise ValueError(f"Unknown ML strategy '{self.ml_strategy}'.")
        if self.nn_strategy not in ("multi_output", "recursive"):
            raise ValueError(f"Unknown network strategy '{self.nn_strategy}'.")
        if self.output_setup not in OUTPUT_SETUPS:
            raise ValueError(f"Unknown output setup '{self.output_setup}'.")
        if not (1 <= int(self.nn_seeds) <= 20):
            raise ValueError("Use between 1 and 20 seeds per network.")
        if any(not (50 <= int(l) < 100) for l in self.levels):
            raise ValueError("Interval levels must be between 50 and 99.")
