"""
config.py
Every setting in the app lives in one dataclass, so a run can be saved to JSON,
reloaded later, and turned into a reproducible Python script (see codegen.py).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import List, Optional

CONFIG_VERSION = 1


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
    ml_strategy: str = "recursive"          # recursive | direct
    ml_n_lags: Optional[int] = None         # None = one season of lags (capped at 12)
    ml_rolling: Optional[List[int]] = None  # rolling-mean windows on lag 1; None = automatic
    ml_date_features: bool = True
    ml_differencing: str = "first"          # none | first | seasonal | both
    ml_scale: Optional[bool] = None         # standardise each series; None = on when there are several series
    ml_n_estimators: int = 300

    # --- NeuralForecast ---------------------------------------------------
    nn_models: List[str] = field(default_factory=lambda: ["lstm"])
    nn_strategy: str = "multi_output"       # multi_output | recursive
    nn_input_size: Optional[int] = None     # None = 2 seasons (or 2*h if larger), capped by data
    nn_max_steps: int = 300
    nn_hidden: int = 64
    nn_lr: float = 1e-3

    seed: int = 42

    # ------------------------------------------------------------------
    def effective_step(self) -> int:
        return int(self.step_size or self.h)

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
        if any(not (50 <= int(l) < 100) for l in self.levels):
            raise ValueError("Interval levels must be between 50 and 99.")
