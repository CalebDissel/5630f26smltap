"""
results_io.py
Save a finished back-test to a .zip and load it back, so a heavy run (many seeds, both
strategies, more windows) can be computed on your own computer with run_local.py and then
viewed in the deployed app, or a cloud run can be downloaded and kept.

The file holds plain data only: JSON for the settings and model descriptions, Parquet for the
tables. Nothing in it is ever executed (no pickle), so loading an uploaded file is safe.
"""

from __future__ import annotations

import hashlib
import io
import json
import platform
import zipfile
from datetime import datetime, timezone
from typing import Tuple

import pandas as pd

from core.backtest import BacktestResult
from core.config import ForecastConfig
from core.design import ModelSpec

FORMAT = "forecast-studio-results"
FORMAT_VERSION = 1
TABLES = ["cv", "leaderboard", "window_metrics", "coverage", "horizon", "design", "alignment",
          "strategy_effect", "seed_table", "seed_summary"]
MAX_UNZIPPED = 300 * 1024 * 1024     # refuse anything that would unpack to more than 300 MB


class ResultsFileError(ValueError):
    """A results file that can't be loaded, worded for the person using the app."""


def data_fingerprint(df: pd.DataFrame) -> str:
    """Same data → same fingerprint, so the app can tell whether a file matches the loaded dataset."""
    return hashlib.sha1(pd.util.hash_pandas_object(df[["unique_id", "ds", "y"]], index=False).values.tobytes()
                        ).hexdigest()[:16]


def machine_summary() -> dict:
    info = {"platform": platform.platform(terse=True), "python": platform.python_version(),
            "cpus": __import__("os").cpu_count()}
    try:  # only if PyTorch is already loaded (it is after a run with networks)
        import sys
        torch = sys.modules.get("torch")
        if torch is not None:
            info["torch"] = torch.__version__
            info["gpu"] = ("cuda" if torch.cuda.is_available() else
                           "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "none")
    except Exception:
        pass
    return info


def save_result(res: BacktestResult, cfg: ForecastConfig, df: pd.DataFrame, dataset_label: str = "",
                where: str = "") -> bytes:
    manifest = {
        "format": FORMAT, "format_version": FORMAT_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "computed_on": where, "machine": machine_summary(),
        "dataset": dataset_label, "data_fingerprint": data_fingerprint(df),
        "n_series": int(df["unique_id"].nunique()),
        "config": json.loads(cfg.to_json()),
        "models": res.models, "library": res.library, "benchmark": res.benchmark,
        "notes": res.notes, "errors": res.errors, "timings": res.timings,
        "specs": {k: v.to_dict() for k, v in res.specs.items()}, "verdict": res.verdict,
        "seed_groups": res.seed_groups, "input_size": res.input_size, "ml_spec": res.ml_spec,
        "rank_by": res.rank_by,
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
        for name in TABLES:
            table = getattr(res, name)
            if table is None or table.empty:
                continue
            out = io.BytesIO()
            table.reset_index(drop=True).to_parquet(out, index=False)
            z.writestr(f"{name}.parquet", out.getvalue())
    return buf.getvalue()


def load_result(blob: bytes) -> Tuple[BacktestResult, ForecastConfig, dict]:
    try:
        z = zipfile.ZipFile(io.BytesIO(blob))
    except zipfile.BadZipFile as e:
        raise ResultsFileError("That isn't a results .zip from this app (run_local.py writes one).") from e
    with z:
        if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
            raise ResultsFileError("That results file is too large to load.")
        names = set(z.namelist())
        if "manifest.json" not in names:
            raise ResultsFileError("That .zip has no manifest.json, so it isn't a results file from this app.")
        try:
            manifest = json.loads(z.read("manifest.json").decode("utf-8"))
        except Exception as e:
            raise ResultsFileError("The results file's manifest couldn't be read.") from e
        if manifest.get("format") != FORMAT:
            raise ResultsFileError("That .zip isn't a results file from this app.")
        if int(manifest.get("format_version", 0)) > FORMAT_VERSION:
            raise ResultsFileError("That results file was written by a newer version of the app. Update the app.")
        tables = {}
        for name in TABLES:
            if f"{name}.parquet" in names:
                tables[name] = pd.read_parquet(io.BytesIO(z.read(f"{name}.parquet")))
            else:
                tables[name] = pd.DataFrame()
    if tables["cv"].empty or tables["leaderboard"].empty:
        raise ResultsFileError("That results file has no forecasts or leaderboard in it.")
    cfg = ForecastConfig.from_json(json.dumps(manifest["config"]))
    specs = {k: ModelSpec(**v) for k, v in manifest.get("specs", {}).items()}
    res = BacktestResult(
        cv=tables["cv"], models=list(manifest["models"]), library=dict(manifest["library"]),
        leaderboard=tables["leaderboard"], window_metrics=tables["window_metrics"], coverage=tables["coverage"],
        horizon=tables["horizon"], benchmark=manifest.get("benchmark"), notes=list(manifest.get("notes", [])),
        errors=dict(manifest.get("errors", {})), timings=dict(manifest.get("timings", {})), specs=specs,
        design=tables["design"], verdict=dict(manifest.get("verdict", {})), alignment=tables["alignment"],
        strategy_effect=tables["strategy_effect"], seed_groups=dict(manifest.get("seed_groups", {})),
        seed_table=tables["seed_table"], seed_summary=tables["seed_summary"],
        input_size=manifest.get("input_size"), ml_spec=manifest.get("ml_spec"),
        rank_by=manifest.get("rank_by", "MASE"))
    return res, cfg, manifest
