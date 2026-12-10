"""
run_local.py
Run the app, or a heavy back-test, on your own computer instead of Streamlit Cloud.

    python run_local.py app
        Opens the full app at http://localhost:8501, computing on this machine.

    python run_local.py backtest --config forecast_config.json --sample stackexchange_monthly
    python run_local.py backtest --config forecast_config.json --data my_data.csv --seeds 10 --setup both
        Runs the back-test saved in the config (the app's "Save this configuration" button) and writes
        results.zip. Upload that file in the deployed app (sidebar → "Load back-test results") to see the
        leaderboard, seed statistics and charts there, without the cloud server doing the training.

Setup, once:  pip install -r requirements.txt   (Python 3.12; PyTorch uses the Apple GPU / NVIDIA GPU if present)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _app(args) -> int:
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "streamlit_app.py")]
                           + (["--server.port", str(args.port)] if args.port else []),
                           env={**__import__("os").environ, "FORECAST_STUDIO_RUNTIME": "local"})


def _backtest(args) -> int:
    warnings.filterwarnings("ignore")
    import pandas as pd
    from core.backtest import run_backtest
    from core.config import ForecastConfig
    from core.data_loader import filter_date_range, prepare_series, read_csv
    from core.results_io import save_result
    from core.samples import SAMPLES, sample_path

    cfg = ForecastConfig.from_json(Path(args.config).read_text(encoding="utf-8"))
    for name, value in (("nn_seeds", args.seeds), ("output_setup", args.setup), ("n_windows", args.windows)):
        if value is not None:
            setattr(cfg, name, value)
    cfg.validate()

    if args.sample:
        if args.sample not in SAMPLES:
            sys.exit(f"Unknown sample '{args.sample}'. Options: {', '.join(SAMPLES)}")
        csv, label = sample_path(args.sample), SAMPLES[args.sample]["label"]
    elif args.data:
        csv, label = Path(args.data), Path(args.data).name
    else:
        sys.exit("Say which data to use: --sample <name> or --data <file.csv>.")
    if not (cfg.date_col and cfg.target_col):
        sys.exit("The config has no date/target column. Save it from the app after loading your data.")

    data = prepare_series(read_csv(str(csv)), cfg.date_col, cfg.target_col, cfg.id_col, missing=cfg.missing)
    data = filter_date_range(data, cfg.start, cfg.end)
    from core.backtest import network_trainings
    print(f"{label}: {data.n_series} series, {data.min_length} periods, {data.freq_label}.")
    print(f"Strategy: {cfg.output_setup} · seeds per network: {cfg.nn_seeds} · network trainings: "
          f"{network_trainings(cfg)}")

    t0 = time.time()
    last = [-1.0]

    def progress(msg, frac):
        if frac - last[0] >= 0.02 or frac >= 1:
            last[0] = frac
            print(f"  [{time.time() - t0:6.0f}s] {frac * 100:5.1f}%  {msg}", flush=True)

    res = run_backtest(data, cfg, progress=progress)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    cols = [c for c in ["Rank", "Model", "Library", "Strategy", res.rank_by, f"{res.rank_by} ± windows",
                        "vs benchmark", "Seeds", f"{res.rank_by} median (seeds)", f"{res.rank_by} SD (seeds)"]
            if c in res.leaderboard.columns]
    print("\n" + res.leaderboard[cols].round(3).to_string(index=False))
    if not res.seed_summary.empty:
        print("\nNetworks across seeds:\n" + res.seed_summary.round(3).to_string(index=False))
    for lib, err in res.errors.items():
        print(f"\n{lib} failed: {err}")
    out = Path(args.out)
    out.write_bytes(save_result(res, cfg, data.df, dataset_label=label, where="local"))
    print(f"\nDone in {time.time() - t0:.0f}s. Wrote {out.resolve()}")
    print("Upload it in the app: sidebar → 'Load back-test results'.")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("app", help="run the whole app on this computer")
    a.add_argument("--port", type=int, default=None)
    b = sub.add_parser("backtest", help="run a saved configuration and write a results .zip")
    b.add_argument("--config", required=True, help="forecast_config.json saved from the app")
    b.add_argument("--sample", help="a built-in dataset, e.g. stackexchange_monthly")
    b.add_argument("--data", help="path to your CSV (the same file you used in the app)")
    b.add_argument("--seeds", type=int, help="override seeds per network (e.g. 10)")
    b.add_argument("--setup", choices=["recursive", "direct", "both", "custom"], help="override the multi-step strategy")
    b.add_argument("--windows", type=int, help="override the number of back-test windows")
    b.add_argument("--out", default="results.zip")
    args = p.parse_args()
    return _app(args) if args.cmd == "app" else _backtest(args)


if __name__ == "__main__":
    raise SystemExit(main())
