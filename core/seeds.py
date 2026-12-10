"""
seeds.py
Seed statistics for the networks.

A network starts from random weights, so one training run is one draw from a distribution
of possible scores. Each network is trained with several seeds on the same windows, every
seed is scored exactly like the leaderboard scores any model (per window against that
window's training data, averaged over series, then over windows), and the spread is
summarised the usual way: mean, median, standard deviation, quartiles, range, and a 95%
confidence interval for the mean.

On the leaderboard a network's score is the MEAN over its seeds: the expected score of one
training run. Its median and standard deviation sit next to it. The seed table also says
how often each network beats the benchmark and the best non-network model, and what rank
each single run would have had, which is the honest answer to "is the network really better?".
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from full_pipeline.df_neuralforecast import SEED_TAG


def seed_of(column: str) -> Optional[int]:
    return int(column.rsplit(SEED_TAG, 1)[1]) if SEED_TAG in column else None


def collapse_wide(table: pd.DataFrame, groups: Dict[str, List[str]]) -> pd.DataFrame:
    """Replace each network's seed columns with one column: their mean (row by row)."""
    out = table.copy()
    for base, cols in groups.items():
        out[base] = out[cols].mean(axis=1)
        out = out.drop(columns=cols)
    return out


def collapse_long(table: pd.DataFrame, groups: Dict[str, List[str]], by: List[str]) -> pd.DataFrame:
    """Same for long tables with a 'Model' column (coverage, error by step): average the seed rows."""
    if table.empty or not groups:
        return table
    to_base = {c: base for base, cols in groups.items() for c in cols}
    out = table.copy()
    out["Model"] = out["Model"].map(lambda m: to_base.get(m, m))
    keys = by + ["Model"]
    num = [c for c in out.columns if c not in keys and pd.api.types.is_numeric_dtype(out[c])]
    order = list(dict.fromkeys(out["Model"]))
    out = out.groupby(keys, sort=False)[num].mean().reset_index()
    if not by:
        out["Model"] = pd.Categorical(out["Model"], order)
        out = out.sort_values("Model").assign(Model=lambda d: d["Model"].astype(str))
    return out.reset_index(drop=True)


def seed_scores(wm_all: pd.DataFrame, groups: Dict[str, List[str]]) -> pd.DataFrame:
    """One row per (network, seed): every metric, scored the way the leaderboard scores a model."""
    cols = [c for cs in groups.values() for c in cs]
    if not cols:
        return pd.DataFrame()
    per_window = wm_all.groupby(["cutoff", "metric"])[cols].mean()
    score = per_window.groupby("metric").mean()          # rows: metric, columns: seed runs
    rows = []
    for base, cs in groups.items():
        for c in cs:
            row = {"Model": base, "Seed": seed_of(c)}
            row.update(score[c].to_dict())
            rows.append(row)
    return pd.DataFrame(rows)


def _peers(model: str, board: pd.DataFrame, groups: Optional[Dict[str, List[str]]]) -> pd.DataFrame:
    """The rows a network is fairly compared with: the whole board, or (when models ran both ways) only
    the models in the same matched setup, so a recursive network is judged against recursive rivals."""
    if not groups:
        return board
    names = set().union(*[set(v) for v in groups.values() if model in v]) if any(model in v for v in groups.values()) \
        else set(board["Model"])
    return board[board["Model"].isin(names)]


def _comparators(board: pd.DataFrame, rank_by: str, benchmark: Optional[str]) -> dict:
    others = board[~board["Library"].isin(["NeuralForecast", "Combination"])]
    others = others[others["Model"] != benchmark] if benchmark else others
    best = others.sort_values(rank_by).iloc[0] if not others.empty and others[rank_by].notna().any() else None
    bench = (board.loc[board["Model"] == benchmark, rank_by].iloc[0]
             if benchmark and benchmark in board["Model"].values else np.nan)
    return {"best_name": None if best is None else best["Model"],
            "best_score": np.nan if best is None else best[rank_by],
            "bench_score": bench}


def seed_statistics(seed_table: pd.DataFrame, board: pd.DataFrame, rank_by: str,
                    benchmark: Optional[str], base_seed: int,
                    groups: Optional[Dict[str, List[str]]] = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add rank / beats columns to the per-seed table and summarise each network's seeds.

    groups: {'recursive': [...], 'direct': [...]} when models ran both ways; each network is then ranked
    and compared only within its own matched setup. Returns (seed_table, summary), all in rank_by.
    """
    if seed_table.empty or rank_by not in seed_table.columns:
        return seed_table, pd.DataFrame()
    st = seed_table.copy()
    ranks, beat_b, rival, beat_best = [], [], [], []
    for _, r in st.iterrows():
        peers = _peers(r["Model"], board, groups)
        comp = _comparators(peers, rank_by, benchmark)
        rivals = peers.loc[peers["Model"] != r["Model"], rank_by].dropna()
        ranks.append(int((rivals < r[rank_by]).sum()) + 1)
        beat_b.append(bool(r[rank_by] < comp["bench_score"]) if not np.isnan(comp["bench_score"]) else np.nan)
        rival.append(comp["best_name"])
        beat_best.append(bool(r[rank_by] < comp["best_score"]) if not np.isnan(comp["best_score"]) else np.nan)
    st["Rank if this run were on the board"] = ranks
    if benchmark:
        st[f"Beats {benchmark}"] = beat_b
    st["Best non-network rival"] = rival
    st["Beats that rival"] = beat_best

    rows = []
    for model, g in st.groupby("Model", sort=False):
        x = g[rank_by].dropna().to_numpy(dtype=float)
        n = len(x)
        mean, sd = float(np.mean(x)), float(np.std(x, ddof=1)) if n > 1 else np.nan
        half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else np.nan
        q1, med, q3 = (float(v) for v in np.percentile(x, [25, 50, 75]))
        row = {"Network": model, "Seeds": n, "Mean": mean, "Median": med, "SD": sd,
               "Min": float(x.min()), "Max": float(x.max()), "Q1": q1, "Q3": q3,
               "CV %": sd / mean * 100 if n > 1 and mean else np.nan,
               "95% CI low": mean - half, "95% CI high": mean + half,
               "Best rank": int(g["Rank if this run were on the board"].min()),
               "Worst rank": int(g["Rank if this run were on the board"].max())}
        if benchmark:
            row[f"Beats {benchmark}"] = f"{int(g[f'Beats {benchmark}'].sum())}/{n}"
        row["Best non-network rival"] = g["Best non-network rival"].iloc[0]
        row["Beats that rival"] = f"{int(g['Beats that rival'].fillna(False).sum())}/{n}"
        base = g.loc[g["Seed"] == base_seed, rank_by]
        row[f"Seed {base_seed} alone"] = float(base.iloc[0]) if not base.empty else np.nan
        rows.append(row)
    return st, pd.DataFrame(rows)


def seed_findings(summary: pd.DataFrame, board: pd.DataFrame, rank_by: str, benchmark: Optional[str]) -> List[str]:
    """Plain-English sentences about the seed spread, for the summary and the Diagnostics tab."""
    out: List[str] = []
    if summary.empty:
        return out
    score = board.set_index("Model")[rank_by]
    for _, r in summary.iterrows():
        n = int(r["Seeds"])
        rival = r.get("Best non-network rival")
        line = (f"**{r['Network']}** over {n} seeds: mean {rank_by} {r['Mean']:.3f}, median {r['Median']:.3f}, "
                f"SD {r['SD']:.3f}, range {r['Min']:.3f}–{r['Max']:.3f}; a single run would rank "
                f"{int(r['Best rank'])}–{int(r['Worst rank'])}.")
        if isinstance(rival, str) and rival in score:
            line += f" It beats {rival} (the best non-network model in its setup) in {r['Beats that rival']} seeds."
        out.append(line)
        if isinstance(rival, str) and rival in score and not np.isnan(r.get("95% CI low", np.nan)):
            lo, hi, best = r["95% CI low"], r["95% CI high"], score[rival]
            if lo <= best <= hi:
                out.append(f"{rival}'s {rank_by} ({best:.3f}) sits inside {r['Network']}'s 95% "
                           f"interval for the mean ({lo:.3f}–{hi:.3f}): with {n} seeds the two can't be told apart.")
    return out
