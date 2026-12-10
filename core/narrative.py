"""
narrative.py
"Explain these results": a plain-English read of the back-test.

Two layers:
  1. rule_based_summary(): always available, no API key, deterministic. Reads the
     leaderboard, coverage and horizon profile and states what they mean.
  2. llm_summary(): optional. If an Anthropic API key is set in st.secrets, the same
     facts are sent to Claude for a more conversational write-up. The key never lives
     in the code or the repo.
"""

from __future__ import annotations

import json
from typing import List, Optional

import numpy as np
import pandas as pd


def _fmt(x: float, nd: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def rule_based_summary(board: pd.DataFrame, coverage: pd.DataFrame, horizon: pd.DataFrame,
                       benchmark: Optional[str], rank_by: str, h: int, freq_label: str,
                       verdict: Optional[dict] = None, seed_lines: Optional[List[str]] = None) -> List[str]:
    """Bullet points a non-specialist can follow. Each one is a claim the tables support."""
    out: List[str] = []
    if board.empty:
        return out
    best = board.iloc[0]
    unit = {"Hourly": "hour", "Daily": "day", "Business daily": "business day", "Weekly": "week",
            "Monthly": "month", "Quarterly": "quarter", "Yearly": "year"}.get(freq_label, "period")

    out.append(f"**{best['Model']}** ({best['Library']}) has the lowest average {rank_by} "
               f"({_fmt(best[rank_by], 3)}) across the back-test windows, forecasting {h} {unit}s ahead.")

    if "MASE" in board.columns:
        n_beat = int((board["MASE"] < 1).sum())
        out.append(f"{n_beat} of {len(board)} models have MASE below 1, i.e. beat a seasonal-naive forecast "
                   "on the training data. MASE above 1 means that model would have done worse than simply "
                   "repeating last season.")

    if benchmark and "vs benchmark" in board.columns:
        b = board.loc[board["Model"] == benchmark]
        losers = board.loc[(board["vs benchmark"] < 0) & (board["Model"] != benchmark), "Model"].tolist()
        rank_b = int(b["Rank"].iloc[0]) if not b.empty else None
        if losers:
            out.append(f"{', '.join(losers)} did worse than the {benchmark} benchmark. A complex model "
                       "losing to 'same as last season' usually means it is over-fitting or missing a regime change.")
        elif rank_b:
            out.append(f"Every model beat the {benchmark} benchmark (ranked {rank_b} of {len(board)}). "
                       f"The best cut its {rank_by} by {_fmt(best.get('vs benchmark', np.nan), 0)}%.")

    spread_col = f"{rank_by} ± windows"
    if spread_col in board.columns and len(board) > 1:
        top = board.head(3)
        gap = board[rank_by].iloc[1] - board[rank_by].iloc[0]
        if gap < top[spread_col].mean():
            out.append(f"The top models are close: the gap between #1 and #2 ({_fmt(gap, 3)}) is smaller than "
                       f"how much their scores move from window to window (±{_fmt(top[spread_col].mean(), 3)}). "
                       "Treat them as a tie rather than a clear winner.")

    if verdict and verdict.get("text"):
        out.insert(1, ("⚠️ " if verdict.get("level") == "warn" else "") + verdict["text"])
    if seed_lines:
        out += seed_lines

    if "Combo" in board["Model"].values:
        r = int(board.loc[board["Model"] == "Combo", "Rank"].iloc[0])
        out.append(f"The simple average of all models (Combo) ranks {r} of {len(board)}. "
                   + ("Averaging beat most individual models, a common finding: different models' errors partly cancel."
                      if r <= max(2, len(board) // 3) else
                      "Here averaging didn't help much, which happens when several members share the same mistake."))

    if not coverage.empty:
        for lv in (80, 95):
            col = f"{lv}% band covers"
            if col in coverage.columns:
                c = coverage.set_index("Model")[col].dropna()
                over = c[c < lv - 15].index.tolist()
                if over:
                    out.append(f"Overconfident {lv}% intervals: {', '.join(over)} covered under {lv - 15}% of actuals. "
                               "Their bands are too narrow to trust as stated.")
                break

    if not horizon.empty:
        metric = horizon.columns[-1]
        b = horizon[horizon["Model"] == best["Model"]].sort_values("step")
        if len(b) >= 2 and b[metric].iloc[0] > 0:
            ratio = b[metric].iloc[-1] / b[metric].iloc[0]
            out.append(f"{best['Model']}'s error at step {int(b['step'].iloc[-1])} is {ratio:.1f}× its error at step 1: "
                       "uncertainty compounds the further out you forecast.")
    return out


def llm_summary(api_key: str, facts: dict, model: str = "claude-sonnet-5-5") -> str:
    """Ask Claude to explain the results. Only aggregate numbers are sent, never the raw data."""
    import anthropic  # optional dependency, imported only when a key is configured
    client = anthropic.Anthropic(api_key=api_key)
    prompt = (
        "You are helping a data-analytics student explain a forecasting back-test to a class. "
        "Using ONLY the JSON facts below, write 4-6 short plain-English bullet points: which model won and "
        "by how much, whether it beat the seasonal-naive benchmark, whether the intervals are well calibrated, "
        "and one caveat. No hype, no claims beyond the numbers.\n\n" + json.dumps(facts, default=str)[:12000]
    )
    msg = client.messages.create(model=model, max_tokens=600, messages=[{"role": "user", "content": prompt}])
    return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
