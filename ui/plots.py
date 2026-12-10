"""
plots.py
Every chart in the app, built with Plotly.

Design rules followed throughout (so charts read as one system):
  - one y-axis per chart (never two scales); different measures get their own panel
  - a model keeps the SAME color in every chart (color follows the entity, not its rank)
  - categorical colors come in a fixed, colorblind-checked order; anything past 8 is gray
  - 2px lines, recessive gridlines, actuals always in neutral ink so forecasts stand out
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Validated categorical order (adjacent pairs pass CVD ΔE ≥ 8 in light and dark mode)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
MUTED = "#a9a9a9"           # benchmark / "other" series
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'
BENCHMARKS = {"SeasonalNaive", "Naive", "RWDrift"}


def model_colors(models: List[str]) -> Dict[str, str]:
    """Stable model → color map. Benchmarks are always muted gray; the rest take slots in the order
    the models were run (not by rank, so a re-run that reorders the leaderboard doesn't repaint)."""
    colors, i = {}, 0
    for m in models:
        if m in BENCHMARKS:
            colors[m] = MUTED
        else:
            colors[m] = SERIES[i] if i < len(SERIES) else MUTED
            i += 1
    return colors


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _style(fig: go.Figure, title: Optional[str] = None, height: int = 420, legend: bool = True) -> go.Figure:
    # title sits at the very top, the legend in its own row just above the plot area
    top = (34 if title else 8) + (30 if legend else 0)
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left", xref="paper",
                   y=1, yref="container", yanchor="top", pad=dict(t=8)) if title else None,
        height=height, font=dict(family=FONT, size=12, color=INK_2),
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=72, r=24, t=top + 10, b=52),  # explicit: automargin is unreliable inside Streamlit tabs
        hovermode="x unified", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(color=INK_2)),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, automargin=True)
    return fig


def _add_events(fig: go.Figure, events: Optional[Dict[str, str]], **kw) -> None:
    """Dashed vertical markers for known events (e.g. 'ChatGPT released')."""
    for label, date in (events or {}).items():
        x = pd.Timestamp(date)
        fig.add_vline(x=x, line=dict(color=INK_2, width=1, dash="dash"), **kw)
        fig.add_annotation(x=x, y=1, yref="paper", text=label, showarrow=False, xanchor="left",
                           yanchor="top", font=dict(size=11, color=INK_2), xshift=4, **kw)


# ---------------------------------------------------------------------------
# Data & EDA
# ---------------------------------------------------------------------------

def series_chart(df: pd.DataFrame, title: str = "", events: Optional[Dict[str, str]] = None,
                 y_label: str = "y", log_y: bool = False) -> go.Figure:
    fig = go.Figure()
    ids = df["unique_id"].unique()
    for i, uid in enumerate(ids):
        g = df[df["unique_id"] == uid]
        fig.add_trace(go.Scatter(x=g["ds"], y=g["y"], name=str(uid), mode="lines",
                                 line=dict(width=2, color=SERIES[i] if len(ids) > 1 and i < 8 else (INK if len(ids) == 1 else MUTED)),
                                 hovertemplate="%{y:,.4~g}<extra>" + str(uid) + "</extra>"))
    _add_events(fig, events)
    fig.update_yaxes(title_text=y_label, type="log" if log_y else "linear")
    return _style(fig, title, legend=len(ids) > 1)


def stl_chart(decomp: pd.DataFrame, title: str = "STL decomposition") -> go.Figure:
    parts = ["observed", "trend", "seasonal", "remainder"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        subplot_titles=[p.capitalize() for p in parts])
    for r, p in enumerate(parts, start=1):
        if p == "remainder":
            fig.add_trace(go.Bar(x=decomp.index, y=decomp[p], marker_color=SERIES[0], name=p), row=r, col=1)
        else:
            fig.add_trace(go.Scatter(x=decomp.index, y=decomp[p], mode="lines", name=p,
                                     line=dict(width=2, color=INK if p == "observed" else SERIES[0])), row=r, col=1)
    fig.update_annotations(font=dict(size=12, color=INK_2), x=0, xanchor="left")
    return _style(fig, title, height=640, legend=False)


def acf_chart(ac: pd.DataFrame, which: str = "acf", season_length: int = 1) -> go.Figure:
    """Stem plot. Bars outside the gray band are statistically non-zero; seasonal lags are darker."""
    d = ac[ac["lag"] > 0]
    colors = [SERIES[0] if (season_length > 1 and lag % season_length == 0) else BLUE_RAMP[2] for lag in d["lag"]]
    fig = go.Figure(go.Bar(x=d["lag"], y=d[which], marker_color=colors, width=0.4,
                           hovertemplate="lag %{x}: %{y:.3f}<extra></extra>"))
    band = float(d["band"].iloc[0])
    fig.add_hrect(y0=-band, y1=band, fillcolor="rgba(102,102,102,0.12)", line_width=0)
    fig.update_xaxes(title_text="lag")
    return _style(fig, which.upper() + (" (darker bars = seasonal lags)" if season_length > 1 else ""),
                  height=300, legend=False)


def seasonal_chart(prof: pd.DataFrame) -> go.Figure:
    """One line per year over the seasonal position; years go light → dark (sequential = order)."""
    years = sorted(prof["year"].unique())
    ramp = [BLUE_RAMP[min(int(i * (len(BLUE_RAMP) - 1) / max(len(years) - 1, 1)), len(BLUE_RAMP) - 1)]
            for i in range(len(years))]
    fig = go.Figure()
    for y, c in zip(years, ramp):
        g = prof[prof["year"] == y]
        fig.add_trace(go.Scatter(x=g["position"], y=g["y"], mode="lines", name=y, line=dict(width=2, color=c),
                                 hovertemplate=y + ": %{y:,.4~g}<extra></extra>"))
    fig.update_xaxes(title_text=prof.attrs.get("position_label", "season"))
    fig = _style(fig, "Seasonal profile: each line is a year (darker = more recent)", height=380)
    fig.update_layout(hovermode="closest", legend=dict(orientation="v", x=1.01, y=1, yanchor="top"))
    return fig


def transform_chart(original: pd.Series, transformed: pd.Series, label: str) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=["Original", label])
    fig.add_trace(go.Scatter(x=original.index, y=original, mode="lines", line=dict(width=2, color=INK)), row=1, col=1)
    fig.add_trace(go.Scatter(x=transformed.index, y=transformed, mode="lines", line=dict(width=2, color=SERIES[0])),
                  row=2, col=1)
    fig.update_annotations(font=dict(size=12, color=INK_2), x=0, xanchor="left")
    return _style(fig, None, height=460, legend=False)


# ---------------------------------------------------------------------------
# Back-test & leaderboard
# ---------------------------------------------------------------------------

def leaderboard_chart(board: pd.DataFrame, metric: str, benchmark: Optional[str]) -> go.Figure:
    """Horizontal bars, best at top. One hue (it's magnitude); the benchmark is gray with a reference line."""
    d = board.dropna(subset=[metric]).sort_values(metric, ascending=False)
    colors = [MUTED if m == benchmark else SERIES[0] for m in d["Model"]]
    fig = go.Figure(go.Bar(x=d[metric], y=d["Model"], orientation="h", marker_color=colors,
                           text=[f"{v:,.3g}" for v in d[metric]], textposition="outside",
                           textfont=dict(color=INK_2), hovertemplate="%{y}: %{x:,.4g}<extra></extra>"))
    if metric == "MASE":
        fig.add_vline(x=1, line=dict(color=INK_2, width=1, dash="dot"))
        fig.add_annotation(x=1, y=1.02, yref="paper", text="MASE = 1 (seasonal naive in-sample)",
                           showarrow=False, font=dict(size=11, color=INK_2), xanchor="left")
    elif benchmark and benchmark in d["Model"].values:
        fig.add_vline(x=float(d.loc[d["Model"] == benchmark, metric].iloc[0]), line=dict(color=INK_2, width=1, dash="dot"))
    fig.update_xaxes(title_text=f"{metric} (lower is better)", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    fig = _style(fig, f"Average {metric} across back-test windows", height=max(280, 34 * len(d) + 80), legend=False)
    fig.update_layout(hovermode="closest")
    return fig


def backtest_chart(cv: pd.DataFrame, history: pd.DataFrame, models: List[str], colors: Dict[str, str],
                   uid: str, levels: Optional[List[int]] = None, events: Optional[Dict[str, str]] = None,
                   lookback: int = 0, log_y: bool = False) -> go.Figure:
    """Actuals in ink, each model's forecast for every window in its color, test windows shaded.
    The first model listed also gets its widest interval band."""
    hist = history[history["unique_id"] == uid]
    c = cv[cv["unique_id"] == uid]
    if lookback:
        start = c["ds"].min() - (c["ds"].max() - c["ds"].min()) * lookback
        hist = hist[hist["ds"] >= start]
    fig = go.Figure()
    for cutoff, w in c.groupby("cutoff"):
        fig.add_vrect(x0=w["ds"].min(), x1=w["ds"].max(), fillcolor="rgba(102,102,102,0.07)", line_width=0)
    fig.add_trace(go.Scatter(x=hist["ds"], y=hist["y"], name="Actual", mode="lines",
                             line=dict(width=2, color=INK), hovertemplate="%{y:,.4~g}<extra>Actual</extra>"))
    if levels and models:
        lv = max(levels)
        lo, hi = f"{models[0]}-lo-{lv}", f"{models[0]}-hi-{lv}"
        if lo in c.columns:
            for i, (cutoff, w) in enumerate(c.groupby("cutoff")):
                fig.add_trace(go.Scatter(x=list(w["ds"]) + list(w["ds"][::-1]), y=list(w[hi]) + list(w[lo][::-1]),
                                         fill="toself", fillcolor=_hex_to_rgba(colors[models[0]], 0.14),
                                         line=dict(width=0), hoverinfo="skip", showlegend=i == 0,
                                         name=f"{models[0]} {lv}% interval"))
    for m in models:
        for i, (cutoff, w) in enumerate(c.groupby("cutoff")):
            fig.add_trace(go.Scatter(x=w["ds"], y=w[m], name=m, legendgroup=m, showlegend=i == 0, mode="lines",
                                     line=dict(width=2, color=colors.get(m, MUTED),
                                               dash="dot" if m in BENCHMARKS else "solid"),
                                     hovertemplate="%{y:,.4~g}<extra>" + m + "</extra>"))
    _add_events(fig, events)
    fig.update_yaxes(type="log" if log_y else "linear")
    return _style(fig, "Back-test: each shaded block is one window the models never saw while training", height=460)


def horizon_chart(prof: pd.DataFrame, models: List[str], colors: Dict[str, str]) -> go.Figure:
    metric = prof.columns[-1]
    fig = go.Figure()
    for m in models:
        g = prof[prof["Model"] == m]
        fig.add_trace(go.Scatter(x=g["step"], y=g[metric], name=m, mode="lines+markers",
                                 line=dict(width=2, color=colors.get(m, MUTED), dash="dot" if m in BENCHMARKS else "solid"),
                                 marker=dict(size=8)))
    fig.update_xaxes(title_text="steps ahead", dtick=1 if prof["step"].max() <= 24 else None)
    fig.update_yaxes(title_text=metric)
    return _style(fig, "Error by forecast step: how fast accuracy decays", height=380)


def window_chart(wm: pd.DataFrame, models: List[str], metric: str, colors: Dict[str, str]) -> go.Figure:
    """Score per window (dot per model per cutoff): a winner on average can still lose individual windows."""
    d = wm[wm["metric"] == metric].groupby("cutoff")[models].mean().reset_index()
    fig = go.Figure()
    for m in models:
        fig.add_trace(go.Scatter(x=d["cutoff"], y=d[m], name=m, mode="lines+markers",
                                 line=dict(width=2, color=colors.get(m, MUTED), dash="dot" if m in BENCHMARKS else "solid"),
                                 marker=dict(size=8)))
    fig.update_xaxes(title_text="window cutoff (last training date)")
    fig.update_yaxes(title_text=metric)
    return _style(fig, f"{metric} in each window", height=360)


# ---------------------------------------------------------------------------
# Forecast & diagnostics
# ---------------------------------------------------------------------------

def forecast_chart(history: pd.DataFrame, fc: pd.DataFrame, models: List[str], colors: Dict[str, str],
                   uid: str, levels: Optional[List[int]] = None, band_model: Optional[str] = None,
                   tail: Optional[int] = None, log_y: bool = False) -> go.Figure:
    hist = history[history["unique_id"] == uid]
    if tail:
        hist = hist.tail(tail)
    f = fc[fc["unique_id"] == uid]
    fig = go.Figure()
    band_model = band_model or (models[0] if models else None)
    if levels and band_model:
        for lv, alpha in zip(sorted(levels, reverse=True), (0.12, 0.22)):
            lo, hi = f"{band_model}-lo-{lv}", f"{band_model}-hi-{lv}"
            if lo in f.columns:
                fig.add_trace(go.Scatter(x=list(f["ds"]) + list(f["ds"][::-1]), y=list(f[hi]) + list(f[lo][::-1]),
                                         fill="toself", fillcolor=_hex_to_rgba(colors.get(band_model, SERIES[0]), alpha),
                                         line=dict(width=0), name=f"{band_model} {lv}%", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist["ds"], y=hist["y"], name="Actual", mode="lines", line=dict(width=2, color=INK),
                             hovertemplate="%{y:,.4~g}<extra>Actual</extra>"))
    for m in models:
        if m in f.columns:
            # connect the forecast to the last actual so the line doesn't float
            x = [hist["ds"].iloc[-1]] + list(f["ds"])
            y = [hist["y"].iloc[-1]] + list(f[m])
            fig.add_trace(go.Scatter(x=x, y=y, name=m, mode="lines",
                                     line=dict(width=2, color=colors.get(m, MUTED), dash="dot" if m in BENCHMARKS else "solid"),
                                     hovertemplate="%{y:,.4~g}<extra>" + m + "</extra>"))
    fig.add_vline(x=hist["ds"].iloc[-1], line=dict(color=AXIS, width=1))
    fig.update_yaxes(type="log" if log_y else "linear")
    return _style(fig, "Forecast into the future", height=460)


def residual_charts(fitted: pd.DataFrame, season_length: int, model: str, color: str) -> go.Figure:
    from core.eda import autocorrelation
    r = (fitted["y"] - fitted["fitted"]).dropna()
    ds = fitted.loc[r.index, "ds"]
    ac = autocorrelation(r.reset_index(drop=True), nlags=max(2 * season_length, 12))
    fig = make_subplots(rows=2, cols=2, specs=[[{"colspan": 2}, None], [{}, {}]], vertical_spacing=0.14,
                        subplot_titles=[f"{model} residuals over time", "ACF of residuals", "Distribution"])
    fig.add_trace(go.Scatter(x=ds, y=r, mode="lines", line=dict(width=1.5, color=color)), row=1, col=1)
    fig.add_hline(y=0, line=dict(color=AXIS, width=1), row=1, col=1)
    d = ac[ac["lag"] > 0]
    fig.add_trace(go.Bar(x=d["lag"], y=d["acf"], marker_color=color, width=0.4), row=2, col=1)
    band = float(d["band"].iloc[0])
    fig.add_hrect(y0=-band, y1=band, fillcolor="rgba(102,102,102,0.12)", line_width=0, row=2, col=1)
    fig.add_trace(go.Histogram(x=r, marker_color=color, nbinsx=30), row=2, col=2)
    fig.update_annotations(font=dict(size=12, color=INK_2), x=0, xanchor="left")
    fig = _style(fig, None, height=560, legend=False)
    fig.update_layout(hovermode="closest")
    return fig


def seed_chart(runs: pd.DataFrame, history: pd.DataFrame, uid: str, color: str, model: str) -> go.Figure:
    """Min–max band and median across seeds, per window, against the actuals."""
    r = runs[runs["unique_id"] == uid]
    g = r.groupby(["cutoff", "ds"])["forecast"].agg(["min", "median", "max"]).reset_index()
    hist = history[(history["unique_id"] == uid) & (history["ds"] >= g["ds"].min() - (g["ds"].max() - g["ds"].min()))]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["ds"], y=hist["y"], name="Actual", mode="lines", line=dict(width=2, color=INK)))
    for i, (cutoff, w) in enumerate(g.groupby("cutoff")):
        fig.add_trace(go.Scatter(x=list(w["ds"]) + list(w["ds"][::-1]), y=list(w["max"]) + list(w["min"][::-1]),
                                 fill="toself", fillcolor=_hex_to_rgba(color, 0.2), line=dict(width=0),
                                 name="range across seeds", legendgroup="band", showlegend=i == 0, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=w["ds"], y=w["median"], name=f"{model} median of seeds", legendgroup="med",
                                 showlegend=i == 0, mode="lines", line=dict(width=2, color=color)))
    return _style(fig, f"{model}: same data, same settings, different random seeds", height=420)


def seed_score_chart(seed_table: pd.DataFrame, board: pd.DataFrame, metric: str, colors: Dict[str, str],
                     benchmark: Optional[str]) -> go.Figure:
    """One dot per seed for each network, its median as a bar, and every other model's score as a
    thin vertical line: does the seed-to-seed spread overlap the models it is compared with?"""
    fig = go.Figure()
    nets = list(dict.fromkeys(seed_table["Model"]))
    others = board[~board["Model"].isin(nets) & board[metric].notna()]
    # reference lines: the benchmark and the three best other models (more would bury the dots)
    keep = list(others.sort_values(metric)["Model"].head(3)) + ([benchmark] if benchmark else [])
    others = others[others["Model"].isin(keep)]
    for _, r in others.iterrows():
        is_bench = r["Model"] == benchmark
        fig.add_vline(x=r[metric], line=dict(color=MUTED if is_bench else AXIS, width=1,
                                             dash="dot" if is_bench else "solid"))
        fig.add_annotation(x=r[metric], y=1.0, yref="paper", text=r["Model"], showarrow=False, textangle=-90,
                           xanchor="left", yanchor="top", font=dict(size=10, color=INK_2))
    for i, net in enumerate(nets):
        g = seed_table[seed_table["Model"] == net]
        c = colors.get(net, SERIES[0])
        c = SERIES[i % len(SERIES)] if c == MUTED else c
        fig.add_trace(go.Scatter(x=g[metric], y=[net] * len(g), mode="markers", name=net,
                                 marker=dict(size=10, color=_hex_to_rgba(c, 0.75), line=dict(width=1, color=c)),
                                 text=[f"seed {s}" for s in g["Seed"]],
                                 hovertemplate="%{text}: %{x:.3f}<extra>" + net + "</extra>", showlegend=False))
        med = float(np.median(g[metric]))
        fig.add_trace(go.Scatter(x=[med], y=[net], mode="markers", marker=dict(symbol="line-ns", size=22,
                                 line=dict(width=3, color=INK)), name="median of seeds", showlegend=net == nets[0],
                                 hovertemplate=f"median: {med:.3f}<extra>{net}</extra>"))
    fig.update_xaxes(title=f"{metric} (each dot = one seed; lower is better)")
    fig = _style(fig, f"{metric} of every training run, against the best other models", height=200 + 70 * len(nets))
    fig.update_layout(hovermode="closest")
    return fig
