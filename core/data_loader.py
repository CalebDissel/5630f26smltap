"""
data_loader.py
Turn whatever CSV a user uploads into the one table every Nixtla library reads:

    unique_id | ds (datetime) | y (float)

Every problem raises DataError with a message written for the person using the app,
so the UI can show it as-is instead of a stack trace.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd


class DataError(ValueError):
    """A problem with the user's data, worded so it can be shown in the app."""


# How each frequency behaves: a readable label, its seasonal period, and a sensible default horizon.
# Nixtla wants a pandas offset alias; we normalise to the "start" versions (MS, QS, YS) because
# month-start dates are what most CSVs contain and what the course templates use.
FREQ_INFO = {
    "h": ("Hourly", 24, 24),
    "D": ("Daily", 7, 14),
    "B": ("Business daily", 5, 10),
    "W": ("Weekly", 52, 13),
    "MS": ("Monthly", 12, 12),
    "QS": ("Quarterly", 4, 8),
    "YS": ("Yearly", 1, 5),
}

MIN_ROWS = 12  # below this nothing in the app can produce a meaningful back-test


@dataclass
class PreparedData:
    """A clean, regular series (or panel of series) ready for StatsForecast, MLForecast and NeuralForecast."""

    df: pd.DataFrame                      # columns: unique_id, ds, y
    freq: str                             # pandas offset alias, e.g. 'MS' or 'W-SUN'
    freq_label: str                       # 'Monthly', 'Weekly', ...
    season_length: int                    # 12 for monthly, 52 for weekly, ...
    default_h: int                        # a sensible starting horizon
    report: List[str] = field(default_factory=list)   # plain-language log of what we changed
    warnings: List[str] = field(default_factory=list) # things that make the results questionable

    @property
    def n_series(self) -> int:
        return self.df["unique_id"].nunique()

    @property
    def min_length(self) -> int:
        return int(self.df.groupby("unique_id").size().min())


# ---------------------------------------------------------------------------
# 1. Reading the file
# ---------------------------------------------------------------------------

def read_csv(file) -> pd.DataFrame:
    """Read an uploaded CSV (path, bytes or file-like). Sniffs the delimiter and falls back to latin-1."""
    raw = file.read() if hasattr(file, "read") else open(file, "rb").read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if not raw or not raw.strip():
        raise DataError("The file is empty.")

    df = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text = raw.decode(encoding)
            # detect commas, semicolons, tabs or pipes (and nothing else: an unrestricted
            # sniffer will happily pick a letter as the delimiter of a one-column file)
            try:
                sep = csv.Sniffer().sniff(text[:20_000], delimiters=",;\t|").delimiter
            except csv.Error:
                sep = ","
            df = pd.read_csv(io.StringIO(text), sep=sep)
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
            raise DataError(f"That file couldn't be read as a CSV ({str(e).splitlines()[0]}). "
                            "Check that it's a plain comma-separated file with one header row.") from e
    if df is None:
        raise DataError("The file's text encoding couldn't be read. Save it as UTF-8 CSV and try again.")

    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")
    if df.empty:
        raise DataError("The file has a header but no data rows.")
    if df.shape[1] < 2:
        raise DataError("The file needs at least two columns: a date column and a numeric column.")
    return df


# ---------------------------------------------------------------------------
# 2. Guessing which columns are dates and which are numbers
# ---------------------------------------------------------------------------

def _looks_like_years(s: pd.Series) -> bool:
    """Integer columns such as 1990, 1991, ... are dates too (yearly data)."""
    v = pd.to_numeric(s, errors="coerce").dropna()
    return len(v) > 0 and bool(((v % 1 == 0) & v.between(1800, 2200)).all())


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse a column to datetimes. Unparseable cells become NaT (counted and reported later)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s)
    if pd.api.types.is_numeric_dtype(s):
        if _looks_like_years(s):
            return pd.to_datetime(s.astype("Int64").astype(str), format="%Y", errors="coerce")
        return pd.Series(pd.NaT, index=s.index)  # plain numbers are not dates
    return pd.to_datetime(s.astype(str).str.strip(), errors="coerce", format="mixed")


def coerce_numeric(s: pd.Series) -> pd.Series:
    """Numbers stored as text ('1,234', '$5', '12%') become floats; anything else becomes NaN."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = s.astype(str).str.replace(r"[,\s$%€£]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


_DATE_WORDS = ("date", "time", "ds", "month", "week", "period", "day", "quarter")
_NOT_A_TIMELINE = ("built", "since", "birth", "founded", "open")


def _date_rank(col: str, s: pd.Series) -> tuple:
    """Lower sorts first. A column NAMED like a timeline beats one that merely parses as dates
    (e.g. 'Year Built' in a housing file), and real dates beat bare year numbers."""
    name = str(col).lower()
    named = any(w in name.replace("_", " ").split() or name == w or name.startswith(w) or name.endswith(w)
                for w in _DATE_WORDS)
    attribute = any(w in name for w in _NOT_A_TIMELINE)
    years_only = pd.api.types.is_numeric_dtype(s)
    uniqueness = s.nunique() / max(len(s), 1)      # a timeline rarely repeats a date many times
    return (attribute, not named, years_only, -uniqueness)


def date_candidates(df: pd.DataFrame) -> List[str]:
    """Columns where at least 90% of non-empty cells parse as dates, best guess first."""
    found = []
    for col in df.columns:
        s = df[col].dropna().head(500)
        if s.empty:
            continue
        if parse_dates(s).notna().mean() >= 0.9:
            found.append(col)
    return sorted(found, key=lambda c: _date_rank(c, df[c].dropna()))


def numeric_candidates(df: pd.DataFrame, exclude: Optional[List[str]] = None) -> List[str]:
    """Columns where at least 90% of non-empty cells are numbers."""
    exclude = set(exclude or [])
    out = []
    for col in df.columns:
        if col in exclude:
            continue
        s = df[col].dropna()
        if not s.empty and coerce_numeric(s).notna().mean() >= 0.9:
            out.append(col)
    return out


def id_candidates(df: pd.DataFrame, exclude: Optional[List[str]] = None, max_series: int = 50) -> List[str]:
    """Text columns with a handful of repeated values: those can label several series (a panel)."""
    exclude = set(exclude or [])
    out = []
    for col in df.columns:
        if col in exclude or pd.api.types.is_float_dtype(df[col]):
            continue
        n = df[col].nunique(dropna=True)
        if 2 <= n <= max_series and n < len(df) / 3:
            out.append(col)
    return out


# ---------------------------------------------------------------------------
# 3. Frequency: Nixtla needs every series on a regular grid
# ---------------------------------------------------------------------------

def _snap_to_frequency(ds: pd.Series) -> tuple[pd.Series, str]:
    """Work out the frequency from the typical gap between dates, and snap dates onto that grid.

    Snapping means 2020-01-31 and 2020-01-01 both become the month 2020-01 (stored as 2020-01-01),
    which removes the 'MS vs M' headaches before they reach Nixtla.
    """
    unique = pd.Series(ds.dropna().sort_values().unique())
    if len(unique) < 3:
        raise DataError(f"Only {len(unique)} distinct dates. A forecast needs a real history, "
                        f"at least {MIN_ROWS} periods.")
    gap_days = unique.diff().dt.total_seconds().div(86400).median()

    if gap_days < 0.9:                      # hourly
        return ds.dt.floor("h"), "h"
    if gap_days < 1.5:                      # daily (business daily if weekends never appear)
        weekend_share = ds.dt.dayofweek.isin([5, 6]).mean()
        return ds.dt.normalize(), ("B" if weekend_share == 0 else "D")
    if gap_days < 10:                       # weekly, anchored on the most common weekday
        anchor = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"][int(ds.dt.dayofweek.mode().iloc[0])]
        freq = f"W-{anchor}"
        return ds.dt.to_period(freq).dt.end_time.dt.normalize(), freq
    if gap_days < 45:                       # monthly
        return ds.dt.to_period("M").dt.to_timestamp(), "MS"
    if gap_days < 135:                      # quarterly
        return ds.dt.to_period("Q").dt.to_timestamp(), "QS"
    return ds.dt.to_period("Y").dt.to_timestamp(), "YS"


def freq_info(freq: str) -> tuple[str, int, int]:
    """(label, season_length, default horizon) for an offset alias such as 'W-SUN'."""
    key = "W" if freq.startswith("W") else freq
    return FREQ_INFO.get(key, ("Custom", 1, 10))


# ---------------------------------------------------------------------------
# 4. The main entry point
# ---------------------------------------------------------------------------

MISSING_METHODS = {
    "interpolate": "Linear interpolation between neighbours",
    "ffill": "Carry the last value forward",
    "zero": "Fill with 0 (for counts, where a missing period means nothing happened)",
}


def prepare_series(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    id_col: Optional[str] = None,
    missing: str = "interpolate",
    duplicates: str = "mean",
) -> PreparedData:
    """Validate and clean the chosen columns into Nixtla's long format.

    Steps (each one is logged in `report` so the app can show exactly what happened):
      1. parse dates and numbers, dropping rows where either can't be read
      2. merge duplicate dates (mean or sum)
      3. detect the frequency and snap dates to it
      4. fill gaps so every series is on a regular grid (Nixtla's lags assume no holes)
    """
    if date_col == target_col:
        raise DataError("The date column and the target column must be different columns.")
    for col in [date_col, target_col] + ([id_col] if id_col else []):
        if col not in df.columns:
            raise DataError(f"Column '{col}' isn't in the file.")
    report: List[str] = []

    # 1. dates and numbers
    ds = parse_dates(df[date_col])
    if ds.notna().sum() == 0:
        raise DataError(f"None of the values in '{date_col}' could be read as dates. "
                        "Pick the column that holds dates (e.g. 2024-01-31 or Jan 2024).")
    bad_dates = int((ds.isna() & df[date_col].notna()).sum())
    if bad_dates / len(df) > 0.2:
        raise DataError(f"{bad_dates} of {len(df)} values in '{date_col}' aren't dates. "
                        "Is this really the date column?")

    y = coerce_numeric(df[target_col])
    if y.notna().sum() == 0:
        raise DataError(f"'{target_col}' has no numbers in it, so it can't be forecast. Pick a numeric column.")
    text_values = int((y.isna() & df[target_col].notna()).sum())
    if text_values / len(df) > 0.2:
        raise DataError(f"{text_values} of {len(df)} values in '{target_col}' are text, not numbers. "
                        "Pick a numeric column.")

    out = pd.DataFrame({
        "unique_id": df[id_col].astype(str).values if id_col else "series_1",
        "ds": ds.values,
        "y": y.values,
    })
    n_before = len(out)
    out = out.dropna(subset=["ds"])
    if bad_dates:
        report.append(f"Dropped {bad_dates} row(s) whose date couldn't be read.")
    if text_values:
        report.append(f"Treated {text_values} non-numeric value(s) in '{target_col}' as missing.")

    # 3. frequency (decided on the longest series, then applied to all)
    longest = out["unique_id"].value_counts().idxmax()
    _, freq = _snap_to_frequency(out.loc[out["unique_id"] == longest, "ds"])
    if freq.startswith("W"):
        out["ds"] = out["ds"].dt.to_period(freq).dt.end_time.dt.normalize()
    elif freq in ("MS", "QS", "YS"):
        out["ds"] = out["ds"].dt.to_period(freq[0]).dt.to_timestamp()
    elif freq == "h":
        out["ds"] = out["ds"].dt.floor("h")
    else:
        out["ds"] = out["ds"].dt.normalize()

    # 2. duplicates (after snapping, two dates in the same month are duplicates too)
    warnings: List[str] = []
    n_dupes = int(out.duplicated(["unique_id", "ds"]).sum())
    if n_dupes:
        rows_per_date = len(out) / max(len(out) - n_dupes, 1)
        out = out.groupby(["unique_id", "ds"], as_index=False)["y"].agg(duplicates)
        report.append(f"Merged {n_dupes} duplicate date(s) by taking the {duplicates}.")
        if rows_per_date >= 2:
            warnings.append(
                f"Each date appears about {rows_per_date:.0f} times, so this looks like cross-sectional data "
                f"(many items per date), not one time series. The app averaged them into one series. "
                "If each row is a different item, choose a Series ID column, or check that "
                f"'{date_col}' is really the time axis.")

    # 4. regular grid + missing values, one series at a time
    filled_total, pieces = 0, []
    for uid, g in out.sort_values("ds").groupby("unique_id"):
        full_idx = pd.date_range(g["ds"].min(), g["ds"].max(), freq=freq)
        g = g.set_index("ds").reindex(full_idx)
        g.index.name = "ds"
        g["unique_id"] = uid
        n_missing = int(g["y"].isna().sum())
        if n_missing:
            filled_total += n_missing
            if missing == "interpolate":
                g["y"] = g["y"].interpolate(method="linear", limit_direction="both")
            elif missing == "ffill":
                g["y"] = g["y"].ffill().bfill()
            elif missing == "zero":
                g["y"] = g["y"].fillna(0.0)
            else:
                raise DataError(f"Unknown missing-value method '{missing}'.")
        pieces.append(g.reset_index()[["unique_id", "ds", "y"]])
    out = pd.concat(pieces, ignore_index=True)
    if filled_total:
        report.append(f"Filled {filled_total} missing period(s): {MISSING_METHODS[missing].lower()}.")
        if filled_total / len(out) > 0.2:
            warnings.append(f"{filled_total / len(out):.0%} of the periods were missing and had to be filled in, "
                            "so much of what the models see is made up. Results will be unreliable.")

    label, season_length, default_h = freq_info(freq)
    lengths = out.groupby("unique_id").size()
    if lengths.min() < MIN_ROWS:
        short = lengths.idxmin()
        raise DataError(f"Series '{short}' has only {lengths.min()} {label.lower()} periods. "
                        f"The app needs at least {MIN_ROWS} to hold some out for testing.")

    report.insert(0, f"Read {n_before} rows → {len(out)} {label.lower()} observations"
                     + (f" across {lengths.size} series." if lengths.size > 1 else "."))
    return PreparedData(df=out, freq=freq, freq_label=label, season_length=season_length,
                        default_h=default_h, report=report, warnings=warnings)


def filter_date_range(data: PreparedData, start=None, end=None) -> PreparedData:
    """Keep only [start, end]. Used by the 'train on a window' control (e.g. only after a break)."""
    df = data.df
    if start is not None:
        df = df[df["ds"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["ds"] <= pd.Timestamp(end)]
    if df.groupby("unique_id").size().min() < MIN_ROWS:
        raise DataError(f"That date range leaves fewer than {MIN_ROWS} periods. Widen it.")
    return PreparedData(df=df.reset_index(drop=True), freq=data.freq, freq_label=data.freq_label,
                        season_length=data.season_length, default_h=data.default_h, report=data.report,
                        warnings=getattr(data, "warnings", []))


def backtest_requirements(n_obs: int, h: int, n_windows: int, step_size: int,
                          season_length: int, input_size: int = 0) -> Optional[str]:
    """Return None if the series is long enough for this back-test, else a message saying what to change.

    The FIRST window has the least training data: everything except h + step*(n_windows-1) points.
    It still needs about two seasons (so seasonal models can see the pattern twice) and, for the
    networks, one input window plus one horizon to train on.
    """
    held_out = h + step_size * (n_windows - 1)
    min_train = max(2 * season_length if season_length > 1 else 8, input_size + h, 8)
    if n_obs - held_out >= min_train:
        return None
    return (f"The shortest series has {n_obs} periods. This back-test holds out {held_out} "
            f"(horizon {h} + {n_windows - 1} more window(s) × step {step_size}) and still needs about "
            f"{min_train} to train on, so it needs {held_out + min_train}. "
            "Try a shorter horizon, fewer windows, a smaller network input size, or a wider date range.")
