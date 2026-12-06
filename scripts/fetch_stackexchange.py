"""
fetch_stackexchange.py
Rebuild data/stackexchange_monthly.csv (and the weekly version) from the official
Stack Exchange API: the number of questions created on each site in each period.

Usage:
    export SE_API_KEY=your_key          # free at https://stackapps.com/apps/oauth/register
    python scripts/fetch_stackexchange.py --freq monthly
    python scripts/fetch_stackexchange.py --freq weekly

Why a key: without one the API allows 300 requests per day per IP; with one, 10,000.
One request = one site × one period, so the monthly file is ~800 requests and weekly ~3,600.
The key is not secret (it only raises the quota), but it still isn't committed to the repo.

How the count works: /questions?site=...&fromdate=...&todate=...&filter=total returns only
{"total": N}. Questions deleted since they were asked are not counted, which matters for the
most recent months: they haven't been around long enough for low-quality questions to be removed.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests

API = "https://api.stackexchange.com/2.3/questions"
SITES = {  # site parameter -> (label used in the CSV, first full period to fetch)
    "math": ("Mathematics", "2010-08-01"),
    "mathoverflow": ("MathOverflow", "2009-10-01"),
    "stats": ("Cross Validated", "2010-08-01"),
    "stackoverflow": ("Stack Overflow", "2008-08-01"),
}


def periods(start: str, end: str, freq: str) -> list[tuple[pd.Timestamp, int, int]]:
    """(label date, from_epoch, to_epoch) for every full period between start and end (UTC)."""
    if freq == "monthly":
        starts = pd.date_range(start, end, freq="MS", tz="UTC")
        label = lambda s: s.tz_localize(None)
        step = pd.offsets.MonthBegin(1)
    else:  # weeks run Monday 00:00 → Sunday 23:59:59 and are labelled by their Sunday
        starts = pd.date_range(pd.Timestamp(start).to_period("W-SUN").start_time, end, freq="W-MON", tz="UTC")
        label = lambda s: (s + pd.Timedelta(days=6)).tz_localize(None)
        step = pd.Timedelta(days=7)
    out = []
    for s in starts:
        e = s + step
        if e > pd.Timestamp(end, tz="UTC"):
            break  # skip the current, incomplete period
        out.append((label(s), int(s.timestamp()), int(e.timestamp()) - 1))
    return out


def count(site: str, frm: int, to: int, key: str | None, session: requests.Session) -> int:
    params = {"site": site, "fromdate": frm, "todate": to, "filter": "total"}
    if key:
        params["key"] = key
    for attempt in range(5):
        r = session.get(API, params=params, timeout=30)
        data = r.json()
        if "total" in data:
            if data.get("backoff"):          # the API asks clients to pause when it's busy
                time.sleep(int(data["backoff"]))
            return int(data["total"])
        time.sleep(2 ** attempt)             # throttled or transient error: back off and retry
    raise RuntimeError(f"API kept failing for {site} {frm}: {data}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freq", choices=["monthly", "weekly"], default="monthly")
    ap.add_argument("--end", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    args = ap.parse_args()
    key = os.environ.get("SE_API_KEY")
    if not key:
        print("Warning: no SE_API_KEY set; the 300 requests/day anonymous quota will run out.")

    rows, session = [], requests.Session()
    for site, (label, start) in SITES.items():
        ps = periods(start, args.end, args.freq)
        print(f"{label}: {len(ps)} {args.freq} periods")
        for d, frm, to in ps:
            rows.append({"site": label, ("month" if args.freq == "monthly" else "week"): d.date(),
                         "questions": count(site, frm, to, key, session)})
            time.sleep(0.05)
    out = f"data/stackexchange_{args.freq}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
