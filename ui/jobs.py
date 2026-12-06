"""
jobs.py
Long runs (back-tests, forecasts, seed studies) execute in a background thread on the
server instead of inside the browser session.

Why: Streamlit stops a session's script whenever the page reloads, the connection drops
(a laptop sleeps, a phone locks), or a widget changes mid-run, and a result that lived
in that script is lost. A job keeps going regardless, saves its result here, and any
later visit with the same data and settings picks it up instantly. Identical settings
never train twice, which also makes "warm it up before class" possible.
"""

from __future__ import annotations

import hashlib
import threading
import time
import traceback
from collections import OrderedDict
from typing import Callable, Optional

import pandas as pd
import streamlit as st

KEEP_FINISHED = 16  # finished jobs kept in memory; a result is a few MB


@st.cache_resource
def _store() -> dict:
    """One store per server process, shared by every browser session."""
    return {"jobs": OrderedDict(), "lock": threading.Lock()}


def job_key(kind: str, df: pd.DataFrame, *parts) -> str:
    """Same data + same settings → same key, so a finished job is found again."""
    h = hashlib.sha1(kind.encode())
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    for p in parts:
        h.update(repr(p).encode())
    return f"{kind}-{h.hexdigest()[:16]}"


def get(key: Optional[str]) -> Optional[dict]:
    return _store()["jobs"].get(key) if key else None


def start(key: str, fn: Callable[[Callable[[str, float], None]], object], **meta) -> dict:
    """Run fn(progress) in a background thread, unless that job is already running or done."""
    store = _store()
    with store["lock"]:
        job = store["jobs"].get(key)
        if job is not None and job["status"] in ("running", "done"):
            return job
        job = {"key": key, "status": "running", "msg": "Starting…", "frac": 0.0,
               "started": time.time(), "finished": None, "result": None, "error": None, **meta}
        store["jobs"][key] = job
        finished = [k for k, j in store["jobs"].items() if j["status"] != "running"]
        for k in finished[:max(0, len(finished) - KEEP_FINISHED)]:
            store["jobs"].pop(k, None)

    def progress(msg: str, frac: float) -> None:
        job["msg"], job["frac"] = msg, float(min(max(frac, 0.0), 1.0))

    def work() -> None:
        try:
            job["result"] = fn(progress)
            job["status"] = "done"
        except Exception as e:  # the UI shows it; the server keeps running
            job["error"], job["trace"] = e, traceback.format_exc()
            job["status"] = "error"
        job["finished"] = time.time()

    threading.Thread(target=work, name=key, daemon=True).start()
    return job


def elapsed(job: dict) -> float:
    return (job["finished"] or time.time()) - job["started"]


def watch(slots: list) -> None:
    """Called at the very END of the script, after every tab has rendered: show live progress for
    running jobs in their placeholders, then rerun once one finishes so the results appear.
    If the person navigates or changes a widget meanwhile, Streamlit interrupts this loop, not the job."""
    if not any(job["status"] == "running" for _, job, _ in slots):
        return
    while True:
        any_running = False
        for slot, job, label in slots:
            if job["status"] == "running":
                any_running = True
                slot.progress(job["frac"], text=f"{label}: {job['msg']}  ·  {elapsed(job):.0f}s "
                                                "(runs on the server: safe to switch tabs or leave)")
        if not any_running:
            break
        time.sleep(0.5)
    st.rerun()
