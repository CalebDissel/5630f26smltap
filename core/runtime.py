"""
runtime.py
Where is the app running: Streamlit Community Cloud (a small shared server) or your own
computer? The app says so in the sidebar and, on the cloud, offers to run heavy back-tests
on your computer instead (run_local.py), then load the results file back in.
"""

from __future__ import annotations

import os
import platform
from pathlib import Path

REPO_URL = "https://github.com/CalebDissel/5630f26smltap"
HEAVY_RUN = 30          # network trainings above which the cloud app suggests running locally


def where() -> str:
    """'cloud' or 'local'. FORECAST_STUDIO_RUNTIME=cloud|local overrides the guess."""
    forced = os.environ.get("FORECAST_STUDIO_RUNTIME", "").strip().lower()
    if forced in ("cloud", "local"):
        return forced
    here = Path(__file__).resolve()
    # Streamlit Community Cloud checks the repo out under /mount/src/<repo> and runs as 'appuser'
    if here.parts[:3] == ("/", "mount", "src") or os.environ.get("USER") == "appuser" \
            or os.environ.get("HOME") == "/home/appuser":
        return "cloud"
    return "local"


def describe() -> str:
    if where() == "cloud":
        # no CPU count here: os.cpu_count() reports the host machine, not the app's small share of it
        return "☁️ Running on Streamlit Community Cloud (a small shared server)."
    cpus = os.cpu_count() or "?"
    system = {"Darwin": "macOS", "Windows": "Windows", "Linux": "Linux"}.get(platform.system(), platform.system())
    return f"💻 Running on this computer ({system}, {cpus} CPUs)."
