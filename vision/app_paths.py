"""Shared helper for resolving the application's base directory.

When running from source, the base directory is the project root
(the folder containing main.py, ui/, vision/, etc.).

When running as a PyInstaller-frozen executable (--onefile), `__file__`
based lookups resolve into the temporary extraction folder (sys._MEIPASS),
which is read-only and wiped on exit. External, user-visible data
(captures, recordings, models, cam.config) must instead live next to the
compiled .exe, so this helper resolves to sys.executable's directory
when frozen.
"""

from __future__ import annotations

import sys
from pathlib import Path


def get_base_dir() -> Path:
    """Root directory for external, user-visible app data."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent
