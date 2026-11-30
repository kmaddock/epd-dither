"""Writable cache locations for checkouts and installed wheels."""

import os
import sys
from pathlib import Path


def cache_dir() -> Path:
    if override := os.environ.get("EPD_DITHER_CACHE_DIR"):
        return Path(override).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32" and (local := os.environ.get("LOCALAPPDATA")):
        base = Path(local)
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "epd-dither"
