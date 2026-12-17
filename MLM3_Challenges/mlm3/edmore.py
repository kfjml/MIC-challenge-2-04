# Adapted from MLM3_Challenges for standalone use.
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUBDIRS = ("vendor/emtwin", "vendor/talos-twin", "vendor/sem-twin")


def root() -> Path:
    for c in (os.environ.get("EDMORE"), REPO.parent / "EDMORE", REPO.parent / "edmore"):
        if c and (Path(c) / "vendor" / "emtwin" / "edmore_emtwin.py").is_file():
            return Path(c).resolve()
    raise ImportError(
        "EDMORE not found (with emtwin in vendor/emtwin). Clone it next to this repository or set EDMORE:\n"
        "  git clone https://github.com/ben-mengz/EDMORE\n"
        "  export EDMORE=/path/to/EDMORE")


def setup() -> Path:
    """Put EDMORE's emtwin, TEM twin and SEM twin packages on sys.path; returns the EDMORE folder."""
    r = root()
    for sub in SUBDIRS:
        p = str(r / sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    return r
