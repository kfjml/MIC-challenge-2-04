"""Backward-compatible import for :mod:`pipeline.v2.level3`."""
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline.v2 import level3 as _impl

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl
