# Adapted from MLM3_Challenges for standalone use.
"""emtwin from EDMORE (vendor/emtwin): ``_emtwin.load()`` returns the package."""
from __future__ import annotations

from . import edmore


def load():
    edmore.setup()
    import edmore_emtwin
    return edmore_emtwin.load()
