# Adapted from MLM3_Challenges for standalone use.
"""EDMORE's tem_twin3.column_oracle.identifiability (the hidden as-built Titan column of the TEM twin), re-exported."""
from mlm3 import edmore as _edmore

_edmore.setup()
from tem_twin3.column_oracle.identifiability import *  # noqa: E402,F401,F403
from tem_twin3.column_oracle import identifiability as _impl  # noqa: E402

globals().update({k: v for k, v in vars(_impl).items() if not k.startswith("__")})
