"""em-agent: Modular EM Optics Tools, Composition Experiments & Evidence-Driven Active Planner."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_ROOT = Path(os.environ.get("EM_AGENT_SCRATCH_ROOT") or REPO_ROOT / "runs" / "em_agent").expanduser().resolve()
RESERVED_TEST_SEEDS = frozenset(range(865, 877))
DEV_SEEDS = tuple(range(801, 829))
ZERO_GRATING_STRESS_SEED = 719
_ledger_lock = threading.Lock()


def ensure_repo_paths() -> None:
    """Ensure pipeline, analytic, talos-twin, and emtwin are importable."""
    for p in (
        str(REPO_ROOT),
        str(REPO_ROOT / "pipeline"),
        str(REPO_ROOT / "analytic"),
        str(REPO_ROOT / "EDMORE" / "vendor" / "talos-twin"),
        str(REPO_ROOT / "EDMORE" / "vendor" / "emtwin"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def ensure_isolated_ledger(run_tag: str = "default", force_new: bool = False) -> Path:
    with _ledger_lock:
        return _select_ledger(run_tag, force_new)


def _select_ledger(run_tag: str, force_new: bool) -> Path:
    if not run_tag or Path(run_tag).name != run_tag:
        raise ValueError("run_tag must be a single filename component")
    root = SCRATCH_ROOT.resolve()
    cur = os.environ.get("EDMORE_IMAGE_LEDGER", "")
    ledger_path = Path(cur).resolve() if cur else None
    if force_new or ledger_path is None or root not in ledger_path.parents:
        folder = (root / "ledgers").resolve()
        if root not in folder.parents:
            raise ValueError("Ledger folder must stay under EM_AGENT_SCRATCH_ROOT")
        folder.mkdir(parents=True, exist_ok=True)
        if force_new:
            fd, name = tempfile.mkstemp(prefix=f"ledger_{run_tag}_", suffix=".sqlite3", dir=folder)
            os.close(fd)
            ledger_path = Path(name)
        else:
            ledger_path = (folder / f"ledger_{run_tag}.sqlite3").resolve()
        if root not in ledger_path.parents:
            raise ValueError("Ledger must stay under EM_AGENT_SCRATCH_ROOT")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    os.environ["EDMORE_IMAGE_LEDGER"] = str(ledger_path)
    return ledger_path


def guard_seed(seed: int) -> None:
    """Hard guard blocking reserved holdout seeds 865-876."""
    if int(seed) in RESERVED_TEST_SEEDS:
        raise PermissionError(
            f"HOLD-OUT VIOLATION BLOCKED: seed {seed} is in reserved test split 865-876. "
            "Use dev seeds 801-828 (or stress seed 719) only."
        )


ensure_repo_paths()
