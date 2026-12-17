"""Developer-only options exposed by python -m pipeline.v2.solve."""
from argparse import ArgumentParser
from pathlib import Path


def add_arguments(ap: ArgumentParser) -> None:
    ap.add_argument("--l1-seven", action="store_true",
                    help="Experimental L1 seven-frame start, reverting to 28 standard frames if unusable")
    ap.add_argument("--l3-bragg-depth", action="store_true",
                    help="Compare L3 depth and focus-crossing candidates using the same Bragg frames")
    ap.add_argument("--l3-bragg-anchor", action="store_true",
                    help="Enable depth search and exchange one secondary pose for a weak objective probe")
    compact = ap.add_mutually_exclusive_group()
    compact.add_argument("--l3-four-objective", action="store_true",
                         help="Try a four-frame objective inverse before collecting the four axial blanks")
    compact.add_argument("--l3-three-objective", action="store_true",
                         help="Use a reference, a condenser-off tilt and weak diffraction for the L3 objective")
    compact.add_argument("--l3-neural-checkpoint", type=Path,
                         help="Try a second L3 physics fit initialized by the pinned Round-1b Neural Eyes model")
    compact.add_argument("--l3-ruler-only", action="store_true",
                         help="Keep full L3 initialization and trade up to two secondary Bragg shots for relay radii")
    compact.add_argument("--l3-seven-optics", action="store_true",
                         help="Initialize five L3 lenses and the upper beam deflector in seven frames, "
                              "then use up to two secondary diffraction slots for absolute relay position")
    ap.add_argument("--branch-policy", choices=("on_residual", "verify_objective"), default="on_residual",
                    help="L3 final objective-basin policy; L1/L2 defaults unchanged")
    ap.add_argument("--final-bragg-scatter", choices=("off", "radius", "angle", "both"), default="off",
                    help="Experimental L3 scatter weighting only after final measurement selection")
