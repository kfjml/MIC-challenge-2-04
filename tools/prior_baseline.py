"""Score the prior-only baseline: hand in the public design values and prior widths, take no images.

    python -m tools.prior_baseline              # all levels, reserved seeds 865-876
    python -m tools.prior_baseline --check L3 865

Builds each file with the solver's own prior-only writer (pipeline.v2.solve._prior_submission),
validates it and scores it with the bundled official scorer, as tools/holdout.py does.
Writes results/prior_all_levels.csv. The Level 3 rows must equal the recorded results/prior.csv.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "prior_all_levels.csv"
SEEDS = tuple(range(865, 877))
FIELDS = ["level", "seed", "status", "images", "total", "accuracy", "interval", "coverage_2sigma"]


def baseline(level: str, seed: int) -> dict:
    from pipeline.v2 import solve  # Puts the bundled simulator on the import path.
    from pipeline.v2.instrument_profile import PROFILE
    from pipeline.v2.validation import validate_submission
    from tem_twin3.column_oracle import ColumnOracle
    from tem_twin3.column_oracle.score import score

    oracle = ColumnOracle(level, seed)
    hidden = oracle.hidden_parameters()
    spec = PROFILE.parameter_spec(oracle, hidden=hidden)
    sub = solve._prior_submission(level, seed, "prior_only", spec, 0)
    validate_submission(sub, hidden, level=level, seed=seed)
    result = score(sub, oracle.truth(), oracle.nominal())
    hits = []
    for r in result["rows"]:
        element, key = r["parameter"].rsplit(".", 1)
        hits.append(int(abs(r["error"]) <= 2 * sub["estimates"][element][key][1]))
    return dict(level=level, seed=seed, status="completed", images=0, total=result["total"],
                accuracy=result["accuracy"], interval=result["interval"],
                coverage_2sigma=sum(hits) / len(hits))


def _run(case):
    return baseline(*case)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", nargs=2, metavar=("LEVEL", "SEED"), help="score one case and print it")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.check:
        print(baseline(args.check[0], int(args.check[1])))
        return
    cases = [(level, seed) for level in ("L1", "L2", "L3") for seed in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_run, cases))
    with OUT.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
