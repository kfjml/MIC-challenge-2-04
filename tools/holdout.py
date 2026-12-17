"""One acquisition per level and seed. Freeze the entire study before scoring."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.v2.run_audit import acquisition_accounting
from pipeline.v2.validation import validate_submission

BASE = ROOT / "runs/holdout-865-876"
LEVELS = ("L1", "L2", "L3")
# Long cases first, to reduce the tail of the batch.
JOBS = tuple((level, seed) for level in reversed(LEVELS) for seed in range(865, 877))


def log(message):
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def case_dir(base, job):
    return base / "cases" / job[0] / str(job[1])


def predict(base, job):
    level, seed = job
    folder = case_dir(base, job)
    folder.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, EDMORE_IMAGE_LEDGER=str(folder / "image_ledger.sqlite3"))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[name] = "1"
    with (folder / "run.log").open("x") as stream:
        subprocess.run([sys.executable, "-u", "solve.py", "--level", level, "--seed", str(seed),
                        "--out", str(folder / "submission.json"), "--team", "edmore_v2"],
                       cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def audit(base, job, sources):
    """Cross-check the submission, run record, replay and acquisition ledger."""
    level, seed = job
    folder = case_dir(base, job)
    events, = (folder / "submission.replay").glob("*/events.jsonl")
    failure = events.parent / "failure.run.json"
    sub_file = folder / "submission.json"
    record_file = folder / "submission.run.json"
    reason = None
    if failure.is_file():
        record = json.loads(failure.read_text())
        with events.open() as stream:
            refusals = [e for e in map(json.loads, stream) if e.get("stage") == "final_posterior"]
        if (len(refusals) != 1 or refusals[0].get("releasable") is not False
                or not refusals[0].get("reason") or record["status"] != "failed"
                or record["error_type"] != "RuntimeError" or record["submission"] is not None
                or record["counts_as_completed_case"] is not False
                or sub_file.exists() or record_file.exists()):
            raise ValueError(f"{job} incomplete or unexpected failure")
        reason = refusals[0]["reason"]
        counts = record["acquisition_accounting"]
        sub = digest = None
    else:
        raw = sub_file.read_bytes()
        sub = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        record = json.loads(record_file.read_text())
        if (record["status"] != "completed" or record["submission_sha256"] != digest
                or record["submission"] != sub or sub["level"] != level or sub["seed"] != seed):
            raise ValueError(f"{job} inconsistent prediction")
        counts = record["diagnostics"]["acquisition_accounting"]
    config = record["configuration"]
    expected = dict(level=level, seed=seed, diag=False, score_submission=False,
                    z_scale=1.5 if level == "L3" else 1.0, l3_neural_checkpoint=None,
                    team="edmore_v2", server=False, url=None, branch_policy="on_residual",
                    final_bragg_scatter="off", l1_seven=False, l3_bragg_depth=False,
                    l3_bragg_anchor=False, l3_four_objective=False, l3_three_objective=False,
                    l3_seven_optics=False, l3_ruler_only=False)
    if (any(config[k] != v for k, v in expected.items())
            or record["provenance"]["source_sha256"] != sources):
        raise ValueError(f"{job} inconsistent configuration or solver provenance")
    logged = acquisition_accounting(events.parent)
    ledger = (folder / "image_ledger.sqlite3").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(ledger, uri=True)) as db:
        used, = db.execute("SELECT used FROM budget WHERE id=1").fetchone()
        valid = db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    if sub is not None:
        logged = acquisition_accounting(events.parent, backend_count=used, declared_count=used)
    if (not valid or logged["status"] != "recorded" or logged["unresolved_requests"]
            or logged["failed_requests"] or not 0 < used <= 3000
            or counts != logged or (sub is not None and sub["acquisitions"] != used)
            or not (used == logged["attempted"] == counts["attempted"] == logged["saved_frames"]
                    == counts["saved_frames"]
                    == len(list(events.parent.glob("frame_*.npz"))))):
        raise ValueError(f"{job} image accounting mismatch")
    frames = 0
    with events.open() as stream:
        for event in map(json.loads, stream):
            if event["event"] != "frame":
                continue
            name = f"frame_{frames:06d}.npz"
            if (event["file"] != name or
                    hashlib.sha256((events.parent / name).read_bytes()).hexdigest() != event["sha256"]):
                raise ValueError(f"{job} replay checksum mismatch for {name}")
            frames += 1
    row = dict(level=level, seed=seed, status="completed" if sub is not None else "withheld",
               reason="prior_only" if record.get("outcome") == "prior_only" else reason,
               submission_sha256=digest, images=used, seconds=record["elapsed_seconds"],
               record_sha256=hashlib.sha256((failure if reason else record_file).read_bytes()).hexdigest(),
               events_sha256=hashlib.sha256(events.read_bytes()).hexdigest())
    return row, sub


def freeze(base, sources):
    rows = [audit(base, job, sources)[0] for job in JOBS]
    with (base / "frozen_cases.json").open("x") as f:
        json.dump({"source_sha256": sources, "cases": rows}, f, indent=2)


def verified_cases(base):
    frozen = json.loads((base / "frozen_cases.json").read_text())
    rows = frozen["cases"]
    if tuple((row["level"], row["seed"]) for row in rows) != JOBS:
        raise ValueError("Incomplete, duplicated or reordered holdout cases")
    for name, digest in frozen["source_sha256"].items():
        if name.startswith("EDMORE/vendor/") and hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Bundled simulator or scorer changed after freeze: {name}")
    cases = [audit(base, job, frozen["source_sha256"]) for job in JOBS]
    if rows != [row for row, _ in cases]:
        raise ValueError("Holdout changed after freeze")
    return cases


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(base):
    cases = verified_cases(base)
    # The scorer and the reference values are only used after all 36 outcomes
    # have been frozen and independently checked, never inside a solver process.
    import pipeline.v2.solve  # Configure paths to the bundled simulator.
    from tem_twin3.column_oracle import ColumnOracle
    from tem_twin3.column_oracle.score import score

    metrics, details = [], []
    for row, sub in cases:
        level, seed = row["level"], row["seed"]
        entry = dict(level=level, seed=seed, status=row["status"], reason=row["reason"],
                     images=row["images"], seconds=row["seconds"])
        if sub is None:
            metrics.append(dict(**entry, total=None, accuracy=None, interval=None, coverage_2sigma=None))
            continue
        oracle = ColumnOracle(level, seed)
        validate_submission(sub, oracle.hidden_parameters(), level=level, seed=seed)
        result = score(sub, oracle.truth(), oracle.nominal())
        hits = []
        for r in result["rows"]:
            el, key = r["parameter"].rsplit(".", 1)
            sigma = sub["estimates"][el][key][1]
            hits.append(int(abs(r["error"]) <= 2 * sigma))
            details.append(dict(level=level, seed=seed, parameter=r["parameter"],
                                error_prior=r["error"]/r["prior_sigma"], sigma_prior=sigma/r["prior_sigma"],
                                covered=hits[-1], accuracy=r["accuracy"], interval=r["interval"]))
        metrics.append(dict(**entry, total=result["total"], accuracy=result["accuracy"],
                            interval=result["interval"], coverage_2sigma=mean(hits)))
    summary = []
    for level in LEVELS:
        group = [r for r in metrics if r["level"] == level]
        scored = [r for r in group if r["status"] == "completed"]
        # Never pass off a conditional mean as the performance of all attempts.
        # Zero is an explicit sensitivity analysis, not an official failure score.
        summary.append(dict(level=level, n=len(group), completed=len(scored), withheld=len(group)-len(scored),
                            zero_filled_total=sum(r["total"] for r in scored)/len(group),
                            images=mean(r["images"] for r in group), seconds=mean(r["seconds"] for r in group),
                            **{k: mean(r[k] for r in scored) if scored else None
                               for k in ("total", "accuracy", "interval", "coverage_2sigma")}))
        log(str(summary[-1]))
    for name, rows in (("scores", metrics), ("parameter_errors", details), ("summary", summary)):
        if rows:
            save_csv(base / f"{name}.csv", rows)


def missing_jobs(base):
    """Only never-started jobs may acquire. Even an empty case directory blocks a retry."""
    return [job for job in JOBS if not case_dir(base, job).exists()]


def run(base, workers, *, resume=False):
    from pipeline.v2.solve import _provenance

    provenance = _provenance()
    if provenance["profile"] != "profiles/titan_3217.yaml":
        raise ValueError("The study is defined for the default Titan profile")
    sources = provenance["source_sha256"]
    if resume:
        plan = json.loads((base / "plan.json").read_text())
        if (plan["source_sha256"] != sources or tuple(map(tuple, plan["jobs"])) != JOBS
                or (base / "frozen_cases.json").exists()):
            raise ValueError("Study changed or already frozen")
    else:
        base.mkdir(parents=True, exist_ok=False)
        (base / "plan.json").write_text(json.dumps(dict(jobs=JOBS, source_sha256=sources), indent=2))
    todo = missing_jobs(base)
    start = time.monotonic()
    log(f"Starting {len(todo)} untouched cases, {workers} workers, no neural model")
    with ThreadPoolExecutor(workers) as pool:
        jobs = {}
        pending = set()
        queue = iter(todo)
        while len(jobs) < len(todo) or pending:
            while len(pending) < workers and len(jobs) < len(todo):
                job = next(queue)
                future = pool.submit(predict, base, job)
                jobs[future] = job
                pending.add(future)
            done, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                try:
                    future.result()
                except subprocess.CalledProcessError:
                    # Only an explicitly logged posterior refusal is an admissible
                    # outcome. A crash or interrupted capture still fails the audit.
                    if not list(case_dir(base, jobs[future]).glob("submission.replay/*/failure.run.json")):
                        raise
                row, _ = audit(base, jobs[future], sources)
                log(f"{row['level']} {row['seed']} {row['status']} in {row['seconds']:.1f}s, {row['images']} images")
            active = [jobs[f] for f in pending if f.running()]
            frames = sum(len(list(case_dir(base, job).glob("submission.replay/*/frame_*.npz"))) for job in active)
            log(f"{len(jobs)-len(pending)}/{len(todo)} in this batch complete, {len(active)} active, "
                f"{frames} frames in active cases, elapsed {time.monotonic()-start:.0f}s")
    freeze(base, sources)
    log("All study outcomes frozen. Starting offline evaluation.")
    evaluate(base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "resume", "freeze", "evaluate"), help="evaluate only reads frozen predictions")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.action == "run":
        if BASE.exists():
            parser.error(f"{BASE} already exists. Refusing to repeat the holdout.")
        run(BASE, args.workers)
    elif args.action == "resume":
        run(BASE, args.workers, resume=True)
    elif args.action == "freeze":
        freeze(BASE, json.loads((BASE / "plan.json").read_text())["source_sha256"])
    else:
        evaluate(BASE)
