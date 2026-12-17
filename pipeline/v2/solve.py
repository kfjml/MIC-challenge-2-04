from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
import json
import sys
import time
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
PIPELINE_DIR = HERE.parent
ROOT_DIR = PIPELINE_DIR.parent
for _p in (
    str(ROOT_DIR),
    str(PIPELINE_DIR),
    str(ROOT_DIR / "analytic"),
    str(ROOT_DIR / "EDMORE" / "vendor" / "talos-twin"),
    str(ROOT_DIR / "EDMORE" / "vendor" / "emtwin"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline.v2 import L3_Z_SCALE


def _column_url(value: str) -> str:
    """Accept an HTTP(S) base URL or the oracle's complete RPC endpoint."""
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.port == 0
            or parsed.netloc.endswith(":") or parsed.query or parsed.fragment
            or any(c.isspace() for c in value)):
        raise ValueError("expected an HTTP(S) oracle URL without credentials, query or fragment")
    path = parsed.path.rstrip("/")
    if not path.endswith("/call"):
        path += "/call"
    return parsed._replace(path=path).geturl()


def _guard_holdout(seed: int, truth_requested: bool, root: Path = ROOT_DIR) -> None:
    """Block diagnostic truth access on the reserved study split before opening an oracle."""
    if not truth_requested:
        return
    manifest = root / "runs/loss_study/manifest.json"

    reserved = set(range(865, 877))
    if seed not in reserved and manifest.exists():
        reserved.update(json.loads(manifest.read_text())["test_seeds"])
    if seed in reserved:
        raise ValueError(f"seed {seed} is a reserved holdout; --diag/--score require a separate evaluation workflow")


def _provenance(root: Path = ROOT_DIR) -> dict:
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = git("status", "--porcelain", "--untracked-files=normal")
    hashes = {}
    for directory in ("pipeline", "analytic", "experimental", "profiles",
                      "EDMORE/vendor/talos-twin/tem_twin3", "EDMORE/vendor/emtwin"):
        base = root / directory
        for path in sorted(p for p in base.rglob("*") if p.is_file() and p.suffix in (".py", ".yaml", ".yml")):
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in ("solve.py", "requirements.txt", "EDMORE/vendor/talos-twin/nexus/titan_3217_tem.yaml"):
        path = root / name
        if path.is_file():
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    from pipeline.v2.instrument_profile import PROFILE, PROFILE_PATH
    from pipeline.v2.run_audit import design_cache_status
    profile_name = str(PROFILE_PATH.relative_to(root) if PROFILE_PATH.is_relative_to(root) else PROFILE_PATH)
    hashes[profile_name] = hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest()
    hashes[str(PROFILE.design_file.relative_to(root))] = hashlib.sha256(PROFILE.design_file.read_bytes()).hexdigest()
    cache_status = design_cache_status(root)
    manifest = root / "runs/loss_study/manifest.json"
    if manifest.exists():
        hashes[str(manifest.relative_to(root))] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    packages = {}
    for name in ("numpy", "scipy", "numba", "llvmlite", "PyYAML", "h5py", "pillow"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        "commit": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status),
        "profile": profile_name, "profile_sha256": PROFILE.sha256,
        "git_status": status, "source_sha256": hashes, "design_cache": cache_status,
        "python": platform.python_version(), "packages": packages,
        "runtime_environment": {k: os.environ.get(k) for k in (
            "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "EDMORE_IMAGE_LEDGER"
        )},
    }


def _write_json(path: Path, value: dict) -> None:
    """Keep the previous output intact until a complete JSON document is ready."""
    data = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _prior_submission(level, seed, team, spec, count):
    """Report only public prior centres and widths when the solver cannot return an estimate."""
    estimates, ident = {}, {}
    for name, key, centre, sigma, *_ in spec:
        estimates.setdefault(name, {})[key] = [centre, sigma]
        ident[f"{name}.{key}"] = "not"
    return dict(team=team, level=level, seed=seed, acquisitions=count,
                estimates=estimates, identifiability=ident)


def _write_run_record(out_path: Path, sub: dict, info: dict, provenance: dict,
                      configuration: dict, started_at: str, elapsed: float) -> Path:
    """Save fit evidence separately from the official submission schema; no truth lookup."""
    record_path = out_path.with_suffix(".run.json")
    record = {
        "schema_version": 1, "status": "completed", "started_at_utc": started_at,
        "elapsed_seconds": elapsed, "configuration": configuration,
        "provenance": provenance, "diagnostics": info,
        "submission_file": out_path.name,
        "submission_sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        "submission": sub,
    }
    record["outcome"] = "prior_only" if "emergency_prior" in info else "fit"
    _write_json(record_path, record)
    return record_path


def run_solve(
    level: str,
    seed: int,
    out: Path | None = None,
    server: bool = False,
    host: str = "127.0.0.1",
    port: int = 8790,
    team: str = "edmore_v2",
    z_scale: float | None = None,
    diag: bool = False,
    verbose: bool = True,
    score_submission: bool = False,
    branch_policy: str = "on_residual",
    final_bragg_scatter: str = "off",
    l1_seven: bool = False,
    l3_bragg_depth: bool = False,
    l3_bragg_anchor: bool = False,
    l3_four_objective: bool = False,
    l3_three_objective: bool = False,
    l3_seven_optics: bool = False,
    l3_ruler_only: bool = False,
    l3_neural_checkpoint: Path | None = None,
    url: str | None = None,
) -> tuple[dict, dict]:
    """Run one case. The L3 default multiplies reported sigmas after fitting."""
    if branch_policy not in ("on_residual", "verify_objective"):
        raise ValueError("Unknown L3 objective branch policy")
    if final_bragg_scatter != "off":
        if level != "L3" or final_bragg_scatter not in ("radius", "angle", "both"):
            raise ValueError("Final Bragg scatter requires L3 and a valid mode")
    if l1_seven and level != "L1":
        raise ValueError("The seven-frame initializer requires known L1 illumination")
    if sum((l3_three_objective, l3_four_objective, l3_seven_optics, l3_ruler_only, l3_neural_checkpoint is not None)) > 1:
        raise ValueError("Choose only one experimental L3 protocol")
    if (l3_bragg_depth or l3_bragg_anchor or l3_four_objective or l3_three_objective
            or l3_seven_optics or l3_ruler_only or l3_neural_checkpoint is not None) and level != "L3":
        raise ValueError("These experimental protocols require L3")
    _guard_holdout(seed, diag or score_submission)
    if z_scale is None:
        z_scale = L3_Z_SCALE if level == "L3" else 1.0
    if not math.isfinite(z_scale) or z_scale <= 0:
        raise ValueError("uncertainty scale must be finite and positive")
    if level not in ("L1", "L2", "L3"):
        raise ValueError(f"Unsupported level: {level!r}")
    if not isinstance(team, str) or not team.strip():
        raise ValueError("team must be a nonempty string")
    if url is not None:
        url = _column_url(url)
        endpoint = urlsplit(url)
        server = True
        host = endpoint.hostname
        port = endpoint.port or (443 if endpoint.scheme == "https" else 80)
    started_at = datetime.now(timezone.utc).isoformat()
    provenance = _provenance()
    t0 = time.perf_counter()
    if server:
        from tem_twin3.column_oracle.client import ColumnClient
        col = ColumnClient(host=host, port=port)
        if url is not None:
            # The bundled client constructs only plain HTTP without a path prefix.
            col.url = url
        state = col.state()
        if (state["level"], state["seed"]) != (level, seed):
            raise ValueError(
                f"server level/seed mismatch: server has ({state['level']}, {state['seed']}), "
                f"requested ({level}, {seed})"
            )
    else:
        from tem_twin3.column_oracle import ColumnOracle
        from pipeline.v2.instrument_profile import PROFILE
        col = ColumnOracle(level, seed, column=str(PROFILE.design_file))

    from pipeline.v2.run_audit import acquisition_accounting
    from pipeline.v2.replay import RecordingColumn
    out_path = Path(out) if out is not None else (PIPELINE_DIR / f"submission_{level}_seed{seed}.json")
    col = RecordingColumn(col, out_path.with_suffix(".replay"))

    configuration = {
        "level": level, "seed": seed, "server": server, "host": host, "port": port, "url": url,
        "team": team, "z_scale": z_scale, "diag": diag, "verbose": verbose,
        "score_submission": score_submission, "branch_policy": branch_policy, "out": str(out_path),
        "final_bragg_scatter": final_bragg_scatter,
        "l1_seven": l1_seven,
        "l3_bragg_depth": l3_bragg_depth,
        "l3_bragg_anchor": l3_bragg_anchor,
        "l3_four_objective": l3_four_objective,
        "l3_three_objective": l3_three_objective,
        "l3_seven_optics": l3_seven_optics,
        "l3_ruler_only": l3_ruler_only,
        "l3_neural_checkpoint": str(l3_neural_checkpoint) if l3_neural_checkpoint else None,
    }
    from pipeline.v2.instrument_profile import PROFILE
    from pipeline.v2.validation import validate_submission
    # Cache public metadata before the first exposure, even if a later call disconnects.
    hidden = col.hidden_parameters()
    spec = PROFILE.parameter_spec(col, hidden=hidden)
    try:
        if level == "L1":
            from pipeline.v2.level1 import solve_l1
            sub, info = solve_l1(seed, z_scale=z_scale, diag=diag, verbose=verbose, col=col,
                                 team=team, seven_start=l1_seven)
        elif level == "L2":
            from pipeline.v2.level2 import solve_l2
            sub, info = solve_l2(seed, z_scale=z_scale, diag=diag, verbose=verbose, col=col, team=team)
        elif level == "L3":
            from pipeline.v2.level3 import solve_l3
            sub, info = solve_l3(seed, z_scale=z_scale, diag=diag, verbose=verbose, col=col,
                                 team=team, branch_policy=branch_policy, final_bragg_scatter=final_bragg_scatter,
                                 bragg_depth=l3_bragg_depth,
                                 bragg_anchor=l3_bragg_anchor, four_objective=l3_four_objective,
                                 three_objective=l3_three_objective, seven_optics=l3_seven_optics,
                                 ruler_only=l3_ruler_only, neural_checkpoint=l3_neural_checkpoint)
        else:
            raise ValueError(f"Unsupported level: {level!r}")

        validate_submission(sub, hidden, level=level, seed=seed)
        json.dumps(sub, allow_nan=False)
    except KeyboardInterrupt as error:
        failure_path = col.directory / "failure.run.json"
        failure = {
            "schema_version": 1,
            "status": "interrupted",
            "started_at_utc": started_at,
            "elapsed_seconds": time.perf_counter() - t0,
            "configuration": configuration,
            "provenance": provenance,
            "error_type": type(error).__name__,
            "replay_archive": str(col.directory),
            "acquisition_accounting": acquisition_accounting(col.directory),
            "submission": None,
            "counts_as_completed_case": False,
        }
        try:
            failure_path.write_text(json.dumps(failure, indent=2, allow_nan=False) + "\n")
        except OSError as persistence_error:
            error.add_note("Failure record could not be persisted: " + type(persistence_error).__name__)
        else:
            error.add_note("Failure record: " + str(failure_path))
        raise
    except Exception as error:
        # A failed reconstruction must be distinguishable from the parameter-wise uncertainty floor.
        info = {"emergency_prior": {"error_type": type(error).__name__,
                                    "reason": "reconstruction_failed", "fitted": False}}
        sub = None
        print(f"WARNING: {type(error).__name__} during reconstruction. Using public priors only.",
              file=sys.stderr, flush=True)
    try:
        backend_count = int(col.state()["acquisitions"])
    except Exception as error:
        backend_count = None
        info["state_error"] = type(error).__name__
    if sub is None:
        count = backend_count
        if count is None:
            count = acquisition_accounting(col.directory)["saved_frames"]
        sub = _prior_submission(level, seed, team, spec, count)
        validate_submission(sub, hidden, level=level, seed=seed)
    info["acquisition_accounting"] = acquisition_accounting(
        col.directory, backend_count=backend_count,
        declared_count=sub["acquisitions"])
    info["replay_archive"] = str(col.directory)
    elapsed = time.perf_counter() - t0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, sub)

    record_path = _write_run_record(out_path, sub, info, provenance,
                                    configuration, started_at, elapsed)
    info["run_record"] = str(record_path)

    ident_vals = list(sub["identifiability"].values())
    n_well = ident_vals.count("well")
    n_coarse = ident_vals.count("coarse")
    n_not = ident_vals.count("not")
    print(
        f"[v2 {level} seed={seed}] written {out_path} | "
        f"acquisitions={sub['acquisitions']} | runtime={elapsed:.1f}s | "
        f"identifiability: well={n_well}, coarse={n_coarse}, not={n_not}",
        flush=True,
    )

    if score_submission:
        try:
            from tem_twin3.column_oracle.score import score as official_score
            truth = col.truth()
            nom = col.nominal()
            res = official_score(sub, truth, nom)
            info["scoring"] = {"status": "completed", "total": res["total"],
                               "accuracy": res["accuracy"], "interval": res["interval"]}
            print(
                f"[v2 {level} seed={seed}] official score: "
                f"total={res['total']:.4f}  accuracy={res['accuracy']:.4f}  interval={res['interval']:.4f}",
                flush=True,
            )
        except Exception as exc:
            info["scoring"] = {"status": "failed", "error_type": type(exc).__name__}
            print(f"[v2 {level} seed={seed}] scoring failed: {type(exc).__name__}", flush=True)
        _write_run_record(out_path, sub, info, provenance, configuration, started_at,
                          time.perf_counter() - t0)

    return sub, info


def main(argv: list[str] | None = None, *, experimental: bool = True) -> None:
    ap = argparse.ArgumentParser(description="Solve one TEM column calibration case.")
    ap.add_argument("--level", choices=("L1", "L2", "L3"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--url", type=_column_url,
                    help="oracle base URL or /call endpoint (omit for a local oracle)")
    ap.add_argument("--out", type=Path, help="output submission JSON path")
    ap.add_argument("--team", default="edmore_v2", help="team name written to submission JSON")
    ap.add_argument("--profile", type=Path, help="instrument YAML path (overrides MIC_PROFILE)")
    ap.add_argument("--z-scale", type=float,
                    help=f"uncertainty multiplier (default 1.0 at L1/L2, {L3_Z_SCALE} at L3)")
    if experimental:
        from experimental.cli import add_arguments
        add_arguments(ap)
        ap.add_argument("--server", action="store_true", help="connect to the oracle via --host and --port")
        ap.add_argument("--host", default="127.0.0.1", help="oracle host (with --server)")
        ap.add_argument("--port", type=int, default=8790, help="oracle port (with --server)")
        ap.add_argument("--score", dest="score_submission", action="store_true",
                        help="compute official score (practice seeds only)")
        ap.add_argument("--diag", action="store_true", help="print truth diagnostics (practice seeds only)")
        ap.add_argument("--quiet", dest="verbose", action="store_false", help="suppress solver progress")
    args = ap.parse_args(argv)
    if args.z_scale is not None and (not math.isfinite(args.z_scale) or args.z_scale <= 0):
        ap.error("--z-scale must be finite and positive")
    path = vars(args).pop("profile")
    if path is not None:
        path = path.resolve()
        if path.suffix.lower() not in (".yaml", ".yml") or not path.is_file():
            ap.error("--profile requires a readable YAML file")
        loaded = sys.modules.get("pipeline.v2.instrument_profile")
        if loaded is not None and loaded.PROFILE_PATH != path:
            ap.error("run a new process to change the instrument profile")
        os.environ["MIC_PROFILE_PATH"] = str(path)
        try:
            from pipeline.v2.instrument_profile import PROFILE
        except (ValueError, OSError) as exc:
            ap.error(str(exc))
    run_solve(**vars(args))


if __name__ == "__main__":
    main()
