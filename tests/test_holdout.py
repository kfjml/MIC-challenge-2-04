"""Exercise the freeze and scoring boundary using only synthetic development cases."""
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

import numpy as np

from pipeline.image_budget import account
from pipeline.v2 import solve
from pipeline.v2.replay import RecordingColumn
from tools import holdout


class HoldoutTest(unittest.TestCase):
    def setUp(self):
        runs = solve.ROOT_DIR / "runs"
        runs.mkdir(exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=runs)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.jobs = (("L3", 801), ("L2", 801), ("L1", 801))
        self.sources = {"solve.py": "synthetic"}
        self.enterContext(patch.object(holdout, "JOBS", self.jobs))
        self.enterContext(patch.object(holdout, "log"))

    def write_case(self, job, *, withheld=False):
        level, seed = job
        folder = holdout.case_dir(self.base, job)
        out = folder / "submission.json"
        camera = SimpleNamespace(acquire=lambda: {"image": np.ones((2, 2), dtype=np.uint32)})
        col = RecordingColumn(camera, out.with_suffix(".replay"))
        account(1, path=folder / "image_ledger.sqlite3")
        col.acquire()
        config = dict(level=level, seed=seed, team="edmore_v2", server=False, url=None,
                      diag=False, score_submission=False, z_scale=1.5 if level == "L3" else 1.,
                      l3_neural_checkpoint=None, branch_policy="on_residual", final_bragg_scatter="off",
                      l1_seven=False, l3_bragg_depth=False, l3_bragg_anchor=False, l3_four_objective=False,
                      l3_three_objective=False, l3_seven_optics=False, l3_ruler_only=False)
        if withheld:
            col.record_observations("final_posterior", [], diagnostics={}, releasable=False,
                                    reason="unresolved_numerical_or_bound_adequacy")
            failure = dict(schema_version=1, status="failed", started_at_utc="2026-01-01T00:00:00Z",
                           elapsed_seconds=5., configuration=config, provenance={"source_sha256": self.sources},
                           error_type="RuntimeError", replay_archive=str(col.directory),
                           acquisition_accounting=holdout.acquisition_accounting(col.directory),
                           submission=None, counts_as_completed_case=False)
            (col.directory / "failure.run.json").write_text(json.dumps(failure))
            return folder
        counts = holdout.acquisition_accounting(col.directory, backend_count=1, declared_count=1)
        info = dict(acquisition_accounting=counts, replay_archive=str(col.directory))
        sub = dict(level=level, seed=seed, team=config["team"], acquisitions=1,
                   estimates={"lens": {"gain": [1.125, .0625], "z_mm": [-.25, .0625]}},
                   identifiability={"lens.gain": "coarse", "lens.z_mm": "coarse"})
        out.write_text(json.dumps(sub))
        solve._write_run_record(out, sub, info, {"source_sha256": self.sources}, config,
                                "2026-01-01T00:00:00Z", 5.0)
        return folder

    def test_resume_only_includes_untouched_cases(self):
        self.assertEqual(tuple(holdout.missing_jobs(self.base)), self.jobs)
        self.write_case(self.jobs[0], withheld=True)
        self.write_case(self.jobs[1])
        self.assertEqual(tuple(holdout.missing_jobs(self.base)), self.jobs[2:])
        # A partial directory means the worker already started this case.
        holdout.case_dir(self.base, self.jobs[2]).mkdir(parents=True)
        self.assertEqual(tuple(holdout.missing_jobs(self.base)), ())

    def test_withheld_requires_guard_evidence_and_intact_measurements(self):
        job = self.jobs[0]
        folder = self.write_case(job, withheld=True)
        failure, = folder.glob("submission.replay/*/failure.run.json")
        original = failure.read_text()
        with self.assertRaises(ValueError):
            holdout.audit(self.base, job, {"solve.py": "changed"})
        failure.write_text(json.dumps({**json.loads(original), "status": "interrupted"}))
        with self.assertRaises(ValueError):
            holdout.audit(self.base, job, self.sources)
        failure.write_text(original)
        events = failure.parent / "events.jsonl"
        log = events.read_text().splitlines()
        final = json.loads(log[-1])
        for change in ({"stage": "other_stage"}, {"releasable": True}, {"reason": ""}):
            with self.subTest(change=change):
                events.write_text("\n".join([*log[:-1], json.dumps({**final, **change})]) + "\n")
                with self.assertRaises(ValueError):
                    holdout.audit(self.base, job, self.sources)
        events.write_text("\n".join(log) + "\n")
        frame, = failure.parent.glob("frame_*.npz")
        data = frame.read_bytes()
        frame.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            holdout.audit(self.base, job, self.sources)
        frame.write_bytes(data)
        account(1, path=folder / "image_ledger.sqlite3")
        with self.assertRaises(ValueError):
            holdout.audit(self.base, job, self.sources)

    def test_withheld_skips_oracle_and_preserves_attempt_count(self):
        self.write_case(self.jobs[0], withheld=True)
        for job in self.jobs[1:]:
            self.write_case(job)
        holdout.freeze(self.base, self.sources)
        cases = holdout.verified_cases(self.base)
        row, sub = cases[0]
        self.assertEqual(row["status"], "withheld")
        self.assertIsNone(sub)
        self.assertTrue(all(row["status"] == "completed" for row, _ in cases[1:]))
        summary = self.evaluate_synthetic(self.jobs[1:])
        l3 = next(r for r in summary if r["level"] == "L3")
        self.assertEqual((l3["n"], l3["completed"], l3["withheld"]), ("1", "0", "1"))
        self.assertEqual(l3["total"], "")
        self.assertEqual(float(l3["zero_filled_total"]), 0.)

    def test_mixed_level_reports_both_completed_and_zero_filled_means(self):
        jobs = self.jobs + (("L3", 802),)
        with patch.object(holdout, "JOBS", jobs):
            self.write_case(jobs[0], withheld=True)
            for job in jobs[1:]:
                self.write_case(job)
            holdout.freeze(self.base, self.sources)
            summary = self.evaluate_synthetic(jobs[1:])
        l3 = next(r for r in summary if r["level"] == "L3")
        self.assertEqual((l3["n"], l3["completed"], l3["withheld"]), ("2", "1", "1"))
        self.assertGreater(float(l3["total"]), 0.)
        self.assertAlmostEqual(float(l3["zero_filled_total"]), float(l3["total"]) / 2)

    def test_prediction_is_isolated_and_cannot_repeat(self):
        job = self.jobs[0]
        with patch.object(holdout.subprocess, "run") as process:
            holdout.predict(self.base, job)
            with self.assertRaises(FileExistsError):
                holdout.predict(self.base, job)
        process.assert_called_once()
        command = process.call_args.args[0]
        self.assertIn("solve.py", command)
        self.assertFalse({"--score", "--diag", "--l3-neural-checkpoint"} & set(command))
        env = process.call_args.kwargs["env"]
        self.assertEqual(Path(env["EDMORE_IMAGE_LEDGER"]),
                         holdout.case_dir(self.base, job) / "image_ledger.sqlite3")
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
            self.assertEqual(env[key], "1")

    def test_audit_rejects_changed_settings_sources_and_ledger(self):
        job = self.jobs[0]
        folder = self.write_case(job)
        path = folder / "submission.run.json"
        original = path.read_text()
        for key, value in [("diag", True), ("score_submission", True), ("z_scale", 1.),
                           ("branch_policy", "verify_objective"), ("final_bragg_scatter", "angle"),
                           ("l1_seven", True), ("l3_bragg_depth", True), ("l3_bragg_anchor", True),
                           ("l3_four_objective", True), ("l3_three_objective", True),
                           ("l3_seven_optics", True), ("l3_ruler_only", True),
                           ("l3_neural_checkpoint", "dummy.pt")]:
            with self.subTest(key=key):
                record = json.loads(original)
                record["configuration"][key] = value
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    holdout.audit(self.base, job, self.sources)
        path.write_text(original)
        with self.assertRaises(ValueError):
            holdout.audit(self.base, job, {"solve.py": "different"})
        account(1, path=folder / "image_ledger.sqlite3")
        with self.assertRaises(ValueError):
            holdout.audit(self.base, job, self.sources)

    def test_inconsistent_backend_count_rejected(self):
        job = self.jobs[0]
        path = self.write_case(job) / "submission.run.json"
        record = json.loads(path.read_text())
        record["diagnostics"]["acquisition_accounting"]["backend_acquisitions"] = 2
        path.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            holdout.audit(self.base, job, self.sources)

    def test_tampered_frame_cannot_freeze(self):
        folders = [self.write_case(job) for job in self.jobs]
        frame, = folders[-1].glob("submission.replay/*/frame_*.npz")
        frame.write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            holdout.freeze(self.base, self.sources)
        self.assertFalse((self.base / "frozen_cases.json").exists())

    def test_incomplete_or_unresolved_cases_cannot_freeze(self):
        folder = self.write_case(self.jobs[0])
        with self.assertRaises((ValueError, FileNotFoundError)):
            holdout.freeze(self.base, self.sources)
        for job in self.jobs[1:]:
            self.write_case(job)
        events, = folder.glob("submission.replay/*/events.jsonl")
        with events.open("a") as stream:
            stream.write('{"event":"acquire_request"}\n')
        with self.assertRaises(ValueError):
            holdout.freeze(self.base, self.sources)
        self.assertFalse((self.base / "frozen_cases.json").exists())

    def test_modified_final_case_blocks_all_scoring(self):
        folders = [self.write_case(job) for job in self.jobs]
        holdout.freeze(self.base, self.sources)
        with self.assertRaises(FileExistsError):
            holdout.freeze(self.base, self.sources)
        path = folders[-1] / "submission.json"
        path.write_text(path.read_text() + "\n")
        with patch("tem_twin3.column_oracle.ColumnOracle") as oracle, self.assertRaises(ValueError):
            holdout.evaluate(self.base)
        oracle.assert_not_called()
        self.assertFalse((self.base / "summary.csv").exists())

    def evaluate_synthetic(self, completed):
        with patch("tem_twin3.column_oracle.ColumnOracle") as oracle:
            oracle.return_value.hidden_parameters.return_value = {"lens": ["gain", "z_mm"]}
            oracle.return_value.truth.return_value = {"lens": {"gain": 1., "z_mm": 0.}}
            oracle.return_value.nominal.return_value = {"lens": {}}
            holdout.evaluate(self.base)
        self.assertCountEqual(oracle.call_args_list, [call(*job) for job in completed])
        self.assertEqual(oracle.return_value.truth.call_count, len(completed))
        with (self.base / "summary.csv").open() as stream:
            return list(csv.DictReader(stream))

    def test_synthetic_scoring_counts_boundary_as_covered(self):
        for job in self.jobs:
            self.write_case(job)
        holdout.freeze(self.base, self.sources)
        summary = self.evaluate_synthetic(self.jobs)
        self.assertEqual([r["level"] for r in summary], list(holdout.LEVELS))
        for row in summary:
            self.assertEqual(int(row["n"]), 1)
            self.assertEqual(float(row["coverage_2sigma"]), .5)
            self.assertEqual(float(row["images"]), 1.)
            self.assertEqual(float(row["seconds"]), 5.)
        with (self.base / "parameter_errors.csv").open() as stream:
            details = list(csv.DictReader(stream))
        self.assertEqual(len(details), 2 * len(self.jobs))
        self.assertEqual({r["parameter"]: r["covered"] for r in details},
                         {"lens.gain": "1", "lens.z_mm": "0"})
