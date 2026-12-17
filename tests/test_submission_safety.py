"""Public metadata only. No simulator acquisitions or scoring in these regression tests."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from pipeline.v2 import solve
from pipeline.v2.instrument_profile import load_profile, DEFAULT_PROFILE
from pipeline.v2.validation import validate_submission
from tools.metrology import magnification


class EmergencySubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.out = Path(tmp) / "sub.json"
        self.enterContext(patch.object(solve, "_provenance", return_value={}))
        self.oracle = self.enterContext(patch("tem_twin3.column_oracle.ColumnOracle")).return_value
        self.hidden = {"objective_lens": ["gain", "hysteresis", "half_width_mm", "z_mm"]}
        self.oracle.hidden_parameters.return_value = self.hidden
        self.oracle.nominal.return_value = {"objective_lens": {"z_mm": 800., "half_width_mm": 5.}}
        self.oracle.state.return_value = {"acquisitions": 7}

    def test_all_levels_keep_valid_files_with_failure_reason(self):
        for level in ("L1", "L2", "L3"):
            with self.subTest(level=level), patch(
                    f"pipeline.v2.level{level[-1]}.solve_{level.lower()}", side_effect=RuntimeError("test")):
                solve.run_solve(level, 801, out=self.out, team="sample")
                sub = json.loads(self.out.read_text())
                validate_submission(sub, self.hidden, level=level, seed=801)
                self.assertEqual((sub["acquisitions"], sub["team"]), (7, "sample"))
                self.assertEqual(sub["estimates"]["objective_lens"]["gain"], [1., .05])
                self.assertEqual(sub["estimates"]["objective_lens"]["hysteresis"], [.00275, .002])
                self.assertEqual(sub["estimates"]["objective_lens"]["half_width_mm"], [5., .75])
                self.assertEqual(set(sub["identifiability"].values()), {"not"})
                rec = json.loads(self.out.with_suffix(".run.json").read_text())
                self.assertEqual(rec["outcome"], "prior_only")
                self.assertEqual(rec["diagnostics"]["emergency_prior"]["error_type"], "RuntimeError")
        self.oracle.truth.assert_not_called()
        self.oracle.acquire.assert_not_called()

    def test_invalid_result_and_disconnect_use_saved_frame_count(self):
        self.oracle.acquire.return_value = dict(image=np.zeros((2,2)))
        self.oracle.state.side_effect = ConnectionError()
        def invalid(*args, col, **kwargs):
            col.acquire()
            return {}, {}
        with patch("pipeline.v2.level3.solve_l3", side_effect=invalid):
            sub, info = solve.run_solve("L3", 801, out=self.out)
        self.assertEqual(sub["acquisitions"], 1)
        self.assertEqual(info["state_error"], "ConnectionError")
        self.assertEqual(info["emergency_prior"]["error_type"], "ValueError")
        self.assertIsNone(info["acquisition_accounting"]["backend_acquisitions"])
        self.oracle.truth.assert_not_called()

    def test_keyboard_interrupt_is_not_a_prediction(self):
        with patch("pipeline.v2.level3.solve_l3", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                solve.run_solve("L3", 801, out=self.out)
        self.assertFalse(self.out.exists())
        log, = self.out.with_suffix(".replay").glob("*/failure.run.json")
        self.assertEqual(json.loads(log.read_text())["status"], "interrupted")


class CalibrationTests(unittest.TestCase):
    def test_profile_inheritance_and_cache_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.yaml"
            child = Path(tmp) / "child.yaml"
            base.write_bytes(DEFAULT_PROFILE.read_bytes())
            child.write_text("extends: base.yaml\nname: variant\nnoise:\n  curr_rel: 0.0001\n")
            p = load_profile(child)
            self.assertEqual(p.noise["curr_rel"], .0001)
            self.assertEqual(p.noise["curr_pair_rel"], load_profile().noise["curr_pair_rel"])
            base.write_text(base.read_text().replace("ht_kv: 300", "ht_kv: 200"))
            self.assertNotEqual(p.sha256, load_profile(child).sha256)
            for parent in ("child.yaml", "../base.yaml"):
                child.write_text(f"extends: {parent}\n")
                with self.assertRaises(ValueError):
                    load_profile(child)

    def test_grating_scale_is_invariant_to_offset_and_rotation(self):
        grid = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
        detector = 935 * grid @ np.array([[0., 1.], [-1., 0.]]) + [3., -7.]
        self.assertAlmostEqual(magnification([grid, detector]), 935.)
        with self.assertRaises(ValueError):
            magnification([grid[:2], detector[:2]])
