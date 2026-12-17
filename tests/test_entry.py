"""Regression tests for the challenge CLI and the L3 uncertainty adjustment."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import solve
from pipeline.v2 import solve as runner
from pipeline.v2.posterior_summary import submission_posterior, summarize_posterior
from pipeline.v2.validation import validate_submission


class EntryTest(unittest.TestCase):
    def test_profile_overrides_environment_before_model_import(self):
        # A fresh process is required because the optics modules cache their profile.
        check = """
import solve
from pipeline.v2 import solve as runner
from unittest.mock import patch
with patch.object(runner, '_provenance', return_value={}), \\
     patch('tem_twin3.column_oracle.ColumnOracle', side_effect=StopIteration) as oracle:
    try:
        solve.main()
    except StopIteration:
        pass
    from analytic import design
    oracle.assert_called_once_with('L1', 801, column=str(design.DESIGN_YAML))
    print(design.DESIGN_YAML)
"""
        profile = runner.ROOT_DIR / "profiles/titan_p2.yaml"
        result = subprocess.run(
            [sys.executable, "-c", check, "--level", "L1", "--seed", "801",
             "--profile", str(profile)], cwd=runner.ROOT_DIR, check=True,
            env=dict(os.environ, MIC_PROFILE="titan_3217", MIC_PROFILE_PATH=""),
            text=True, stdout=subprocess.PIPE,
        )
        self.assertEqual(Path(result.stdout.strip()), profile.with_name("titan_p2_tem.yaml"))

    def test_invalid_profile_paths_fail_before_dispatch(self):
        with patch.object(runner, "run_solve") as run:
            for path in ["does-not-exist.yaml", str(runner.ROOT_DIR / "README.md")]:
                with self.subTest(path=path), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    solve.main(["--level", "L1", "--seed", "801", "--profile", path])
            run.assert_not_called()

    def test_root_cli_and_research_options(self):
        opts = ["--level", "L3", "--seed", "801"]
        with patch.object(runner, "run_solve") as run:
            solve.main(opts + ["--url", "http://localhost:9001/", "--out", "a.json",
                               "--team", "test", "--z-scale", "1.25"])
            run.assert_called_once_with(level="L3", seed=801, url="http://localhost:9001/call",
                                        out=Path("a.json"), team="test", z_scale=1.25)
            for flag in ["--l3-ruler-only", "--diag", "--score"]:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    solve.main(opts + [flag])
            runner.main(opts + ["--l3-ruler-only", "--quiet", "--server", "--port", "8791"])
            self.assertTrue(run.call_args.kwargs["l3_ruler_only"])
            self.assertTrue(run.call_args.kwargs["server"])
            self.assertEqual(run.call_args.kwargs["port"], 8791)
            self.assertFalse(run.call_args.kwargs["verbose"])

    def test_url_and_server_mismatch(self):
        self.assertEqual(runner._column_url("https://[::1]/oracle/call/"), "https://[::1]/oracle/call")
        for invalid in ("", "file:///test", "http://", "http://host:99999", "http://host:0",
                        "http://user:pass@host", "http://host/?x=1", "http://host/#path"):
            with self.subTest(url=invalid), self.assertRaises(ValueError):
                runner._column_url(invalid)
        with (patch.object(runner, "_provenance"),
              patch("tem_twin3.column_oracle.ColumnOracle") as local,
              patch("tem_twin3.column_oracle.client.ColumnClient") as client):
            client.return_value.state.return_value = {"level": "L2", "seed": 801}
            with self.assertRaisesRegex(ValueError, "level/seed mismatch"):
                runner.run_solve("L3", 801, url="https://example.test/column")
            client.assert_called_once_with(host="example.test", port=443)
            self.assertEqual(client.return_value.url, "https://example.test/column/call")
            local.assert_not_called()

    def test_preflight_guards(self):
        with patch.object(runner, "_provenance") as provenance:
            for scale in [0., -1., float("inf"), float("nan")]:
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    runner.run_solve("L3", 801, z_scale=scale)
            for options in [dict(diag=True), dict(score_submission=True)]:
                with self.assertRaisesRegex(ValueError, "reserved holdout"):
                    runner.run_solve("L3", 865, **options)
            provenance.assert_not_called()

    def test_local_level_defaults_and_explicit_override(self):
        runs = runner.ROOT_DIR / "runs"
        runs.mkdir(exist_ok=True)
        for level, override, expected in [("L1", None, 1.), ("L2", None, 1.),
                                          ("L3", None, 1.5), ("L3", 1., 1.)]:
            sub = dict(level=level, team="edmore_v2", seed=801, estimates={},
                       identifiability={}, acquisitions=0)
            with (self.subTest(level=level, override=override),
                  tempfile.TemporaryDirectory(dir=runs) as tmp,
                  patch.object(runner, "_provenance", return_value={}),
                  patch("tem_twin3.column_oracle.ColumnOracle") as oracle,
                  patch(f"pipeline.v2.level{level[-1]}.solve_{level.lower()}",
                        return_value=(sub, {})) as dispatch,
                  redirect_stdout(StringIO())):
                oracle.return_value.state.return_value = {"acquisitions": 0}
                oracle.return_value.hidden_parameters.return_value = {}
                out = Path(tmp) / "sub.json"
                args = ["--level", level, "--seed", "801", "--out", str(out)]
                solve.main(args if override is None else args + ["--z-scale", str(override)])
                self.assertEqual(dispatch.call_args.kwargs["z_scale"], expected)
                config = json.loads(out.with_suffix(".run.json").read_text())["configuration"]
                self.assertEqual(config["z_scale"], expected)
                self.assertFalse(config["server"])


class PosteriorScaleTest(unittest.TestCase):
    def setUp(self):
        self.result = dict(z=np.array([.98]), cov_z=np.array([[.15**2]]), grad_z=np.zeros(1),
                           raw_residuals=np.ones(1), chi2_red=1.,
                           numerical_diagnostics={"locally_stationary": True})

    def test_bounded_mean_and_raw_diagnostics_unchanged(self):
        spec = [("lens", "gain", 1., .05, -1., 1.)]
        raw = summarize_posterior(spec, self.result)
        scaled = summarize_posterior(spec, self.result, z_scale=1.5)
        mu, sigma = raw["estimates"]["lens"]["gain"]
        self.assertEqual(scaled["estimates"]["lens"]["gain"], [mu, sigma * 1.5])
        self.assertEqual(scaled["sig_raw_map"], raw["sig_raw_map"])
        self.assertEqual(scaled["metadata"]["reported_sigma_multiplier"], 1.5)
        self.assertEqual(submission_posterior(spec, self.result, z_scale=1.5), scaled)

    def test_joint_temperature_and_identifiability(self):
        spec = [("lens", "gain", 1., .05, -2.5, 2.5),
                ("lens", "hysteresis", .00275, .00225, -1., 1.)]
        self.result.update(z=np.array([.1, 0.]), cov_z=np.diag([.08**2, .02**2]),
                           grad_z=np.zeros(2), observed_down_lenses=[])
        raw = summarize_posterior(spec, self.result, chi_infl=1.1)
        scaled = summarize_posterior(spec, self.result, chi_infl=1.1, z_scale=1.5)
        self.assertEqual(scaled["metadata"]["joint_up_only"]["metadata"]["temperature"], 1.1)
        self.assertEqual(raw["identifiability"]["lens.gain"], "well")
        self.assertEqual(scaled["identifiability"]["lens.gain"], "coarse")
        for key, (mu, sigma) in raw["estimates"]["lens"].items():
            self.assertEqual(scaled["estimates"]["lens"][key], [mu, sigma * 1.5])


class FallbackTest(unittest.TestCase):
    def setUp(self):
        self.spec = [("objective_lens", "gain", 1., .05, -2.5, 2.5),
                     ("objective_lens", "half_width_mm", 5., .75, -2.5, 2.5),
                     ("objective_lens", "hysteresis", .00275, .002, -1.125, 1.125),
                     ("objective_lens", "z_mm", 900., 2., -2.5, 2.5)]
        self.fit = dict(z=np.array([.2, 0., 0., 2.5]), x=np.array([1.01, 5., .00275, 905.]),
                        cov_z=np.eye(4)*.04**2, grad_z=np.zeros(4), raw_residuals=np.ones(4),
                        chi2_red=1., numerical_diagnostics={"locally_stationary": True},
                        observed_down_lenses=[])

    def test_nonfinite_fit_uses_prior_centres_only_where_needed(self):
        self.fit["x"][:2] = np.nan
        self.fit["z"][1] = np.nan
        self.fit["cov_z"][3, 3] = np.nan
        posterior = submission_posterior(self.spec, self.fit, z_scale=1.5)
        self.assertFalse(posterior["releasable"])
        self.assertEqual(posterior["metadata"]["fallback"]["prior_centres"],
                         ["objective_lens.half_width_mm"])
        estimates = posterior["estimates"]["objective_lens"]
        self.assertEqual(estimates["gain"][0], 1.01)
        self.assertEqual(estimates["half_width_mm"][0], 5.)
        for element, key, _, prior, *_ in self.spec:
            self.assertGreaterEqual(estimates[key][1], prior)
            self.assertEqual(posterior["identifiability"][f"{element}.{key}"], "not")
        json.dumps(posterior, allow_nan=False)

    def test_only_unintegrated_near_bounds_receive_floor(self):
        self.fit["z"][[1, 3]] = [2.46, 2.46]
        self.fit["x"][[1, 3]] = [6.845, 904.92]
        raw = summarize_posterior(self.spec, self.fit, z_scale=1.5)
        self.assertFalse(raw["releasable"])
        result = submission_posterior(self.spec, self.fit, z_scale=1.5)
        self.assertEqual(result["metadata"]["fallback"]["affected"],
                         ["objective_lens.half_width_mm", "objective_lens.z_mm"])
        for key in ["gain", "hysteresis"]:
            self.assertEqual(result["estimates"]["objective_lens"][key],
                             raw["estimates"]["objective_lens"][key])

    def test_refused_joint_fit_still_writes_submission_and_reason(self):
        # Stub acquisitions and optimizer only. Run the real CLI, solve_l3,
        # posterior checks, schema validation, replay and two output writers.
        from pipeline.v2 import level3

        hidden = {"objective_lens": [s[1] for s in self.spec]}
        self.fit.update(H=np.eye(4), final_fit_controller={},
                        fit=SimpleNamespace(optimality=0., success=True, status=1,
                                            nfev=1, message="synthetic fit"))
        returns = dict(collect_stage0_currents=([], []), prefit_stage0=(np.zeros(4), {}),
                       stage1_settings=[], _causal_stage1_init=np.zeros(4),
                       fit_joint_l3=self.fit, select_bragg_settings_l3=[],
                       select_deflected_blanks_l3=[], collect_stage2d_hysteresis=([], [], []))
        af = dict(design={"knob": "objective_lens"}, grating_snap=None, total_shots=0)
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(runner, "_provenance", return_value={}),
              patch("tem_twin3.column_oracle.ColumnOracle") as oracle,
              patch.multiple(level3, **{k: Mock(return_value=v) for k, v in returns.items()}),
              patch.object(level3.afg, "autofocus_and_acquire_grating", return_value=af),
              patch("pipeline.v2.final_fit_controller.fit_final_with_branches", return_value=self.fit)):
            col = oracle.return_value
            col.state.return_value = {"acquisitions": 0}
            col.hidden_parameters.return_value = hidden
            col.nominal.return_value = {"objective_lens": {"z_mm": 900., "half_width_mm": 5.}}
            out = Path(tmp) / "submission.json"
            solve.main(["--level", "L3", "--seed", "801", "--out", str(out)])
            sub = json.loads(out.read_text())
            validate_submission(sub, hidden, level="L3", seed=801)
            record = json.loads(out.with_suffix(".run.json").read_text())
            self.assertEqual(record["submission"], sub)
            self.assertEqual(record["status"], "completed")
            fallback = record["diagnostics"]["uncertainty"]["fallback"]
            self.assertFalse(fallback["posterior_releasable"])
            self.assertEqual(fallback["reason"], "other_active_bounds_require_joint_bounded_integration")
            self.assertEqual(sub["estimates"]["objective_lens"]["gain"], [1.01, .05])
            self.assertEqual(sub["estimates"]["objective_lens"]["z_mm"], [905., 2.])
            self.assertEqual(sub["identifiability"]["objective_lens.hysteresis"], "not")
            self.assertEqual(sub["identifiability"]["objective_lens.half_width_mm"], "well")
            col.truth.assert_not_called()
