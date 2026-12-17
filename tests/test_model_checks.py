"""The Bragg check can be tested without access to any development archive."""
import unittest
from unittest.mock import patch

import numpy as np

from tools import model_checks as checks


class ModelChecksTest(unittest.TestCase):
    def test_quarter_turn_symmetry_and_wrap(self):
        angles = np.array([0., np.pi / 4 - .001])
        arms = 2 * np.exp(1j * np.array([np.pi / 2, -np.pi / 4 + .001]))
        np.testing.assert_allclose(checks._errors(arms, 2., angles),
                                   [[0., 0.], [0., .002]], atol=1e-14)

    def test_ablation_prior_and_independent_rows(self):
        self.assertEqual(checks._rms_sd(np.zeros((0, 2))), 1.)
        self.assertAlmostEqual(checks._rms_sd(np.eye(2)), 1. / np.sqrt(2.))

    def test_separate_lens_perturbations(self):
        spec = [(n, k) for n in (*checks.LENSES, "objective_lens")
                for k in ("z_mm", "gain", "half_width_mm")]
        x = np.arange(1., len(spec) + 1.)
        batch = checks._perturbed_columns(spec, x)
        expected = np.tile(x, (4, 1))
        expected[1, 2:12:3] *= .95
        expected[2, 2:12:3] *= 1.05
        expected[3, :12:3] += .2
        np.testing.assert_array_equal(batch, expected)
        np.testing.assert_array_equal(x, expected[0])

    def test_bootstrap_preserves_seed_pairing(self):
        rows = [dict(finite_cone_px=x, single_ray_px=x+1., width_minus_5pct_px=x+2.,
                     width_plus_5pct_px=x+3., axial_plus_0p2mm_px=x+4.,
                     both_sd=x/8, radius_only_sd=x/8+.125, angle_only_sd=x/8+.25)
                for x in range(5)]
        changes = checks._paired_changes(rows)
        self.assertEqual(changes["axial_plus_0p2mm_px"], dict(median=4., ci95=[4., 4.]))
        self.assertEqual(changes["angle_only_sd"], dict(median=.25, ci95=[.25, .25]))

    def test_known_finite_cone_and_derivative_stability(self):
        # Generate noiseless public-model arms at nominal settings.
        estimates = {}
        for name in checks.LENSES:
            lens = checks.level3.fs.D["lenses"][name]
            estimates[name] = dict(gain=[1.], half_width_mm=[1e3 * lens["a"]], z_mm=[1e3 * lens["z"]])
        spec = checks.PROFILE.parameter_keys(estimates)
        x = np.array([estimates[n][k][0] for n, k in spec])
        settings = []
        for name in checks.LENSES:
            lens = dict.fromkeys(checks.PROFILE.lenses, 0.)
            lens.update(c1_lens=1., c2_lens=1.)
            lens[name] = .5
            settings.append(dict(lens=lens, deflector={}, down=[]))
        arms = checks.level3.bragg_smooth_from_spec(spec, x, settings, finite_cone=True)[0]
        rows = [dict(setting=st, px=4 * checks.PROFILE.pixel_m,
                     bragg=dict(length_m=abs(a), angle_mod_quarter=np.angle(a)))
                for st, a in zip(settings, arms)]
        with patch.object(checks, "_measurements", return_value=(estimates, rows)):
            full = checks.check_case(801)
            half = checks.check_case(801, step=2e-4)
        self.assertLess(full["finite_cone_px"], 1e-9)
        for key in ("single_ray_px", "width_minus_5pct_px", "width_plus_5pct_px", "axial_plus_0p2mm_px"):
            self.assertGreater(full[key], 1e-6)
        for key in ("radius_only_sd", "angle_only_sd"):
            self.assertLess(full["both_sd"], full[key])
        self.assertAlmostEqual(full["both_sd"], half["both_sd"], places=5)
