import unittest

import numpy as np

from tools.development_intervals import fit_widths, metrics


class DevelopmentIntervalsTest(unittest.TestCase):
    def test_exact_boundary_and_accuracy_clipping(self):
        score, covered = metrics(np.array([.5, -2.]), np.array([.25, .75]))
        np.testing.assert_allclose(score, [.6 * .5 + .4 / 1.25, .4 / 6.75])
        np.testing.assert_array_equal(covered, [True, False])

    def test_shared_error_moment_excludes_self_and_other_parameters(self):
        errors = np.array([[.2, .2, 1.], [-.2, -.2, -1.]])
        axial = np.array([True, True, False])
        _, variance = fit_widths(errors, np.ones_like(errors), axial)
        self.assertAlmostEqual(variance, .04)
        errors[:, 0] *= -1
        self.assertEqual(fit_widths(errors, np.ones_like(errors), axial)[1], 0.)
