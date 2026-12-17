"""Synthetic reference integrations only. No column data or acquisitions."""
import unittest

import numpy as np
from scipy.stats import truncnorm

from pipeline.v2.up_only_marginal import joint_reference_marginal
from tools.bounded_reference import bounded_reference


def priors(k):
    return dict(gain_means=np.ones(k), gain_sigmas=np.full(k, .05),
                gain_bounds=np.tile([.875, 1.125], (k, 1)),
                h_bounds=np.tile([.0005, .005], (k, 1)))


class BoundedReferenceTest(unittest.TestCase):
    def test_four_pairs_two_active_nuisances(self):
        # With no gain information the prior must survive the coordinate
        # transform unchanged. Both nuisance gradients point out of stationarity.
        x = np.r_[np.ones(4), np.full(4, .00275), 0., 1.]
        C = np.diag([.05**2] * 4 + [0.] * 4 + [1., .25])
        grad = np.r_[np.zeros(8), 2., -3.]
        result = bounded_reference(x, C, range(4), range(4, 8), gradient=grad,
                                   nuisance_bounds={8: (0., 2.), 9: (-1., 1.)}, **priors(4))
        mu = x - C @ grad
        sd = np.r_[np.full(4, .05), 1., .5]
        centre = np.r_[mu[:4], mu[-2:]]
        lower = np.r_[np.full(4, .875), 0., -1.]
        upper = np.r_[np.full(4, 1.125), 2., 1.]
        tm, tv = truncnorm.stats((lower-centre)/sd, (upper-centre)/sd,
                                 loc=centre, scale=sd, moments="mv")
        expected = np.r_[tm[:4], x[4:8], tm[-2:]]
        scale = np.sqrt(np.r_[tv[:4], np.full(4, .0045**2 / 12), tv[-2:]])
        np.testing.assert_allclose((result["mean"] - expected) / scale, 0., atol=.001)
        np.testing.assert_allclose(result["covariance"] / np.outer(scale, scale), np.eye(10), atol=.003)
        self.assertTrue(result["metadata"]["numerical_checks_passed"])
        self.assertFalse(result["metadata"]["uncertainty_releasable"])

    def test_correlated_gaussian_matches_joint_quadrature(self):
        x = np.array([1.01, .98, .0025, .003, 2.])
        C = np.diag([.006**2, .009**2, 0., 0., .3**2])
        C[0, 1] = C[1, 0] = .006 * .009 * .4
        C[0, 4] = C[4, 0] = .006 * .3 * -.5
        args = (x, C, [0, 1], [2, 3])
        exact = joint_reference_marginal(*args, reference_h=x[2:4], **priors(2))
        approx = bounded_reference(*args, gradient=np.zeros(5), **priors(2))
        scale = np.sqrt(np.diag(exact["covariance"]))
        np.testing.assert_allclose((approx["mean"] - exact["mean"]) / scale, 0., atol=.001)
        delta = (approx["covariance"] - exact["covariance"]) / np.outer(scale, scale)
        np.testing.assert_allclose(delta, 0., atol=.003)

    def test_correlated_nuisance_quadrant(self):
        # The second truncation changes the first coordinate's marginal.
        rho = .6
        C = np.diag([.01**2, 0., 1., 1.])
        C[2, 3] = C[3, 2] = rho
        result = bounded_reference([1., .00275, 0., 0.], C, [0], [1], gradient=np.zeros(4),
                                   nuisance_bounds={2: (0., np.inf), 3: (0., np.inf)}, **priors(1))
        mass = .25 + np.arcsin(rho) / (2 * np.pi)
        mean = (1 + rho) / (2 * np.sqrt(2 * np.pi) * mass)
        cross = rho + np.sqrt(1 - rho**2) / (2 * np.pi * mass) - mean**2
        np.testing.assert_allclose(result["mean"][2:], mean, atol=.001)
        self.assertAlmostEqual(result["covariance"][2, 3], cross, delta=.001)

    def test_small_net_reports_inadequate_resolution(self):
        args = ([1., .00275], np.diag([.01**2, 0.]), [0], [1])
        result = bounded_reference(*args, gradient=[0., 0.], power=3, replicates=2, **priors(1))
        self.assertFalse(result["metadata"]["numerical_checks_passed"])
        with self.assertRaises(ValueError):
            bounded_reference(*args, gradient=[0., .01], **priors(1))
