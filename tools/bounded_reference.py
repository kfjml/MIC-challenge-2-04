"""Experimental randomized integration of a bounded local reference posterior.

The input is a quadratic negative log posterior at fixed UP-only hysteresis,
in physical units. Its covariance is inverse curvature before truncation and
includes the Gaussian gain priors. Supply its full, unprojected gradient at
the expansion point, including nonzero components at active constraints.
The hysteresis slots are placeholders with zero gradient and fixed reference
values. Their covariance rows and columns are unused.

This assumes that each UP-only gain affects the likelihood solely through
gain * (1 + hysteresis). It extrapolates the quadratic beyond the fitted box
before imposing physical support. Unspecified nuisance limits are infinite.
No nonlinear imaging discrepancy or empirical calibration is inferred here.
"""
import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri_exp
from scipy.stats import qmc


def _truncated_normal(u, a, b):
    """Inverse CDF and log mass, reflecting right tails to avoid cancellation."""
    reflect = a > 0
    left, right = np.where(reflect, -b, a), np.where(reflect, -a, b)
    lo, hi = log_ndtr(left), log_ndtr(right)
    if np.any(hi <= lo):
        raise ValueError("Unresolved conditional Gaussian mass")
    mass = hi + np.log(-np.expm1(lo - hi))
    u = np.where(reflect, 1 - u, u)
    z = ndtri_exp(np.logaddexp(lo, np.log(u) + mass))
    return np.where(reflect, -z, z), mass


def _moments(x, logw):
    w = np.exp(logw - logsumexp(logw))
    mean = w @ x
    delta = x - mean
    return mean, (delta.T * w) @ delta, 1 / (len(w) * (w @ w))


def bounded_reference(location, covariance, gain_indices, h_indices, *, gradient,
                      gain_means, gain_sigmas, gain_bounds, h_bounds, nuisance_bounds=None,
                      power=12, replicates=8, seed=123, tolerance=.005):
    """Return moments and numerical diagnostics from independent scrambled Sobol nets.

    Each scramble has 2**power points. Error estimates use between-scramble
    variation and changes from the first half-net. Both are diagnostics only,
    with no guarantee against missed probability mass or ratio-estimator bias.
    Mean errors are divided by marginal SDs and covariance errors by products
    of SDs. Weight ESS fraction describes concentration, not independent draws.
    """
    x, C, grad = (np.asarray(v, float) for v in (location, covariance, gradient))
    n = len(x)
    gi, hi = np.asarray(gain_indices, int), np.asarray(h_indices, int)
    k = len(gi)
    nuisance_bounds = nuisance_bounds or {}
    indices = [*gi, *hi, *nuisance_bounds]
    if (k < 1 or len(hi) != k or len(set(indices)) != len(indices)
            or any(i < 0 or i >= n for i in indices)):
        raise ValueError("Distinct valid coordinate indices required")
    if (C.shape != (n, n) or grad.shape != (n,) or x.shape != (n,)
            or any(not np.isfinite(v).all() for v in (x, C, grad)) or np.any(grad[hi])):
        raise ValueError("Invalid reference or nonzero gradient in a fixed hysteresis slot")
    if power < 3 or replicates < 2 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Use at least two scrambles, eight points and a positive tolerance")
    gm, gs, gb, hb = (np.asarray(v, float) for v in (gain_means, gain_sigmas, gain_bounds, h_bounds))
    if (gm.shape != (k,) or gs.shape != (k,) or gb.shape != (k, 2) or hb.shape != (k, 2)
            or not all(np.isfinite(v).all() for v in (gm, gs, gb, hb))
            or np.any(gs <= 0) or np.any(hb[:, 0] <= -1)):
        raise ValueError("Invalid gain or hysteresis prior")
    bounds = np.tile([-np.inf, np.inf], (n, 1))
    bounds[gi], bounds[hi] = gb, hb
    for j, limits in nuisance_bounds.items():
        bounds[j] = limits
    if not np.all((bounds[:, 0] < bounds[:, 1]) & (x >= bounds[:, 0]) & (x <= bounds[:, 1])):
        raise ValueError("Ordered bounds containing the expansion point required")

    # Complete the square in the fixed-h reference, retaining the linear term.
    free = np.delete(np.arange(n), hi)
    cov = C[np.ix_(free, free)]
    if not np.allclose(cov, cov.T, atol=1e-14):
        raise ValueError("Symmetric inverse curvature required")
    L = np.linalg.cholesky(cov)
    mu = x[free] - cov @ grad[free]

    def scramble(random_seed):
        u = qmc.Sobol(n, scramble=True, seed=random_seed).random_base2(power)
        u = np.maximum(u, np.finfo(float).eps)
        samples = np.empty_like(u)
        h = hb[:, 0] + (hb[:, 1] - hb[:, 0]) * u[:, hi]
        samples[:, hi] = h
        ratio = (1 + h) / (1 + x[hi])
        z = np.empty((len(u), len(free)))
        logw = np.zeros(len(u))
        # Conditional truncation changes the proposal density by a product
        # of coordinate masses. Physical gain limits move in reference space.
        for j, idx in enumerate(free):
            centre = mu[j] + z[:, :j] @ L[j, :j]
            lower, upper = bounds[idx]
            if idx in gi:
                scale = ratio[:, np.flatnonzero(gi == idx)[0]]
                lower, upper = lower * scale, upper * scale
            z[:, j], logmass = _truncated_normal(
                u[:, idx], (lower - centre) / L[j, j], (upper - centre) / L[j, j])
            logw += logmass
            samples[:, idx] = centre + L[j, j] * z[:, j]
        reference = samples[:, gi]
        gain = reference / ratio
        samples[:, gi] = gain
        # Replace the reference prior and include |d gain / d reference|.
        logw += (.5 * ((reference - gm) / gs)**2 - .5 * ((gain - gm) / gs)**2
                 - np.log(ratio)).sum(axis=1)
        if not np.isfinite(logw).all():
            raise ValueError("Non-finite importance weights")
        half = len(u) // 2
        return _moments(samples[:half], logw[:half]), _moments(samples, logw)

    low, high = zip(*(scramble(seed + i) for i in range(replicates)))
    means, covs, fractions = map(np.array, zip(*high))
    mean, cov = means.mean(axis=0), covs.mean(axis=0)
    sd = np.sqrt(np.diag(cov))
    if not np.all(sd > 0):
        raise ValueError("Degenerate integration, inspect support and weight concentration")
    errors = {}
    for j, (name, values, units) in enumerate((("mean", means, sd), ("cov", covs, np.outer(sd, sd)))):
        previous = np.mean([r[j] for r in low], axis=0)
        errors[name + "_max_scaled_se"] = float(np.max(values.std(axis=0, ddof=1) / units) / np.sqrt(replicates))
        errors[name + "_max_scaled_change"] = float(np.max(abs(values.mean(axis=0) - previous) / units))
    return dict(mean=mean, covariance=cov, metadata=dict(
        diagnostic_only=True, coverage_calibrated=False, uncertainty_releasable=False,
        points_per_scramble=2**power, replicates=replicates, seed=seed,
        min_weight_ess_fraction=float(min(fractions)), tolerance=tolerance,
        numerical_checks_passed=max(errors.values()) <= tolerance, **errors))
