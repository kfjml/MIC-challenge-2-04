"""Reproduce the fixed-estimate L3 width study on archived 801–828 errors.

All units below are relative to the public prior standard deviation. This is
offline analysis of a development archive. It cannot change any prediction.
"""
import csv
import json
from pathlib import Path

import numpy as np

ARCHIVE = Path(__file__).resolve().parents[1] / "runs/dev84/parameter_errors.csv"
GRID = (1., .75, .9, 1.1, 1.25, 1.5, 2., 2.5, 3.)
AXIAL = {"diffraction_lens.z_mm", "intermediate_lens.z_mm",
         "projector_lens_1.z_mm", "projector_lens_2.z_mm"}


def read_l3():
    grouped = {s: {} for s in range(801, 829)}
    with ARCHIVE.open() as stream:
        for row in csv.DictReader(stream):
            if row["level"] != "L3":
                continue
            seed, name = int(row["seed"]), row["parameter"]
            if seed not in grouped or name in grouped[seed]:
                raise ValueError(f"Unexpected or duplicate entry for seed {seed}, {name}")
            grouped[seed][name] = [float(row[k]) for k in ("error_prior", "sigma_prior", "loss")]
    names = sorted(grouped[801])
    if not AXIAL.issubset(names) or any(sorted(g) != names for g in grouped.values()):
        raise ValueError("Incomplete development archive")
    values = np.asarray([[group[n] for n in names] for group in grouped.values()])
    errors, widths, losses = np.moveaxis(values, -1, 0)
    if not np.isfinite(values).all() or np.any(widths <= 0):
        raise ValueError("Malformed development values")
    scores, _ = metrics(errors, widths)
    np.testing.assert_allclose(scores, 1 - losses, atol=1e-12, rtol=0.)
    return errors, widths, np.array([name in AXIAL for name in names])


def metrics(errors, widths):
    """Official accuracy and interval combination, with truth in prior units."""
    distance = np.abs(errors)
    accuracy = np.maximum(0., 1. - distance)
    interval = 1. / (1. + widths + 10 * np.maximum(0., distance - 2 * widths))
    return .6 * accuracy + .4 * interval, distance <= 2 * widths


def fit_widths(error, width, axial):
    multiplier = max(GRID, key=lambda k: metrics(error, k * width)[0].mean())
    # One common zero-centred axial shift per case would contribute the same
    # second moment to each pair of distinct axial errors. Estimate this term
    # using only the training subset. It can also capture shared bias.
    e = error[:, axial]
    n = e.shape[1]
    pair_moment = np.mean(e.sum(axis=1)**2 - (e**2).sum(axis=1)) / (n * (n - 1))
    return multiplier, float(max(0., pair_moment))


def study():
    errors, widths, axial = read_l3()
    factor, variance = fit_widths(errors[:14], widths[:14], axial)
    result = dict(fit="801–814", validation="815–828", multiplier=factor,
                  shared_axial_sd_prior=float(np.sqrt(variance)))
    samples = np.random.default_rng(42).integers(14, size=(10000, 14))
    baseline = metrics(errors[14:], widths[14:])[0].mean(axis=1)
    for name, sigma in (("original", widths), ("rescaled", factor * widths),
                        ("rescaled_plus_axial", np.sqrt((factor * widths)**2 + axial * variance))):
        score, covered = metrics(errors[14:], sigma[14:])
        delta = score.mean(axis=1) - baseline
        result[name] = dict(score=float(score.mean()), coverage=float(covered.mean()),
                            axial_coverage=float(covered[:, axial].mean()),
                            improved_seeds=int((delta > 0).sum()),
                            paired_score_delta=float(delta.mean()),
                            paired_95pct_ci=np.quantile(delta[samples].mean(axis=1), [.025, .975]).tolist())
    return result


if __name__ == "__main__":
    print(json.dumps(study(), indent=2, allow_nan=False))
