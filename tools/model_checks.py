"""Bragg model checks on the archived dev84 L3 fits, seeds 801–828.

Run python -m tools.model_checks from the repository root. This reads frozen
estimates and accepted Bragg measurements only. Each case reports the median
Euclidean arm error in binned pixels, accounting for fourfold symmetry.

Three separate finite-cone stress tests change all four projection lenses
together, relative to each frozen estimate. Scale fringe half-widths by 0.95
or 1.05 at fixed peak field, or translate all four lens centres by +0.2 mm
along the column. The specimen and camera remain fixed. This is an axial
offset, with no tilt or lateral decentring. A fourth test replaces the cone
with one ray at the unchanged estimate. No parameter is refitted.

Each bootstrap draw resamples whole seeds with replacement. Reported CIs
are percentile intervals for the median paired change from the baseline.

The ablation uses the robustly weighted finite-cone Jacobian of Bragg data
alone. Each SD is the RMS of local marginal standard deviations in prior
units for the gain, width and position of four projection lenses. All other
parameters are fixed. These in-sample diagnostics ignore bounds and cannot
establish generalisation, interval coverage or score.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from pipeline.v2 import level3
from pipeline.v2.instrument_profile import PROFILE
from pipeline.v2.numerics import central_jacobian, soft_l1_terms, stable_precision_inverse

ARCHIVE = Path(__file__).resolve().parents[1] / "runs/dev84/cases/L3"
LENSES = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")


def _measurements(seed):
    if seed not in range(801, 829):
        raise ValueError("This diagnostic is restricted to development seeds 801–828")
    case = ARCHIVE / str(seed)
    run = json.loads((case / "submission.run.json").read_text())
    config = run["configuration"]
    raw = (case / "submission.json").read_bytes()
    if (hashlib.sha256(raw).hexdigest() != run["submission_sha256"]
            or int(config["seed"]) != seed or config["level"] != "L3"
            or config["l3_neural_checkpoint"] or config["final_bragg_scatter"] != "off"):
        raise ValueError(f"Unexpected development submission for {seed}")
    log, = (case / "submission.replay").glob("*/events.jsonl")
    with log.open() as stream:
        fit, = (e for e in map(json.loads, stream) if e.get("stage") == "final_after_pruning")
    rows = [r for r in fit["rows"] if r.get("bragg") is not None]
    if not rows:
        raise ValueError(f"No usable Bragg frames for {seed}")
    return json.loads(raw)["estimates"], rows


def _errors(arms, length, angle):
    """Residuals in log radius and radians, modulo the four equivalent arms."""
    dtheta = np.angle(np.exp(4j * (np.angle(arms) - angle))) / 4
    return np.stack((np.log(np.abs(arms) / length), dtheta), axis=-1)


def _rms_sd(jac):
    """RMS local marginal SD in prior units, assuming independent unit priors."""
    covariance = stable_precision_inverse(np.eye(jac.shape[1]) + jac.T @ jac)
    return float(np.sqrt(np.diag(covariance).mean()))


def _perturbed_columns(spec, x):
    """Baseline, narrower fringes, wider fringes and axial offset, in order."""
    batch = np.tile(x, (4, 1))
    widths = [spec.index((n, "half_width_mm")) for n in LENSES]
    centres = [spec.index((n, "z_mm")) for n in LENSES]
    batch[1, widths] *= .95
    batch[2, widths] *= 1.05
    batch[3, centres] += .2
    return batch


def _paired_changes(cases):
    draws = np.random.default_rng(42).integers(len(cases), size=(10000, len(cases)))
    changes = {}
    for key in ("single_ray_px", "width_minus_5pct_px", "width_plus_5pct_px", "axial_plus_0p2mm_px",
                "radius_only_sd", "angle_only_sd"):
        baseline = "both_sd" if key.endswith("_sd") else "finite_cone_px"
        delta = np.array([row[key] - row[baseline] for row in cases])
        samples = np.median(delta[draws], axis=1)
        changes[key] = dict(median=float(np.median(delta)),
                            ci95=np.percentile(samples, [2.5, 97.5]).tolist())
    return changes


def check_case(seed, step=4e-4):
    estimates, rows = _measurements(seed)
    spec = PROFILE.parameter_keys(estimates)
    x = np.array([estimates[n][k][0] for n, k in spec])
    keys = [(n, k) for n in LENSES for k in ("gain", "half_width_mm", "z_mm")]
    indices = [spec.index(key) for key in keys]
    scales = [PROFILE.prior_sigma(k, {"half_width_mm": 1e3 * level3.fs.D["lenses"][n]["a"]})
              for n, k in keys]
    settings = [r["setting"] for r in rows]
    length = np.array([r["bragg"]["length_m"] for r in rows])
    angle = np.array([r["bragg"]["angle_mod_quarter"] for r in rows])
    px = np.array([r["px"] for r in rows])
    noise = level3.NoiseConfigL3()
    sigma = np.array([level3._bragg_scales(r["bragg"], r["px"], noise, "off") for r in rows])

    def predict(z, finite_cone=True):
        batch = np.tile(x, (len(z), 1))
        batch[:, indices] += z * scales
        return level3.bragg_smooth_from_spec(spec, batch, settings, finite_cone=finite_cone)

    def residual(z):
        return (_errors(predict(z), length, angle) / sigma).reshape(len(z), -1)

    zero = np.zeros(len(keys))
    jac = central_jacobian(residual, zero, range(len(keys)), step)
    models = level3.bragg_smooth_from_spec(spec, _perturbed_columns(spec, x), settings, finite_cone=True)
    finite = models[0]
    _, weights = soft_l1_terms((_errors(finite, length, angle) / sigma).ravel(), scale=3.)
    jac *= weights[:, None]

    def distance_px(arms):
        # Rotate to the nearest symmetry-equivalent arm before comparing centres.
        dtheta = _errors(arms, length, angle)[..., 1]
        return np.abs(np.abs(arms) * np.exp(1j * dtheta) - length) / px

    single = predict(zero[None], finite_cone=False)[0]
    base, narrower, wider, shifted = np.median(distance_px(models), axis=1)
    return dict(frames=len(rows), finite_cone_px=base, width_minus_5pct_px=narrower,
                width_plus_5pct_px=wider, axial_plus_0p2mm_px=shifted,
                single_ray_px=np.median(distance_px(single)), both_sd=_rms_sd(jac),
                radius_only_sd=_rms_sd(jac[::2]), angle_only_sd=_rms_sd(jac[1::2]))


if __name__ == "__main__":
    cases = [check_case(seed) for seed in range(801, 829)]
    medians = {k: float(np.median([r[k] for r in cases])) for k in cases[0] if k != "frames"}
    print(json.dumps(dict(development_cases=len(cases), frames=sum(r["frames"] for r in cases),
                          lenses=LENSES,
                          perturbations="Separate common half-width changes at fixed peak field "
                                        "or a common axial shift. Frozen fits, fixed camera and specimen.",
                          px="Median arm error in binned pixels per seed",
                          sd="RMS marginal SD in prior units, 12 free lens parameters, Bragg only",
                          ci95="Percentile CI of median paired change, 10,000 seed resamples",
                          finite_cone_lower_error=sum(int(r["finite_cone_px"] < r["single_ray_px"])
                                                      for r in cases),
                          medians_over_cases=medians,
                          paired_changes_from_finite_cone_or_both=_paired_changes(cases)),
                     indent=2, allow_nan=False))
