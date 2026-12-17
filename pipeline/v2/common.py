from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIPELINE_DIR = HERE.parent
ROOT_DIR = PIPELINE_DIR.parent
for _p in (str(ROOT_DIR), str(PIPELINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import column_fit as cf


def honest_posterior_1d(
    z_hat: float,
    cov_ii: float,
    grad_i: float,
    lo_z: float,
    hi_z: float,
    chi_infl: float = 1.0,
    z_scale: float = 1.0,
) -> tuple[float, float]:
    from pipeline.v2.numerics import scalar_bounded_moments
    if not math.isfinite(z_scale) or z_scale <= 0:
        raise ValueError("z_scale must be finite and positive")
    tau = max(float(chi_infl), 1.0) * float(z_scale)
    at_lo = z_hat - lo_z <= 1e-3
    at_hi = hi_z - z_hat <= 1e-3
    slope = float(grad_i) if ((at_lo and grad_i > 0) or (at_hi and grad_i < 0)) else 0.
    return scalar_bounded_moments(float(np.clip(z_hat, lo_z, hi_z)), float(cov_ii),
                                  slope, float(lo_z), float(hi_z), tau)


def camera_image_safe(col, exposure_s: float, binning: int, setting):
    try:
        return cf.camera_image(col, exposure_s, binning, setting)
    except (ValueError, RuntimeError) as exc:
        if "zero-size array" not in str(exc):
            raise
        print(f"Skipping setting {setting}: oracle returned no usable rays", flush=True)
        return None


def build_validated_submission(
    col,
    level: str,
    seed: int,
    team: str,
    est: dict,
    ident: dict,
    fallbacks: dict[tuple[str, str], tuple[float, float]] | None = None,
) -> dict:
    """Validate and construct a strictly compliant competition submission dict."""
    hidden = col.hidden_parameters()
    nom = col.nominal()
    fallbacks = fallbacks or {}

    clean_est: dict[str, dict[str, list[float]]] = {}
    clean_ident: dict[str, str] = {}
    for el, keys in hidden.items():
        clean_est[el] = {}
        for k in keys:
            pair = est.get(el, {}).get(k)
            if (
                pair is None
                or len(pair) != 2
                or not math.isfinite(float(pair[0]))
                or not math.isfinite(float(pair[1]))
                or float(pair[1]) <= 0.0
            ):
                if (el, k) in fallbacks:
                    v_fb, s_fb = fallbacks[(el, k)]
                else:
                    v_fb = float(nom[el].get(k, 1.0 if k == "gain" else 0.0))
                    s_fb = 1.0
                pair = [float(v_fb), max(float(s_fb), 1e-12)]
            else:
                pair = [float(pair[0]), max(float(pair[1]), 1e-12)]
            clean_est[el][k] = pair

            verdict = ident.get(f"{el}.{k}", "not")
            if verdict not in ("well", "coarse", "not"):
                verdict = "not"
            clean_ident[f"{el}.{k}"] = verdict

    acq = int(col.state()["acquisitions"])
    return {
        "team": str(team),
        "level": str(level),
        "seed": int(seed),
        "acquisitions": acq,
        "estimates": clean_est,
        "identifiability": clean_ident,
    }
