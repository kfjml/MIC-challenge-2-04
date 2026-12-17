from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
PIPELINE_DIR = HERE.parent
ROOT_DIR = PIPELINE_DIR.parent
for _p in (
    str(ROOT_DIR),
    str(PIPELINE_DIR),
    str(ROOT_DIR / "analytic"),
    str(ROOT_DIR / "EDMORE" / "vendor" / "talos-twin"),
    str(ROOT_DIR / "EDMORE" / "vendor" / "emtwin"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bragg
import column_fit as cf
import fastsim as fs
import l1
from tem_twin3.column_oracle import ColumnOracle
from tem_twin3.column_oracle.score import score

from pipeline.v2 import autofocus_grating as afg
from pipeline.v2.instrument_profile import PROFILE
from pipeline.v2.solve import _guard_holdout
from pipeline.v2 import exact_upstream as eu
from pipeline.v2 import nonlinear_spots as ns
from pipeline.v2.diagnostics import uncertainty_diagnostics
from pipeline.v2.measurements import CameraFrame
from pipeline.v2.common import build_validated_submission, camera_image_safe, honest_posterior_1d

def _record_recovery(stage, error, *, col=None, settings=None, fallback=None):
    """Record tolerant recovery without serializing exception text or image data."""
    import logging
    evidence = {"stage": stage, "error_type": type(error).__name__,
                "settings": settings, "fallback": fallback}
    logging.getLogger(__name__).warning("L2 recovery: %s", evidence)
    if col is not None:
        from pipeline.v2.replay import record_stage
        record_stage(col, "l2_recovery", [], diagnostics=evidence)
    return evidence


BASE_OFF = {n: 0.0 for n in fs.LENSES if n not in ("c1_lens", "c2_lens")}
C1_OFF = {**BASE_OFF, "c1_lens": 0.0, "c2_lens": 1.0}
L2_LENSES = [
    "c3_lens",
    "mini_condenser",
    "objective_lens",
    "diffraction_lens",
    "intermediate_lens",
    "projector_lens_1",
    "projector_lens_2",
]
L2_DEFL = [
    "beam_deflector_upper",
    "beam_deflector_lower",
    "image_deflector_upper",
    "image_deflector_lower",
]
IMG_LENSES = [
    "objective_lens",
    "diffraction_lens",
    "intermediate_lens",
    "projector_lens_1",
    "projector_lens_2",
]
PX1 = PROFILE.pixel_m
PX2 = 2 * PROFILE.pixel_m
PX4 = 4 * PROFILE.pixel_m
HALF_CAM = PROFILE.half_camera_m
MAX_SIM_ELECTRONS = float(PROFILE.max_electrons)


@nb.njit(cache=True, fastmath=True, inline="always")
def _next_smooth_step_dE(z, z_end, L, steps, D, ef, ld, df, hmax):
    h = hmax
    active = False
    z_next = z_end
    z_bp = z_end

    if z < eu.Z_CONST:
        for k in range(steps.shape[0]):
            d = steps[k, 1]
            z_lo = steps[k, 0] - steps[k, 3] * d
            z_hi = steps[k, 0] + steps[k, 3] * d
            if z < z_lo - 1e-13:
                if z_lo < z_next:
                    z_next = z_lo
                if z_lo < z_bp:
                    z_bp = z_lo
            elif z < z_hi - 1e-13:
                active = True
                if z_hi < z_bp:
                    z_bp = z_hi
                u = (z - steps[k, 0]) / d
                hi = ef * d * (1.0 + 0.05 * u * u)
                if hi < h:
                    h = hi

    for i in range(L.shape[0]):
        if L[i, 2] == 0.0:
            continue
        a = L[i, 1]
        z_lo = L[i, 0] - L[i, 4] * a
        z_hi = L[i, 0] + L[i, 4] * a
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
            if z_lo < z_bp:
                z_bp = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_bp:
                z_bp = z_hi
            zeta = (z - L[i, 0]) / a
            hi = a * (1.0 + zeta * zeta) / ld
            if hi < h:
                h = hi

    for i in range(D.shape[0]):
        if D[i, 4] == 0.0 and D[i, 5] == 0.0:
            continue
        d = D[i, 2]
        K = D[i, 3]
        z_lo = D[i, 0] - K * d
        z_hi = D[i, 1] + K * d
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
            if z_lo < z_bp:
                z_bp = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_bp:
                z_bp = z_hi
            hi = df * d
            if hi < h:
                h = hi

    if not active:
        return True, z_next - z
    if h < 1e-6:
        h = 1e-6
    if z + h > z_bp:
        h = z_bp - z
    return False, h


@nb.njit(cache=True, fastmath=True)
def _trace_dE_smooth(L, phi0, steps, D, x, y, xp, yp, dE_arr, z_start, z_end, ef, ld, df, hmax):
    K = x.shape[0]
    x2 = np.empty(K); y2 = np.empty(K); xp2 = np.empty(K); yp2 = np.empty(K)
    x3 = np.empty(K); y3 = np.empty(K); xp3 = np.empty(K); yp3 = np.empty(K)
    x4 = np.empty(K); y4 = np.empty(K); xp4 = np.empty(K); yp4 = np.empty(K)
    a1x = np.empty(K); a1y = np.empty(K); a2x = np.empty(K); a2y = np.empty(K)
    a3x = np.empty(K); a3y = np.empty(K); a4x = np.empty(K); a4y = np.empty(K)
    z = z_start
    while z < z_end - 1e-13:
        is_drift, h = _next_smooth_step_dE(z, z_end, L, steps, D, ef, ld, df, hmax)
        if is_drift:
            for k in range(K):
                x[k] += xp[k] * h
                y[k] += yp[k] * h
            z += h
            continue
        hh = 0.5 * h
        za_e = z + 1e-11 * h
        zh = z + hh
        ze_e = z + h - 1e-11 * h
        U0, U1, U2, U3, U4 = eu._axial_U_full(za_e, phi0, steps)
        B0, B1, B2, B3 = eu._axial_B_full(za_e, L)
        by_d, bx_d = eu._dipole_B(za_e, D)
        eu._eval_accels_bundle_dE(K, x, y, xp, yp, dE_arr, U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a1x, a1y)
        U0, U1, U2, U3, U4 = eu._axial_U_full(zh, phi0, steps)
        B0, B1, B2, B3 = eu._axial_B_full(zh, L)
        by_d, bx_d = eu._dipole_B(zh, D)
        for k in range(K):
            x2[k] = x[k] + hh * xp[k]; y2[k] = y[k] + hh * yp[k]
            xp2[k] = xp[k] + hh * a1x[k]; yp2[k] = yp[k] + hh * a1y[k]
        eu._eval_accels_bundle_dE(K, x2, y2, xp2, yp2, dE_arr, U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a2x, a2y)
        for k in range(K):
            x3[k] = x[k] + hh * xp2[k]; y3[k] = y[k] + hh * yp2[k]
            xp3[k] = xp[k] + hh * a2x[k]; yp3[k] = yp[k] + hh * a2y[k]
        eu._eval_accels_bundle_dE(K, x3, y3, xp3, yp3, dE_arr, U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a3x, a3y)
        U0, U1, U2, U3, U4 = eu._axial_U_full(ze_e, phi0, steps)
        B0, B1, B2, B3 = eu._axial_B_full(ze_e, L)
        by_d, bx_d = eu._dipole_B(ze_e, D)
        for k in range(K):
            x4[k] = x[k] + h * xp3[k]; y4[k] = y[k] + h * yp3[k]
            xp4[k] = xp[k] + h * a3x[k]; yp4[k] = yp[k] + h * a3y[k]
        eu._eval_accels_bundle_dE(K, x4, y4, xp4, yp4, dE_arr, U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a4x, a4y)
        h6 = h / 6.0
        for k in range(K):
            x[k] += h6 * (xp[k] + 2.0 * xp2[k] + 2.0 * xp3[k] + xp4[k])
            y[k] += h6 * (yp[k] + 2.0 * yp2[k] + 2.0 * yp3[k] + yp4[k])
            xp[k] += h6 * (a1x[k] + 2.0 * a2x[k] + 2.0 * a3x[k] + a4x[k])
            yp[k] += h6 * (a1y[k] + 2.0 * a2y[k] + 2.0 * a3y[k] + a4y[k])
        z += h


@nb.njit(cache=True, fastmath=True, inline="always")
def _next_smooth_step_mag(z, z_end, L, D, ld, df, hmax):
    h = hmax
    active = False
    z_next = z_end
    z_bp = z_end
    for i in range(L.shape[0]):
        if L[i, 2] == 0.0:
            continue
        a = L[i, 1]
        z_lo = L[i, 0] - L[i, 4] * a
        z_hi = L[i, 0] + L[i, 4] * a
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
            if z_lo < z_bp:
                z_bp = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_bp:
                z_bp = z_hi
            zeta = (z - L[i, 0]) / a
            hi = a * (1.0 + zeta * zeta) / ld
            if hi < h:
                h = hi
    for i in range(D.shape[0]):
        if D[i, 4] == 0.0 and D[i, 5] == 0.0:
            continue
        d = D[i, 2]
        K = D[i, 3]
        z_lo = D[i, 0] - K * d
        z_hi = D[i, 1] + K * d
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
            if z_lo < z_bp:
                z_bp = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_bp:
                z_bp = z_hi
            hi = df * d
            if hi < h:
                h = hi
    if not active:
        return True, z_next - z
    if h < 1e-6:
        h = 1e-6
    if z + h > z_bp:
        h = z_bp - z
    return False, h


@nb.njit(cache=True, fastmath=True)
def _trace_mag_smooth(L, D, x, y, xp, yp, z_start, z_end, cm0, ld, df, hmax):
    K = x.shape[0]
    x2 = np.empty(K); y2 = np.empty(K); xp2 = np.empty(K); yp2 = np.empty(K)
    x3 = np.empty(K); y3 = np.empty(K); xp3 = np.empty(K); yp3 = np.empty(K)
    x4 = np.empty(K); y4 = np.empty(K); xp4 = np.empty(K); yp4 = np.empty(K)
    a1x = np.empty(K); a1y = np.empty(K); a2x = np.empty(K); a2y = np.empty(K)
    a3x = np.empty(K); a3y = np.empty(K); a4x = np.empty(K); a4y = np.empty(K)
    z = z_start
    while z < z_end - 1e-13:
        is_drift, h = _next_smooth_step_mag(z, z_end, L, D, ld, df, hmax)
        if is_drift:
            for k in range(K):
                x[k] += xp[k] * h
                y[k] += yp[k] * h
            z += h
            continue
        hh = 0.5 * h
        za_e = z + 1e-11 * h
        zh = z + hh
        ze_e = z + h - 1e-11 * h
        B0, B1, B2, B3 = eu._axial_B_full(za_e, L)
        by_d, bx_d = eu._dipole_B(za_e, D)
        ns._eval_mag_accels(K, x, y, xp, yp, cm0, B0, B1, B2, B3, by_d, bx_d, a1x, a1y)
        B0, B1, B2, B3 = eu._axial_B_full(zh, L)
        by_d, bx_d = eu._dipole_B(zh, D)
        for k in range(K):
            x2[k] = x[k] + hh * xp[k]; y2[k] = y[k] + hh * yp[k]
            xp2[k] = xp[k] + hh * a1x[k]; yp2[k] = yp[k] + hh * a1y[k]
        ns._eval_mag_accels(K, x2, y2, xp2, yp2, cm0, B0, B1, B2, B3, by_d, bx_d, a2x, a2y)
        for k in range(K):
            x3[k] = x[k] + hh * xp2[k]; y3[k] = y[k] + hh * yp2[k]
            xp3[k] = xp[k] + hh * a2x[k]; yp3[k] = yp[k] + hh * a2y[k]
        ns._eval_mag_accels(K, x3, y3, xp3, yp3, cm0, B0, B1, B2, B3, by_d, bx_d, a3x, a3y)
        B0, B1, B2, B3 = eu._axial_B_full(ze_e, L)
        by_d, bx_d = eu._dipole_B(ze_e, D)
        for k in range(K):
            x4[k] = x[k] + h * xp3[k]; y4[k] = y[k] + h * yp3[k]
            xp4[k] = xp[k] + h * a3x[k]; yp4[k] = yp[k] + h * a3y[k]
        ns._eval_mag_accels(K, x4, y4, xp4, yp4, cm0, B0, B1, B2, B3, by_d, bx_d, a4x, a4y)
        h6 = h / 6.0
        for k in range(K):
            x[k] += h6 * (xp[k] + 2.0 * xp2[k] + 2.0 * xp3[k] + xp4[k])
            y[k] += h6 * (yp[k] + 2.0 * yp2[k] + 2.0 * yp3[k] + yp4[k])
            xp[k] += h6 * (a1x[k] + 2.0 * a2x[k] + 2.0 * a3x[k] + a4x[k])
            yp[k] += h6 * (a1y[k] + 2.0 * a2y[k] + 2.0 * a3y[k] + a4y[k])
        z += h


@nb.njit(cache=True, fastmath=True)
def _gun_spot_smooth_one(L, D, z_ap, dE, rap, sig_s, sig_E, de_proj, phi0, steps,
                         ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out_mom):
    ex = 1e-10
    et = 1e-8
    px = np.zeros(9); py = np.zeros(9); pxp = np.zeros(9); pyp = np.zeros(9)
    dE0 = np.zeros(9)
    px[1] = ex * ra_cut;  pxp[1] = ex * rap_cut
    px[2] = -ex * ra_cut; pxp[2] = -ex * rap_cut
    py[3] = ex * ra_cut;  pyp[3] = ex * rap_cut
    py[4] = -ex * ra_cut; pyp[4] = -ex * rap_cut
    px[5] = et * rb_cut;  pxp[5] = et * rbp_cut
    px[6] = -et * rb_cut; pxp[6] = -et * rbp_cut
    py[7] = et * rb_cut;  pyp[7] = et * rbp_cut
    py[8] = -et * rb_cut; pyp[8] = -et * rbp_cut

    _trace_dE_smooth(L, phi0, steps, D, px, py, pxp, pyp, dE0, eu.Z_CUT, z_ap, ef, ld, df, hmax)

    refx = px[0]; refy = py[0]
    m00 = (px[1] - px[2]) / (2.0 * ex); m10 = (py[1] - py[2]) / (2.0 * ex)
    m01 = (px[3] - px[4]) / (2.0 * ex); m11 = (py[3] - py[4]) / (2.0 * ex)
    m02 = (px[5] - px[6]) / (2.0 * et); m12 = (py[5] - py[6]) / (2.0 * et)
    m03 = (px[7] - px[8]) / (2.0 * et); m13 = (py[7] - py[8]) / (2.0 * et)

    idet = 1.0 / (m02 * m13 - m03 * m12)
    i00 = m13 * idet; i01 = -m03 * idet; i10 = -m12 * idet; i11 = m02 * idet

    rx0 = np.zeros(13); ry0 = np.zeros(13); rxp0 = np.zeros(13); ryp0 = np.zeros(13)
    for k in range(9):
        bx = eu._DISC9_U[k, 0] * rap - refx
        by = eu._DISC9_U[k, 1] * rap - refy
        rxp0[k] = i00 * bx + i01 * by
        ryp0[k] = i10 * bx + i11 * by

    s_pts_x = np.array([sig_s, -sig_s, 0.0, 0.0])
    s_pts_y = np.array([0.0, 0.0, sig_s, -sig_s])
    for m in range(4):
        sx = s_pts_x[m]; sy = s_pts_y[m]
        bx = -refx - (m00 * sx + m01 * sy)
        by = -refy - (m10 * sx + m11 * sy)
        rx0[9 + m] = sx; ry0[9 + m] = sy
        rxp0[9 + m] = i00 * bx + i01 * by
        ryp0[9 + m] = i10 * bx + i11 * by

    if de_proj > 0.0:
        bx2 = np.empty(26); by2 = np.empty(26); bxp2 = np.empty(26); byp2 = np.empty(26); bdE2 = np.empty(26)
        for k in range(13):
            bx2[k] = rx0[k]; by2[k] = ry0[k]; bxp2[k] = rxp0[k]; byp2[k] = ryp0[k]; bdE2[k] = +de_proj
            bx2[13 + k] = rx0[k]; by2[13 + k] = ry0[k]; bxp2[13 + k] = rxp0[k]; byp2[13 + k] = ryp0[k]; bdE2[13 + k] = -de_proj
        _trace_dE_smooth(L, phi0, steps, D, bx2, by2, bxp2, byp2, bdE2, 0.0, eu.Z_SPEC, ef, ld, df, hmax)

        rx = np.empty(15); ry = np.empty(15); rxp = np.empty(15); ryp = np.empty(15); rdE = np.empty(15)
        fac_dE = dE / (2.0 * de_proj)
        for k in range(13):
            rx[k] = 0.5 * (bx2[k] + bx2[13 + k]) + fac_dE * (bx2[k] - bx2[13 + k])
            ry[k] = 0.5 * (by2[k] + by2[13 + k]) + fac_dE * (by2[k] - by2[13 + k])
            rxp[k] = 0.5 * (bxp2[k] + bxp2[13 + k]) + fac_dE * (bxp2[k] - bxp2[13 + k])
            ryp[k] = 0.5 * (byp2[k] + byp2[13 + k]) + fac_dE * (byp2[k] - byp2[13 + k])
            rdE[k] = dE

        fac_s = sig_E / (2.0 * de_proj)
        rx[13] = rx[0] + fac_s * (bx2[0] - bx2[13]); ry[13] = ry[0] + fac_s * (by2[0] - by2[13])
        rxp[13] = rxp[0] + fac_s * (bxp2[0] - bxp2[13]); ryp[13] = ryp[0] + fac_s * (byp2[0] - byp2[13])
        rdE[13] = dE + sig_E

        rx[14] = rx[0] - fac_s * (bx2[0] - bx2[13]); ry[14] = ry[0] - fac_s * (by2[0] - by2[13])
        rxp[14] = rxp[0] - fac_s * (bxp2[0] - bxp2[13]); ryp[14] = ryp[0] - fac_s * (byp2[0] - byp2[13])
        rdE[14] = dE - sig_E

        _trace_dE_smooth(L, phi0, steps, D, rx, ry, rxp, ryp, rdE, eu.Z_SPEC, eu.Z_CAM, ef, ld, df, hmax)
    else:
        rx = np.empty(15); ry = np.empty(15); rxp = np.empty(15); ryp = np.empty(15); rdE = np.empty(15)
        for k in range(13):
            rx[k] = rx0[k]; ry[k] = ry0[k]; rxp[k] = rxp0[k]; ryp[k] = ryp0[k]; rdE[k] = dE
        rx[13] = rx0[0]; ry[13] = ry0[0]; rxp[13] = rxp0[0]; ryp[13] = ryp0[0]; rdE[13] = dE + sig_E
        rx[14] = rx0[0]; ry[14] = ry0[0]; rxp[14] = rxp0[0]; ryp[14] = ryp0[0]; rdE[14] = dE - sig_E
        _trace_dE_smooth(L, phi0, steps, D, rx, ry, rxp, ryp, rdE, 0.0, eu.Z_CAM, ef, ld, df, hmax)

    mux = 0.0; muy = 0.0
    for k in range(9):
        w = eu._DISC9_W[k]
        mux += w * rx[k]; muy += w * ry[k]
    var_u = 0.0
    for k in range(9):
        w = eu._DISC9_W[k]
        dx = rx[k] - mux; dy = ry[k] - muy
        var_u += w * (dx * dx + dy * dy)
    dmu_sx = 0.5 * (rx[9] + rx[10] + rx[11] + rx[12] - 4.0 * rx[0])
    dmu_sy = 0.5 * (ry[9] + ry[10] + ry[11] + ry[12] - 4.0 * ry[0])
    ds1x = 0.5 * (rx[9] - rx[10]); ds1y = 0.5 * (ry[9] - ry[10])
    ds2x = 0.5 * (rx[11] - rx[12]); ds2y = 0.5 * (ry[11] - ry[12])
    var_s = ds1x * ds1x + ds1y * ds1y + ds2x * ds2x + ds2y * ds2y
    dex = 0.5 * (rx[13] - rx[14]); dey = 0.5 * (ry[13] - ry[14])
    var_e = dex * dex + dey * dey

    out_mom[0] = mux + dmu_sx
    out_mom[1] = muy + dmu_sy
    out_mom[2] = 0.5 * math.log(max(2.0 * (var_u + var_s + var_e), 1e-40))


@nb.njit(cache=True, parallel=True, fastmath=True)
def _gun_spot_smooth_batch_nb(Ls, Ds, z_aps, dEs, rap, sig_s, sig_E, de_proj, phi0, steps,
                              ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax):
    n = Ls.shape[0]
    out = np.empty((n, 3))
    for i in nb.prange(n):
        _gun_spot_smooth_one(Ls[i], Ds[i], z_aps[i], dEs[i], rap, sig_s, sig_E, de_proj, phi0, steps,
                             ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out[i])
    return out


@nb.njit(cache=True, fastmath=True)
def _bragg_smooth_one(L, D, z_ap, dE, rap, finite_cone, phi0, steps,
                      ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out_arm):
    phi = eu.PHI_FINAL + dE
    cm0 = eu.ETA / math.sqrt(phi * (1.0 + eu.EPS * phi))
    th = ns.bragg_angle(dE)
    if not finite_cone:
        rx = np.zeros(2); ry = np.zeros(2)
        rxp = np.array([0.0, th]); ryp = np.zeros(2)
        _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
        ax0 = rx[1] - rx[0]; ay0 = ry[1] - ry[0]
        ang = math.atan2(ay0, ax0)
        ang4 = math.atan2(math.sin(4.0 * ang), math.cos(4.0 * ang)) * 0.25
        Lmag = math.hypot(ax0, ay0)
        out_arm[0] = Lmag * math.cos(ang4)
        out_arm[1] = Lmag * math.sin(ang4)
        return
    Ku = 5
    M0c, ra_a, rb_a, cs_a, sn_a = ns._paraxial_source_to_zconst_and_ap(
        L, z_ap, eu.CM_NOM, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
    )
    inv_rb = 1.0 / rb_a
    sx = np.empty(Ku); sy = np.empty(Ku); sxp = np.empty(Ku); syp = np.empty(Ku)
    for u in range(Ku):
        ux = ns._DISC5_U[u, 0] * rap
        uy = ns._DISC5_U[u, 1] * rap
        tx = inv_rb * (cs_a * ux + sn_a * uy)
        ty = inv_rb * (-sn_a * ux + cs_a * uy)
        sx[u] = M0c[0, 2] * tx + M0c[0, 3] * ty
        sy[u] = M0c[1, 2] * tx + M0c[1, 3] * ty
        sxp[u] = M0c[2, 2] * tx + M0c[2, 3] * ty
        syp[u] = M0c[3, 2] * tx + M0c[3, 3] * ty
    _trace_mag_smooth(L, D, sx, sy, sxp, syp, eu.Z_CONST, eu.Z_SPEC, cm0, ld, df, hmax)
    Ktot = 5 * Ku
    bx = np.empty(Ktot); by = np.empty(Ktot); bxp = np.empty(Ktot); byp = np.empty(Ktot)
    kdx = np.array([0.0, th, -th, 0.0, 0.0])
    kdy = np.array([0.0, 0.0, 0.0, th, -th])
    for o in range(5):
        for u in range(Ku):
            idx = o * Ku + u
            bx[idx] = sx[u]; by[idx] = sy[u]
            bxp[idx] = sxp[u] + kdx[o]; byp[idx] = syp[u] + kdy[o]
    _trace_mag_smooth(L, D, bx, by, bxp, byp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
    lobes = np.empty((5, 2))
    for o in range(5):
        cx = 0.0; cy = 0.0
        for u in range(Ku):
            w = ns._DISC5_W[u]
            idx = o * Ku + u
            cx += w * bx[idx]; cy += w * by[idx]
        lobes[o, 0] = cx; lobes[o, 1] = cy
    Lsum = 0.0; pr = 0.0; pi = 0.0
    for o in range(1, 5):
        ax = lobes[o, 0] - lobes[0, 0]; ay = lobes[o, 1] - lobes[0, 1]
        lm = math.hypot(ax, ay)
        Lsum += lm
        if lm > 1e-20:
            ux = ax / lm; uy = ay / lm
            u2r = ux * ux - uy * uy; u2i = 2.0 * ux * uy
            pr += u2r * u2r - u2i * u2i
            pi += 2.0 * u2r * u2i
    Lmean = 0.25 * Lsum
    phase = 0.25 * math.atan2(pi, pr)
    out_arm[0] = Lmean * math.cos(phase)
    out_arm[1] = Lmean * math.sin(phase)


@nb.njit(cache=True, parallel=True, fastmath=True)
def _bragg_smooth_batch_nb(Ls, Ds, z_aps, dEs, rap, finite_cone, phi0, steps,
                           ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    n = Ls.shape[0]
    arms = np.empty((n, 2))
    for i in nb.prange(n):
        _bragg_smooth_one(Ls[i], Ds[i], z_aps[i], dEs[i], rap, finite_cone, phi0, steps,
                          ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, arms[i])
    return arms


def bragg_smooth_from_spec(spec, X, settings, default_lens=1.0, finite_cone=True, ld=42.0, df=0.22, hmax=5e-3):
    """Deduplicated smooth breakpoint-clamped Bragg 5-spot arm prediction (N, S) complex."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N = X.shape[0]
    L_list, D_list, ap_list, dE_list, inv_list = [], [], [], [], []
    offset = 0
    for st in settings:
        live = ns._live_cols(spec, st, default_lens=default_lens)
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64)
            inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, dEs = eu.encode_LD_batch(spec, X[ix], [st], default_lens=default_lens)
        L_list.append(Ls); D_list.append(Ds); ap_list.append(aps); dE_list.append(dEs)
        inv_list.append(offset + inv)
        offset += len(ix)
    arms = _bragg_smooth_batch_nb(
        np.concatenate(L_list, axis=0),
        np.concatenate(D_list, axis=0),
        np.concatenate(ap_list, axis=0),
        np.concatenate(dE_list, axis=0),
        eu.RAP_NOM, bool(finite_cone), eu.PHI0, eu.STEPS,
        eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), float(df), float(hmax),
    )
    raw = arms[:, 0] + 1j * arms[:, 1]
    return raw[np.stack(inv_list, axis=1)]


_G5 = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
_U25 = np.ascontiguousarray([(u, v) for u in _G5 for v in _G5], dtype=np.float64)
_MONO5 = np.ascontiguousarray(
    [(m, n) for d in range(6) for m in range(d + 1) for n in [d - m]], dtype=np.int64
)
_V25 = np.column_stack([(_U25[:, 0] ** m) * (_U25[:, 1] ** n) for m, n in _MONO5])
_PINV5 = np.ascontiguousarray(np.linalg.pinv(_V25))  # (21, 25)
_NODE4 = np.ascontiguousarray(
    np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]], dtype=np.float64)
    * (l1.P * (1.0 - l1.BAR) / (2.0 * math.sqrt(3.0)))
)


@nb.njit(cache=True, fastmath=True, inline="always")
def _eval_poly5_xy(u, v, cf_xy, mono):
    xp = np.ones(6)
    yp = np.ones(6)
    for i in range(1, 6):
        xp[i] = xp[i - 1] * u
        yp[i] = yp[i - 1] * v
    x = 0.0
    y = 0.0
    a = 0.0
    b = 0.0
    c = 0.0
    d = 0.0
    for j in range(21):
        m = mono[j, 0]
        n = mono[j, 1]
        base = xp[m] * yp[n]
        du = m * xp[m - 1] * yp[n] if m > 0 else 0.0
        dv = n * xp[m] * yp[n - 1] if n > 0 else 0.0
        cx = cf_xy[j, 0]
        cy = cf_xy[j, 1]
        x += cx * base
        y += cy * base
        a += cx * du
        b += cx * dv
        c += cy * du
        d += cy * dv
    return x, y, a, b, c, d


@nb.njit(cache=True, fastmath=True, inline="always")
def _eval_poly5_tp(u, v, cf_tp, mono):
    xp = np.ones(6)
    yp = np.ones(6)
    for i in range(1, 6):
        xp[i] = xp[i - 1] * u
        yp[i] = yp[i - 1] * v
    tx = 0.0
    ty = 0.0
    for j in range(21):
        base = xp[mono[j, 0]] * yp[mono[j, 1]]
        tx += cf_tp[j, 0] * base
        ty += cf_tp[j, 1] * base
    return tx, ty


@nb.njit(cache=True, fastmath=True)
def _illum_poly5_one(L, D, z_ap, rap, u25, pinv5, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    cm0 = eu.CM_NOM
    M0c, ra_a, rb_a, cs_a, sn_a = ns._paraxial_source_to_zconst_and_ap(
        L, z_ap, cm0, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
    )
    inv_rb = 1.0 / rb_a
    sx = np.empty(25)
    sy = np.empty(25)
    sxp = np.empty(25)
    syp = np.empty(25)
    for k in range(25):
        ux = u25[k, 0] * rap
        uy = u25[k, 1] * rap
        tx = inv_rb * (cs_a * ux + sn_a * uy)
        ty = inv_rb * (-sn_a * ux + cs_a * uy)
        sx[k] = M0c[0, 2] * tx + M0c[0, 3] * ty
        sy[k] = M0c[1, 2] * tx + M0c[1, 3] * ty
        sxp[k] = M0c[2, 2] * tx + M0c[2, 3] * ty
        syp[k] = M0c[3, 2] * tx + M0c[3, 3] * ty

    _trace_mag_smooth(L, D, sx, sy, sxp, syp, eu.Z_CONST, eu.Z_SPEC, cm0, ld, df, hmax)

    cf_xy = np.zeros((21, 2))
    cf_tp = np.zeros((21, 2))
    for j in range(21):
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        for k in range(25):
            w = pinv5[j, k]
            s0 += w * sx[k]
            s1 += w * sy[k]
            s2 += w * sxp[k]
            s3 += w * syp[k]
        cf_xy[j, 0] = s0
        cf_xy[j, 1] = s1
        cf_tp[j, 0] = s2
        cf_tp[j, 1] = s3
    return cf_xy, cf_tp


@nb.njit(cache=True, fastmath=True)
def _invert_poly5_batch(xs, cf_xy, mono5):
    K = xs.shape[0]
    U_out = np.empty((K, 2))
    x0 = cf_xy[0, 0]
    y0 = cf_xy[0, 1]
    _, _, a0, b0, c0, d0 = _eval_poly5_xy(0.0, 0.0, cf_xy, mono5)
    det0 = a0 * d0 - b0 * c0
    if abs(det0) < 1e-30:
        U_out[:] = 1e9
        return U_out
    idet0 = 1.0 / det0
    for k in range(K):
        xq = xs[k, 0]
        yq = xs[k, 1]
        dx0 = xq - x0
        dy0 = yq - y0
        u = (d0 * dx0 - b0 * dy0) * idet0
        v = (-c0 * dx0 + a0 * dy0) * idet0
        if u * u + v * v > 16.0:
            U_out[k, 0] = u
            U_out[k, 1] = v
            continue
        for it in range(6):
            px_e, py_e, a, b, c, d = _eval_poly5_xy(u, v, cf_xy, mono5)
            det = a * d - b * c
            if abs(det) < 1e-30:
                u = 1e9
                v = 1e9
                break
            ex = px_e - xq
            ey = py_e - yq
            u -= (d * ex - b * ey) / det
            v -= (-c * ex + a * ey) / det
            if ex * ex + ey * ey < 1e-26:
                break
        U_out[k, 0] = u
        U_out[k, 1] = v
    return U_out


@nb.njit(cache=True, fastmath=True)
def _cells_one(L, D, z_ap, pts, npt, rap, u25, pinv5, mono5, node4,
               phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out):
    cm0 = eu.CM_NOM
    cf_xy, cf_tp = _illum_poly5_one(
        L, D, z_ap, rap, u25, pinv5, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax
    )
    x0 = cf_xy[0, 0]
    y0 = cf_xy[0, 1]
    _, _, a0, b0, c0, d0 = _eval_poly5_xy(0.0, 0.0, cf_xy, mono5)
    det0 = a0 * d0 - b0 * c0
    idet0 = 1.0 / det0 if abs(det0) > 1e-30 else 0.0

    K4 = 4 * npt
    rx = np.empty(K4)
    ry = np.empty(K4)
    rxp = np.empty(K4)
    ryp = np.empty(K4)
    ws = np.empty(K4)
    for k in range(npt):
        for q in range(4):
            idx = 4 * k + q
            xq = pts[k, 0] + node4[q, 0]
            yq = pts[k, 1] + node4[q, 1]
            dx0 = xq - x0
            dy0 = yq - y0
            u = (d0 * dx0 - b0 * dy0) * idet0
            v = (-c0 * dx0 + a0 * dy0) * idet0
            if u > 2.0: u = 2.0
            elif u < -2.0: u = -2.0
            if v > 2.0: v = 2.0
            elif v < -2.0: v = -2.0
            det = det0 if abs(det0) > 1e-30 else 1.0
            for it in range(5):
                px_e, py_e, a, b, c, d = _eval_poly5_xy(u, v, cf_xy, mono5)
                det_it = a * d - b * c
                if abs(det_it) > 1e-30:
                    det = det_it
                    if it < 4:
                        ex = px_e - xq
                        ey = py_e - yq
                        du = (d * ex - b * ey) / det_it
                        dv = (-c * ex + a * ey) / det_it
                        step = math.hypot(du, dv)
                        if step > 0.4:
                            sc = 0.4 / step
                            du *= sc; dv *= sc
                        u -= du; v -= dv
                        if u > 2.2: u = 2.2
                        elif u < -2.2: u = -2.2
                        if v > 2.2: v = 2.2
                        elif v < -2.2: v = -2.2
            tx, ty = _eval_poly5_tp(u, v, cf_tp, mono5)
            rx[idx] = xq
            ry[idx] = yq
            rxp[idx] = tx
            ryp[idx] = ty
            ws[idx] = 1.0 / max(abs(det), 1e-30)

    _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)

    for k in range(npt):
        wsum = 0.0
        cx = 0.0
        cy = 0.0
        for q in range(4):
            idx = 4 * k + q
            w = ws[idx]
            wsum += w
            cx += w * rx[idx]
            cy += w * ry[idx]
        out[k, 0] = cx / wsum
        out[k, 1] = cy / wsum


@nb.njit(cache=True, parallel=True, fastmath=True)
def _cells_batch_nb(Ls, Ds, z_aps, pts_arr, npts, rap, u25, pinv5, mono5, node4,
                    phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    N = Ls.shape[0]
    Kmax = pts_arr.shape[1]
    out = np.zeros((N, Kmax, 2))
    for i in nb.prange(N):
        if npts[i] > 0:
            _cells_one(
                Ls[i], Ds[i], z_aps[i], pts_arr[i], npts[i], rap, u25, pinv5, mono5, node4,
                phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out[i],
            )
    return out


@nb.njit(cache=True, fastmath=True)
def _point_rays_one(L, D, z_ap, pts, npt, rap, u25, pinv5, mono5,
                    phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out):
    """Fast single-point (not 4-node) RK4 specimen->camera map for candidate evaluation & local Jacobian."""
    cm0 = eu.CM_NOM
    cf_xy, cf_tp = _illum_poly5_one(
        L, D, z_ap, rap, u25, pinv5, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax
    )
    x0 = cf_xy[0, 0]
    y0 = cf_xy[0, 1]
    _, _, a0, b0, c0, d0 = _eval_poly5_xy(0.0, 0.0, cf_xy, mono5)
    det0 = a0 * d0 - b0 * c0
    idet0 = 1.0 / det0 if abs(det0) > 1e-30 else 0.0
    rx = np.empty(npt)
    ry = np.empty(npt)
    rxp = np.empty(npt)
    ryp = np.empty(npt)
    for k in range(npt):
        xq = pts[k, 0]
        yq = pts[k, 1]
        dx0 = xq - x0
        dy0 = yq - y0
        u = (d0 * dx0 - b0 * dy0) * idet0
        v = (-c0 * dx0 + a0 * dy0) * idet0
        if u > 2.0: u = 2.0
        elif u < -2.0: u = -2.0
        if v > 2.0: v = 2.0
        elif v < -2.0: v = -2.0
        for it in range(5):
            px_e, py_e, a, b, c, d = _eval_poly5_xy(u, v, cf_xy, mono5)
            det = a * d - b * c
            if it < 4 and abs(det) > 1e-30:
                ex = px_e - xq
                ey = py_e - yq
                du = (d * ex - b * ey) / det
                dv = (-c * ex + a * ey) / det
                step = math.hypot(du, dv)
                if step > 0.4:
                    sc = 0.4 / step
                    du *= sc; dv *= sc
                u -= du; v -= dv
                if u > 2.2: u = 2.2
                elif u < -2.2: u = -2.2
                if v > 2.2: v = 2.2
                elif v < -2.2: v = -2.2
        tx, ty = _eval_poly5_tp(u, v, cf_tp, mono5)
        rx[k] = xq
        ry[k] = yq
        rxp[k] = tx
        ryp[k] = ty
    _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
    for k in range(npt):
        out[k, 0] = rx[k]
        out[k, 1] = ry[k]


def grating_cells_from_spec(spec, X, settings, pts_list, default_lens=1.0, ld=36.0, df=0.25, hmax=4e-3):
    """Deduplicated exact Numba RK4 grating cell centroid prediction.
    Returns list of S arrays, each of shape (len(X), len(pts_list[s]), 2)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N, S = X.shape[0], len(settings)
    Kmax = max(len(p) for p in pts_list)
    L_list, D_list, ap_list, pts_jobs, npts_jobs, inv_list = [], [], [], [], [], []
    offset = 0
    for st, pts in zip(settings, pts_list):
        live = ns._live_cols(spec, st, default_lens=default_lens)
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64)
            inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, _ = eu.encode_LD_batch(spec, X[ix], [st], default_lens=default_lens)
        M = len(ix)
        p_pad = np.zeros((M, Kmax, 2), dtype=np.float64)
        p_pad[:, : len(pts), :] = np.asarray(pts, dtype=np.float64)[None, :, :]
        L_list.append(Ls)
        D_list.append(Ds)
        ap_list.append(aps)
        pts_jobs.append(p_pad)
        npts_jobs.append(np.full(M, len(pts), dtype=np.int64))
        inv_list.append(offset + inv)
        offset += M

    raw = _cells_batch_nb(
        np.concatenate(L_list, axis=0),
        np.concatenate(D_list, axis=0),
        np.concatenate(ap_list, axis=0),
        np.concatenate(pts_jobs, axis=0),
        np.concatenate(npts_jobs, axis=0),
        eu.RAP_NOM, _U25, _PINV5, _MONO5, _NODE4,
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), float(df), float(hmax),
    )
    return [raw[inv_list[s], : len(pts_list[s]), :] for s in range(S)]


def _predict_points_rk4(spec, x_vec, st, pts, ld=36.0, df=0.25, hmax=4e-3):
    L, D, apz, _ = eu.encode_LD_batch(spec, np.asarray(x_vec, float)[None], [st], default_lens=1.0)
    pts_a = np.ascontiguousarray(pts, dtype=np.float64)
    out = np.empty((len(pts_a), 2), dtype=np.float64)
    _point_rays_one(
        L[0], D[0], float(apz[0]), pts_a, len(pts_a), eu.RAP_NOM, _U25, _PINV5, _MONO5,
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), float(df), float(hmax), out,
    )
    return out


def _illumination_disc_and_U(spec, x_vec, st, xs_pts):
    """Return disc center on specimen (2,) and normalized aperture coordinates U (K, 2) for xs_pts."""
    L, D, apz, _ = eu.encode_LD_batch(spec, np.asarray(x_vec, float)[None], [st], default_lens=1.0)
    cf_xy, _ = _illum_poly5_one(
        L[0], D[0], float(apz[0]), eu.RAP_NOM, _U25, _PINV5,
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        36.0, 0.25, 4e-3,
    )
    U = _invert_poly5_batch(np.ascontiguousarray(xs_pts, dtype=np.float64), cf_xy, _MONO5)
    return cf_xy[0].copy(), U


def make_l2_spec(col):
    hidden = col.hidden_parameters()
    nom = col.nominal()
    spec = []
    for name, keys in hidden.items():
        for key in keys:
            v = nom[name].get(key, 1.0 if key == "gain" else 0.0)
            spec.append((name, key, float(v), float(PROFILE.prior_sigma(key, nom[name])), 0.0))
    return spec


def _acquire_one(col, lens_cmd: dict, defl_cmd: dict, specimen: bool, exposure_s: float, binning: int):
    col.reset()
    for n, v in lens_cmd.items():
        col.set_lens(n, float(v))
    for n, xy in defl_cmd.items():
        col.set_deflector(n, float(xy[0]), float(xy[1]))
    col.set_specimen(bool(specimen))
    return camera_image_safe(col, exposure_s, binning, {"lens": lens_cmd, "deflector": defl_cmd})


def _full_lens(lens_partial: dict) -> dict:
    out = {n: 1.0 for n in fs.LENSES}
    out.update(lens_partial)
    return out


def _predict_paraxial_batch(spec, X: np.ndarray, settings: list[dict]):
    """Paraxial prediction using explicit full lens dicts (never inheriting l1.BASE_LENS c3=0.5!)."""
    X = np.atleast_2d(X)
    N, S = len(X), len(settings)
    full_sets = [{"lens": _full_lens(st.get("lens", {})), "deflector": st.get("deflector", {}), "down": []}
                 for st in settings]
    enc = l1.encode_batch(spec, X, full_sets)
    maps = np.empty((N * S, 42))
    fs._run_batch_nb(*enc, maps)
    ap = fs.D["apertures"]["c2_aperture"]
    z_ap = np.full(N * S, ap["z"])
    beam = cf._blank_features(
        enc[0], enc[1], enc[2], maps, z_ap, ap["diameter"] / 2.0, fs.D["source_size_fwhm"] / 2.3548
    ).reshape(N, S, 3)
    return enc, maps, beam


def gun_spot_from_spec(spec, X, settings, default_lens=1.0, px=None, half=None,
                       oracle_map_dE=True, ef=0.14, ld=38.0, df=0.22, hmax=5e-3):
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N, S = X.shape[0], len(settings)
    L_list, D_list, ap_list, dE_list, inv_list = [], [], [], [], []
    offset = 0
    for st in settings:
        live = ns._live_cols(spec, st, default_lens=default_lens)
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64)
            inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, dEs = eu.encode_LD_batch(spec, X[ix], [st], default_lens=default_lens)
        L_list.append(Ls)
        D_list.append(Ds)
        ap_list.append(aps)
        dE_list.append(dEs)
        inv_list.append(offset + inv)
        offset += len(ix)
    raw = _gun_spot_smooth_batch_nb(
        np.concatenate(L_list, axis=0),
        np.concatenate(D_list, axis=0),
        np.concatenate(ap_list, axis=0),
        np.concatenate(dE_list, axis=0),
        eu.RAP_NOM, eu.SIG_S_NOM, eu.SIG_E_NOM,
        eu.DE_GL_ORACLE if oracle_map_dE else 0.0,
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ef), float(ld), float(df), float(hmax),
    )
    out = raw[np.stack(inv_list, axis=1)]  # (N, S, 3)
    if half is not None:
        half_arr = np.broadcast_to(np.asarray(half, dtype=np.float64), (S,))
        for si in range(S):
            if half_arr[si] > 0.0:
                out[:, si, :] = ns.clipped_spot_moments(np.ascontiguousarray(out[:, si, :]), float(half_arr[si]))
    if px is not None:
        px_arr = np.broadcast_to(np.asarray(px, dtype=np.float64), (S,))
        for si in range(S):
            if px_arr[si] > 0.0:
                out[:, si, :] = ns.pixel_moments(np.ascontiguousarray(out[:, si, :]), float(px_arr[si]))
    return out


def stage1_settings() -> list[dict]:
    out = []

    for n in L2_LENSES:
        vals = (0.5, 1.0, 1.5, 1.9) if n == "mini_condenser" else (0.3, 0.65, 1.0, 1.35)
        for v in vals:
            out.append({"lens": _full_lens({**BASE_OFF, n: v}), "deflector": {}, "down": [],
                        "kind": "s1_axial", "isolated": True})

    for n in L2_DEFL:
        for ld in ({}, {"diffraction_lens": 0.5}):
            out.append({"lens": _full_lens({**BASE_OFF, **ld}), "deflector": {n: (6.0, 0.0)}, "down": [],
                        "kind": "s1_defl", "isolated": True})

    for n in L2_LENSES:
        if n == "c3_lens":
            continue
        amp = 0.5 if n == "objective_lens" else 4.0
        vals = (0.9, 1.75) if n == "mini_condenser" else (0.45, 0.8)
        for v in vals:
            out.append({"lens": _full_lens({**BASE_OFF, n: v}),
                        "deflector": {"beam_deflector_upper": (amp, 0.0)}, "down": [],
                        "kind": "s1_tilted", "isolated": True})

    for v in (0.0, 0.6, 1.2, 1.8):
        out.append({"lens": _full_lens({**C1_OFF, "c3_lens": v}),
                    "deflector": {"gun_deflector": (1.5, 0.0)}, "down": [],
                    "kind": "s1_gun_c3", "isolated": True})

    for c3v, mv in ((0.8, 1.4), (1.3, 1.75)):
        out.append({"lens": _full_lens({**BASE_OFF, "c3_lens": c3v, "mini_condenser": mv}),
                    "deflector": {"beam_deflector_upper": (4.0, 0.0)}, "down": [],
                    "kind": "s1_cross", "isolated": True})
    for c3v, mv in ((0.8, 1.5), (1.3, 1.85)):
        out.append({"lens": _full_lens({**C1_OFF, "c3_lens": c3v, "mini_condenser": mv}),
                    "deflector": {"gun_deflector": (1.5, 0.0)}, "down": [],
                    "kind": "s1_gun_cross", "isolated": True})
    return out


def collect_blank_rows(col, settings: list[dict], exposure_s: float = 3e-5, binning: int = 4) -> list[dict]:
    rows = []
    for st in settings:
        lcmd = _full_lens(st["lens"])
        dcmd = dict(st.get("deflector", {}))
        snap = _acquire_one(col, lcmd, dcmd, False, exposure_s, binning)
        if snap is None:
            continue
        frame = CameraFrame.from_snapshot(snap)
        def record_blank_rejection(error):
            _record_recovery("blank_moment", error, col=col, settings={"lens": lcmd, "deflector": dcmd},
                             fallback="blank omitted, current retained")

        stats = frame.blank(on_rejection=record_blank_rejection)
        obs = stats["blank"]
        px = frame.pixel_m
        rad_px = math.exp(obs[2]) / px if obs is not None else 0.0
        use_r = bool(st.get("use_radius", True)) and (rad_px >= 1.5)
        rows.append({
            "kind": st["kind"],
            "setting": {"lens": lcmd, "deflector": dcmd, "down": []},
            **stats,
            "use_radius": use_r,
            "isolated": st.get("isolated", True),
        })
    return rows


def select_bragg_settings(spec, x_est: np.ndarray, max_settings: int = 16) -> list[dict]:

    dn_pairs = [
        ("diffraction_lens", "intermediate_lens"),
        ("diffraction_lens", "projector_lens_1"),
        ("diffraction_lens", "projector_lens_2"),
        ("intermediate_lens", "projector_lens_1"),
        ("intermediate_lens", "projector_lens_2"),
        ("projector_lens_1", "projector_lens_2"),
    ]

    obj_groups = [
        ("obj+dl", [("objective_lens", v1, "diffraction_lens", v2)
                    for v1 in (0.35, 0.55, 0.75, 1.0, 1.25) for v2 in (0.4, 0.65, 0.9, 1.15, 1.4)]),
        ("obj+il", [("objective_lens", v1, "intermediate_lens", v2)
                    for v1 in (0.35, 0.55, 0.75, 1.0, 1.25) for v2 in (0.4, 0.65, 0.9, 1.15, 1.4)]),
        ("obj+p1", [("objective_lens", v1, "projector_lens_1", v2)
                    for v1 in (0.35, 0.55, 0.75, 1.0, 1.25) for v2 in (0.4, 0.65, 0.9, 1.15, 1.4)]),
        ("obj+p2", [("objective_lens", v1, "projector_lens_2", v2)
                    for v1 in (0.35, 0.55, 0.75, 1.0, 1.25) for v2 in (0.4, 0.65, 0.9, 1.15, 1.4)]),
        ("mini+obj+dl", [("mini_condenser", 1.0, "objective_lens", v1, "diffraction_lens", v2)
                         for v1 in (0.45, 0.75, 1.05, 1.3) for v2 in (0.5, 0.8, 1.1, 1.35)]),
        ("obj+dl+il", [("objective_lens", v1, "diffraction_lens", v2, "intermediate_lens", 0.7)
                       for v1 in (0.45, 0.75, 1.05, 1.3) for v2 in (0.45, 0.75, 1.05, 1.3)]),
    ]

    def _screen_pool(cand_lenses, nl_max=0.07):
        ss = [{"lens": _full_lens({**BASE_OFF, **ld}), "deflector": {}, "down": []} for ld in cand_lenses]
        _, maps, beam = _predict_paraxial_batch(spec, x_est[None], ss)
        tr_lin = bragg.angular_transfer(maps)
        good_idx = []
        for i in range(len(ss)):
            arm_px = abs(tr_lin[i]) / PX4
            rad_px = math.exp(beam[0, i, 2]) / PX4
            if 95.0 <= arm_px <= 365.0 and rad_px < 0.17 * arm_px and arm_px + 2.5 * rad_px < 445.0 and rad_px >= 1.2:
                good_idx.append((i, arm_px, rad_px))
        if not good_idx:
            return []
        ss_g = [ss[g[0]] for g in good_idx]
        tr_fin = ns.bragg_from_spec(spec, x_est[None], ss_g, finite_cone=True)[0]
        scored = []
        for k, (i, arm_px, rad_px) in enumerate(good_idx):
            arm_fin = abs(tr_fin[k]) / PX4
            nl_len = abs(abs(tr_fin[k]) - abs(tr_lin[i])) / max(abs(tr_lin[i]), 1e-12)
            nl_ang = abs(np.angle(np.exp(4j * (np.angle(tr_fin[k]) - np.angle(tr_lin[i])))) / 4.0)
            nl_rel = math.hypot(nl_len, nl_ang)
            if nl_rel > nl_max or not (95.0 <= arm_fin <= 365.0) or arm_fin + 2.5 * rad_px > 445.0:
                continue
            q = (arm_fin / max(rad_px, 3.0)) / (1.0 + 18.0 * nl_rel)
            scored.append((q, ss[i], cand_lenses[i]))
        scored.sort(key=lambda t: -t[0])
        return scored

    dn_prim, dn_sec = [], []
    for n1, n2 in dn_pairs:
        cands = [{n1: v1, n2: v2} for v1 in (0.3, 0.45, 0.6) for v2 in (0.45, 0.65, 0.85, 1.05, 1.25, 1.45)]
        sc = _screen_pool(cands, nl_max=0.065)
        if sc:
            dn_prim.append(sc[0])
            v0 = sc[0][2]
            for alt in sc[1:]:
                va = alt[2]
                if abs(v0[n2] - va[n2]) >= 0.35 or abs(v0[n1] - va[n1]) >= 0.25:
                    dn_sec.append(alt)
                    break

    obj_prim, obj_sec = [], []
    for label, tuples in obj_groups:
        cands = []
        for t in tuples:
            ld = {}
            for j in range(0, len(t), 2):
                ld[t[j]] = t[j + 1]
            cands.append(ld)
        sc = _screen_pool(cands, nl_max=0.11)
        if sc:
            obj_prim.append(sc[0])
            v0 = sc[0][2]
            for alt in sc[1:]:
                va = alt[2]
                if abs(v0.get("objective_lens", 0.0) - va.get("objective_lens", 0.0)) >= 0.35:
                    obj_sec.append(alt)
                    break

    dn_prim.sort(key=lambda t: -t[0])
    dn_sec.sort(key=lambda t: -t[0])
    obj_prim.sort(key=lambda t: -t[0])
    obj_sec.sort(key=lambda t: -t[0])

    n_dn = min(8, max_settings // 2)
    n_obj = max_settings - n_dn
    chosen_dn = (dn_prim + dn_sec)[:n_dn]
    chosen_obj = (obj_prim + obj_sec)[:n_obj]

    rem = max_settings - len(chosen_dn) - len(chosen_obj)
    if rem > 0:
        extra = (dn_prim + dn_sec)[len(chosen_dn):] + (obj_prim + obj_sec)[len(chosen_obj):]
        chosen_all = chosen_dn + chosen_obj + extra[:rem]
    else:
        chosen_all = chosen_dn + chosen_obj
    return [{**st, "kind": "bragg"} for _, st, _ in chosen_all]


def collect_bragg_rows(col, settings: list[dict], exposure_s: float = 2e-4, binning: int = 4) -> list[dict]:
    rows = []
    for st in settings:
        lcmd = _full_lens(st["lens"])
        snap = _acquire_one(col, lcmd, {}, True, exposure_s, binning)
        if snap is None:
            continue
        frame = CameraFrame.from_snapshot(snap)
        try:
            obs = frame.diffraction()
        except ValueError as error:
            _record_recovery("bragg_primary", error, col=col, settings={"lens": lcmd}, fallback="robust extraction")
            try:
                obs = frame.diffraction(afg.measure_bragg_robust)
            except ValueError as error:
                _record_recovery("bragg_robust", error, col=col, settings={"lens": lcmd}, fallback="row omitted")
                continue
        rows.append({
            "kind": "bragg",
            "setting": {"lens": lcmd, "deflector": {}, "down": []},
            "bragg": obs,
            "px": frame.pixel_m,
        })
    return rows


def select_stage2b_settings(spec, x_est: np.ndarray, H_cur: np.ndarray, total_count: int = 20) -> list[dict]:
    sig0 = np.array([s[3] for s in spec], float)
    npar = len(spec)
    pool = []

    def _add_candidate(zone, lcmd_full, dn, amp_lo, amp_hi, target_c_frac=0.34, max_r_px=62.0):
        st0 = {"lens": lcmd_full, "deflector": {}, "down": []}
        b0 = ns.spot_moments_from_spec(spec, x_est[None], [st0])[0, 0]
        r_px = math.exp(b0[2]) / PX4
        if not (2.5 <= r_px <= max_r_px):
            return
        probe_a = min(1.0, amp_hi)
        st1 = {"lens": lcmd_full, "deflector": {dn: (probe_a, 0.0)}, "down": []}
        b1 = ns.spot_moments_from_spec(spec, x_est[None], [st1])[0, 0]
        disp1 = float(np.hypot(b1[0], b1[1])) / probe_a
        if disp1 < 1e-5:
            return
        amp = min(amp_hi, max(amp_lo, (target_c_frac * HALF_CAM - r_px * PX4) / disp1))
        amp = round(float(amp), 3)
        st_f = {"lens": lcmd_full, "deflector": {dn: (amp, 0.0)}, "down": []}
        bf = ns.spot_moments_from_spec(spec, x_est[None], [st_f])[0, 0]
        cf_px = float(np.hypot(bf[0], bf[1])) / PX4
        rf_px = math.exp(bf[2]) / PX4
        if not (10.0 <= cf_px <= 350.0 and 2.5 <= rf_px <= max_r_px and cf_px + 1.8 * rf_px <= 440.0):
            return


        if dn == "gun_deflector":
            if not (10.0 <= cf_px <= 260.0 and 2.5 <= rf_px <= max_r_px and cf_px + 1.8 * rf_px <= 440.0):
                return
        else:
            _, _, b_lin = _predict_paraxial_batch(spec, x_est[None], [st_f])
            nl_px = float(np.hypot(*(bf[:2] - b_lin[0, 0, :2]))) / PX4
            if nl_px > 0.45 or nl_px > 0.015 * max(cf_px, 1.0):
                return
        pool.append({
            "lens": lcmd_full,
            "deflector": {dn: (amp, 0.0)},
            "down": [],
            "kind": f"s2b_{zone}",
            "zone": zone,
            "use_radius": False,
            "isolated": True,
        })


    gun_combos = [
        {"c3_lens": 0.6, "mini_condenser": 1.6},
        {"c3_lens": 1.2, "mini_condenser": 1.85},
        {"c3_lens": 1.5, "mini_condenser": 1.5},
        {"c3_lens": 0.0, "mini_condenser": 1.85, "diffraction_lens": 0.6},
        {"c3_lens": 0.0, "mini_condenser": 1.85, "projector_lens_2": 0.8},
        {"c3_lens": 0.8, "diffraction_lens": 0.6},
        {"c3_lens": 1.4, "diffraction_lens": 0.5},
        {"c3_lens": 0.8, "intermediate_lens": 0.6},
        {"c3_lens": 1.0, "projector_lens_1": 0.6},
        {"c3_lens": 1.2, "projector_lens_2": 0.8},
        {"c3_lens": 0.8, "mini_condenser": 1.6, "diffraction_lens": 0.5},
        {"c3_lens": 1.1, "mini_condenser": 1.8, "projector_lens_2": 0.8},
    ]
    for ld in gun_combos:
        _add_candidate("gun", _full_lens({**C1_OFF, **ld}), "gun_deflector", 0.8, 1.5, target_c_frac=0.28, max_r_px=68.0)


    beam_combos = [
        {"mini_condenser": 1.4},
        {"mini_condenser": 1.85},
        {"mini_condenser": 1.6, "diffraction_lens": 0.55},
        {"mini_condenser": 1.9, "diffraction_lens": 0.6},
        {"mini_condenser": 1.6, "intermediate_lens": 0.6},
        {"mini_condenser": 1.9, "intermediate_lens": 0.6},
        {"mini_condenser": 1.6, "projector_lens_1": 0.6},
        {"mini_condenser": 1.7, "projector_lens_2": 0.85},
        {"diffraction_lens": 0.8},
        {"intermediate_lens": 0.8},
        {"projector_lens_1": 0.8},
        {"projector_lens_2": 0.85},
    ]
    for ld in beam_combos:
        lcmd = _full_lens({**BASE_OFF, **ld})
        for dn in ("beam_deflector_upper", "beam_deflector_lower"):
            _add_candidate("beam", lcmd, dn, 0.3, 6.0, target_c_frac=0.35, max_r_px=62.0)


    img_combos = [
        {"diffraction_lens": 0.65},
        {"diffraction_lens": 0.85},
        {"diffraction_lens": 1.05},
        {"intermediate_lens": 0.6},
        {"intermediate_lens": 0.85},
        {"projector_lens_1": 0.55},
        {"projector_lens_1": 0.75},
        {"projector_lens_2": 0.65},
        {"projector_lens_2": 0.85},
        {"diffraction_lens": 0.45, "projector_lens_2": 0.7},
        {"intermediate_lens": 0.45, "projector_lens_2": 0.7},
        {"objective_lens": 0.85, "diffraction_lens": 0.7},
        {"objective_lens": 1.0, "diffraction_lens": 0.7},
        {"objective_lens": 1.0, "diffraction_lens": 1.0},
        {"objective_lens": 1.0, "intermediate_lens": 0.75},
        {"objective_lens": 1.0, "projector_lens_1": 0.7},
        {"objective_lens": 1.0, "projector_lens_2": 0.85},
        {"objective_lens": 1.15, "diffraction_lens": 0.8},
        {"objective_lens": 1.15, "intermediate_lens": 0.8},
        {"objective_lens": 1.15, "projector_lens_2": 0.9},
    ]
    for ld in img_combos:
        lcmd = _full_lens({**BASE_OFF, **ld})
        for dn in ("image_deflector_upper", "image_deflector_lower"):
            _add_candidate("img", lcmd, dn, 0.3, 6.0, target_c_frac=0.35, max_r_px=60.0)

    if not pool:
        return []


    h = 4e-4
    X_fd = np.vstack([x_est, x_est + h * sig0 * np.eye(npar)])
    B_fd = gun_spot_from_spec(spec, X_fd, pool, ld=34.0)
    dC = (B_fd[1:, :, :2] - B_fd[0:1, :, :2]) / h  # (npar, M, 2)
    c_sig = 0.08 * PX4

    H = H_cur.copy()
    chosen = []

    quotas = [("gun", 6), ("beam", 8), ("img", 8), (None, max(0, total_count - 22))]
    for z_req, k_need in quotas:
        for _ in range(k_need):
            if len(chosen) >= total_count:
                break
            cov = np.linalg.inv(H)
            cur_sd = float(np.sum(np.sqrt(np.maximum(np.diag(cov), 1e-30))))
            best_i, best_gain = None, -1.0
            for i, cand in enumerate(pool):
                if i in chosen:
                    continue
                if z_req is not None and cand["zone"] != z_req:
                    continue
                Ji = (dC[:, i, :] / c_sig).T  # (2, npar)

                A = cov @ Ji.T  # (npar, 2)
                S2 = np.eye(2) + Ji @ A
                cov_i = cov - A @ np.linalg.solve(S2, A.T)
                sd_i = float(np.sum(np.sqrt(np.maximum(np.diag(cov_i), 1e-30))))
                gain = cur_sd - sd_i
                if gain > best_gain:
                    best_gain, best_i = gain, i
            if best_i is None:
                break
            chosen.append(best_i)
            Ji = (dC[:, best_i, :] / c_sig).T
            H = H + Ji.T @ Ji

    return [pool[i] for i in chosen]


def _evaluate_grating_candidate_l2(spec, x_est: np.ndarray, lens_cmd: dict, defl_cmd: dict,
                                   px_cam: float = PX2, u_max: float = 0.84, nmax: int = 5,
                                   base_arm_m: complex | None = None) -> dict:
    st = {"lens": _full_lens(lens_cmd), "deflector": dict(defl_cmd), "down": []}
    xc, _ = _illumination_disc_and_U(spec, x_est, st, np.zeros((1, 2)))
    ic0 = int(round(xc[0] / l1.P - (1.0 + l1.BAR) / 2.0))
    jc0 = int(round(xc[1] / l1.P - (1.0 + l1.BAR) / 2.0))
    idx = np.array([(i, j) for i in range(ic0 - nmax, ic0 + nmax + 1)
                    for j in range(jc0 - nmax, jc0 + nmax + 1)], float)
    xs = (idx + (1.0 + l1.BAR) / 2.0) * l1.P
    corners_off = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]) * l1.P
    all_c = (xs[:, None, :] + corners_off[None, :, :]).reshape(-1, 2)
    _, U_c = _illumination_disc_and_U(spec, x_est, st, all_c)
    u_rad = np.linalg.norm(U_c, axis=1).reshape(len(xs), 4).max(axis=1)
    xs_in = xs[u_rad <= u_max]
    if len(xs_in) < 8:
        return {"ok": False, "n_cells": int(len(xs_in)), "reason": "few_disc_cells"}

    K = len(xs_in)
    q_all = np.vstack([xs_in, xs_in + [l1.P / 2.0, 0.0], xs_in + [0.0, l1.P / 2.0]])
    pred = _predict_points_rk4(spec, x_est, st, q_all)
    c0, cx, cy = pred[:K], pred[K : 2 * K], pred[2 * K :]
    Jloc = np.stack([(cx - c0) / (l1.P / 2.0), (cy - c0) / (l1.P / 2.0)], -1)


    arm_b = bragg_smooth_from_spec(spec, x_est[None], [st], finite_cone=False)[0, 0]
    bragg_px = float(abs(arm_b) / px_cam)
    if base_arm_m is not None:

        diff_px = float(abs(arm_b - base_arm_m) / px_cam)
        eff_bragg_px = min(bragg_px, diff_px)
    else:
        eff_bragg_px = bragg_px

    good = 0
    pers, max_cond = [], 0.0
    for k in range(K):
        sv = np.linalg.svd(Jloc[k], compute_uv=False)
        if sv[1] <= 1e-6:
            continue
        cond = sv[0] / sv[1]
        per = sv[1] * l1.P / px_cam
        if cond > 1.38 or per < 4.5:
            continue
        if np.max(np.abs(c0[k])) + sv[0] * 0.7 * l1.P > 0.85 * HALF_CAM:
            continue
        good += 1
        pers.append(per)
        max_cond = max(max_cond, cond)
    med_per = float(np.median(pers)) if pers else 0.0
    bragg_per = eff_bragg_px / max(med_per, 1.0)

    is_high_cs = (base_arm_m is not None and abs(base_arm_m) / px_cam > 1.2 * max(med_per, 1.0))
    max_bper = 0.06 if is_high_cs else 0.14
    ok = (good >= 8) and (bragg_per <= max_bper) and (max_cond <= 1.38)
    return {
        "ok": ok,
        "n_cells": good,
        "med_per_px": med_per,
        "bragg_px": bragg_px,
        "bragg_per": bragg_per,
        "max_cond": float(max_cond),
        "high_cs": is_high_cs,
    }


def select_undeflected_grating_settings_l2(spec, x_est: np.ndarray, base_l: dict, px_cam: float) -> list[dict]:
    """Select clean undeflected grating steps around focused base_l covering all 5 imaging lenses + coupled pairs."""
    st_base = {"lens": _full_lens(base_l), "deflector": {}, "down": []}
    base_arm = bragg_smooth_from_spec(spec, x_est[None], [st_base], finite_cone=False)[0, 0]
    q_base = _evaluate_grating_candidate_l2(spec, x_est, base_l, {}, px_cam=px_cam, base_arm_m=base_arm)
    high_cs = bool(q_base.get("high_cs", False))
    settings = []
    for n in IMG_LENSES:
        v0 = float(base_l.get(n, 1.0))
        if high_cs:

            if n in ("objective_lens", "diffraction_lens"):
                deltas = (0.0015, 0.0008, 0.0004)
            else:
                deltas = (0.025, 0.015, 0.008, 0.004)
        elif n == "objective_lens":
            deltas = (0.012, 0.008, 0.005, 0.003, 0.002, 0.0012)
        else:
            deltas = (0.06, 0.045, 0.03, 0.02, 0.012, 0.008)
        for sign in (-1.0, +1.0):
            chosen_v = None
            for d in deltas:
                v = round(float(np.clip(v0 * (1.0 + sign * d), 0.15, 1.98)), 5)
                if abs(v - v0) < 1e-4:
                    continue
                l_try = {**base_l, n: v}
                qt = _evaluate_grating_candidate_l2(spec, x_est, l_try, {}, px_cam=px_cam, base_arm_m=base_arm)
                if qt["ok"] and qt["n_cells"] >= 10:
                    chosen_v = v
                    break
            if chosen_v is not None:
                settings.append({"lens": _full_lens({**base_l, n: chosen_v}), "deflector": {}, "kind": "grat_und"})

    if not high_cs:
        for n1, n2 in [
            ("diffraction_lens", "intermediate_lens"),
            ("intermediate_lens", "projector_lens_1"),
            ("projector_lens_1", "projector_lens_2"),
        ]:
            v1_0, v2_0 = float(base_l.get(n1, 1.0)), float(base_l.get(n2, 1.0))
            for d in (0.055, 0.04, 0.025, 0.015):
                v1 = round(float(np.clip(v1_0 * (1.0 - d), 0.15, 1.98)), 5)
                v2 = round(float(np.clip(v2_0 * (1.0 + d), 0.15, 1.98)), 5)
                l_try = {**base_l, n1: v1, n2: v2}
                qt = _evaluate_grating_candidate_l2(spec, x_est, l_try, {}, px_cam=px_cam, base_arm_m=base_arm)
                if qt["ok"] and qt["n_cells"] >= 10:
                    settings.append({"lens": _full_lens(l_try), "deflector": {}, "kind": "grat_und"})
                    break
    return settings


def select_deflected_grating_settings_l2(spec, x_est: np.ndarray, base_l: dict, px_cam: float) -> list[dict]:
    """Select 8 safe, high-signal deflected grating settings for image_deflector_upper/lower."""
    st_base = {"lens": _full_lens(base_l), "deflector": {}, "down": []}
    base_arm = bragg_smooth_from_spec(spec, x_est[None], [st_base], finite_cone=False)[0, 0]
    q_base = _evaluate_grating_candidate_l2(spec, x_est, base_l, {}, px_cam=px_cam, base_arm_m=base_arm)


    if q_base.get("high_cs", False) or q_base.get("med_per_px", 0.0) < 8.0:
        return []
    settings = []
    amps = {}
    for dn, try_amps in (
        ("image_deflector_upper", (1.2, 0.9, 0.7, 0.5, 0.35, 0.25)),
        ("image_deflector_lower", (1.8, 1.4, 1.1, 0.8, 0.55, 0.35)),
    ):
        chosen = None
        for a in try_amps:
            qt = _evaluate_grating_candidate_l2(spec, x_est, base_l, {dn: (a, 0.0)},
                                                px_cam=px_cam, base_arm_m=base_arm)
            if qt["ok"] and qt["n_cells"] >= 10 and qt["max_cond"] <= 1.34:
                chosen = a
                break
        if chosen is not None:
            amps[dn] = chosen

    if not amps:
        return []

    lens_mods = {}
    dn_ref = next(iter(amps))
    for n in ("diffraction_lens", "intermediate_lens"):
        v0 = float(base_l.get(n, 1.0))
        lens_mods[n] = None
        for delta in (-0.045, +0.045, -0.03, +0.03, -0.018, +0.018):
            v = round(float(np.clip(v0 * (1.0 + delta), 0.15, 1.98)), 5)
            l_try = {**base_l, n: v}
            if _evaluate_grating_candidate_l2(spec, x_est, l_try, {dn_ref: (amps[dn_ref], 0.0)},
                                              px_cam=px_cam, base_arm_m=base_arm)["ok"]:
                lens_mods[n] = v
                break

    for dn, a in amps.items():
        settings.append({"lens": _full_lens(base_l), "deflector": {dn: (a, 0.0)}, "kind": "grat_defl"})
        settings.append({"lens": _full_lens(base_l), "deflector": {dn: (0.0, a)}, "kind": "grat_defl"})
        if lens_mods.get("diffraction_lens") is not None:
            settings.append({
                "lens": _full_lens({**base_l, "diffraction_lens": lens_mods["diffraction_lens"]}),
                "deflector": {dn: (a, 0.0)},
                "kind": "grat_defl",
            })
        if lens_mods.get("intermediate_lens") is not None:
            settings.append({
                "lens": _full_lens({**base_l, "intermediate_lens": lens_mods["intermediate_lens"]}),
                "deflector": {dn: (0.0, a)},
                "kind": "grat_defl",
            })
    return settings


def measure_grating_clean_l2(img: np.ndarray, px: float, total_electrons: float, spec, x_anchor: np.ndarray,
                             st: dict, undeflected: bool, u_max: float = 0.84, nmax: int = 5):
    """Extract clean interior bright grating cell centroids and exact MC shot-noise sigmas using RK4 anchor."""
    npx = img.shape[0]
    st_full = {"lens": _full_lens(st["lens"]), "deflector": dict(st.get("deflector", {})), "down": []}
    xc, _ = _illumination_disc_and_U(spec, x_anchor, st_full, np.zeros((1, 2)))
    ic0 = int(round(xc[0] / l1.P - (1.0 + l1.BAR) / 2.0))
    jc0 = int(round(xc[1] / l1.P - (1.0 + l1.BAR) / 2.0))
    idx = np.array([(i, j) for i in range(ic0 - nmax, ic0 + nmax + 1)
                    for j in range(jc0 - nmax, jc0 + nmax + 1)], float)
    xs_all = (idx + (1.0 + l1.BAR) / 2.0) * l1.P
    corners_off = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]) * l1.P
    all_c = (xs_all[:, None, :] + corners_off[None, :, :]).reshape(-1, 2)
    _, U_c = _illumination_disc_and_U(spec, x_anchor, st_full, all_c)
    u_rad = np.linalg.norm(U_c, axis=1).reshape(len(xs_all), 4).max(axis=1)

    in_mask = u_rad <= min(u_max + 0.08, 0.96)
    xs_sub = xs_all[in_mask]
    u_sub = u_rad[in_mask]
    if len(xs_sub) < 4:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0)

    K = len(xs_sub)
    q_all = np.vstack([xs_sub, xs_sub + [l1.P / 2.0, 0.0], xs_sub + [0.0, l1.P / 2.0]])
    pred_a = _predict_points_rk4(spec, x_anchor, st_full, q_all)
    c0_a, cx_a, cy_a = pred_a[:K], pred_a[K : 2 * K], pred_a[2 * K :]
    Jloc_a = np.stack([(cx_a - c0_a) / (l1.P / 2.0), (cy_a - c0_a) / (l1.P / 2.0)], -1)

    if undeflected:
        c_init = None
        J_init = Jloc_a
        try:
            lit = l1._lit(img)
            A_lat, t_lat, d_err = l1.lattice_affine(img, px, t_known=np.zeros(2), lit=lit)
            if d_err <= 0.17:
                c_lat = t_lat + xs_sub @ A_lat.T
                q1 = np.array([[0.0, 0.0], [l1.P, 0.0], [0.0, l1.P]])
                p1 = _predict_points_rk4(spec, x_anchor, st_full, q1)
                A_mod = np.c_[p1[1] - p1[0], p1[2] - p1[0]] / l1.P
                if np.linalg.norm(A_lat - A_mod) < 0.35 * np.linalg.norm(A_mod):
                    nl_corr = c0_a - (p1[0] + xs_sub @ A_mod.T)
                    c_init = c_lat + nl_corr
                    J_init = np.broadcast_to(A_lat, Jloc_a.shape).copy()
        except Exception as error:
            _record_recovery("lattice_initialization", error, settings=st_full, fallback="model anchor")
        if c_init is None:
            c_init = c0_a
            J_init = Jloc_a
    else:
        c_init = c0_a
        J_init = Jloc_a

    keep, per_keep = [], []
    for k in range(K):
        if u_sub[k] > u_max:
            continue
        sv = np.linalg.svd(Jloc_a[k], compute_uv=False)
        if sv[1] < 1e-6 or sv[0] / sv[1] > 1.38 or sv[1] * l1.P / px < 4.5:
            continue
        corners = np.array([c_init[k] + J_init[k] @ (np.array(s) * 0.55 * l1.P)
                            for s in [(1, 1), (1, -1), (-1, 1), (-1, -1)]])
        pc = l1.cam_to_pix(corners, px, npx)
        if np.any(pc < 4) or np.any(pc > npx - 5):
            continue
        keep.append(k)
        per_keep.append(0.5 * (sv[0] + sv[1]) * l1.P / px)
    keep = np.array(keep, int)
    per_keep = np.array(per_keep, float)
    if len(keep) < 4:
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0)

    out_c, out_n = [], []
    for k in keep:
        c = c_init[k].copy()
        Ji = np.linalg.inv(J_init[k])
        w_sum = 0.0
        for _ in range(4):
            r = 0.75 * np.abs(J_init[k]).sum(1).max() * l1.P / px + 2.0
            pc = l1.cam_to_pix(c[None], px, npx)[0]
            c_lo = np.maximum(np.floor(pc - r).astype(int), 0)
            c_hi = np.minimum(np.ceil(pc + r).astype(int), npx - 1)
            cols, rows = np.meshgrid(np.arange(c_lo[0], c_hi[0] + 1), np.arange(c_lo[1], c_hi[1] + 1))
            cam = l1.pix_to_cam(np.c_[cols.ravel(), rows.ravel()], px, npx)
            u = (cam - c) @ Ji.T
            w = img[rows.ravel(), cols.ravel()].astype(float) * np.all(np.abs(u) <= 0.5 * l1.P, 1)
            w_sum = float(w.sum())
            if w_sum <= 0.0:
                break
            c = (w[:, None] * cam).sum(0) / w_sum
        out_c.append(c)
        out_n.append(w_sum)

    out_c = np.array(out_c).reshape(-1, 2)
    out_n = np.array(out_n)
    med_n = np.median(out_n[out_n > 0]) if np.any(out_n > 0) else 0.0
    good = (out_n >= 0.88 * med_n) & (out_n <= 1.15 * med_n)
    for idx_i, k in enumerate(keep):
        if good[idx_i]:
            du = np.linalg.solve(J_init[k], out_c[idx_i] - c_init[k]) / l1.P
            if np.linalg.norm(du) > 0.30:
                good[idx_i] = False

    n_sim = min(max(total_electrons, 1.0), MAX_SIM_ELECTRONS)
    scale_w = max(total_electrons / n_sim, 1.0)
    n_eff = np.maximum(out_n[good] / scale_w, 100.0)
    per_m = per_keep[good] * px
    shot_m = (0.65 * per_m) / np.sqrt(12.0 * n_eff)
    return xs_sub[keep][good], out_c[good], per_m, shot_m


def collect_grating_rows_l2(col, settings: list[dict], spec, x_anchor: np.ndarray,
                            undeflected: bool, binning: int = 2, exposure_s: float = 0.02) -> list[dict]:
    rows = []
    if not settings:
        return rows
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_acquire_one, col, settings[0]["lens"], settings[0]["deflector"],
                              True, exposure_s, binning)
        for i, st in enumerate(settings):
            snap = pending.result()
            if i + 1 < len(settings):
                nxt = settings[i + 1]
                pending = pool.submit(_acquire_one, col, nxt["lens"], nxt["deflector"],
                                      True, exposure_s, binning)
            if snap is None:
                continue
            frame = CameraFrame.from_snapshot(snap)
            xs, c, per_m, shot_m = frame.grating(
                measure_grating_clean_l2, spec, x_anchor, st, undeflected=undeflected
            )
            if len(xs) >= 4:
                rows.append({
                    "kind": st["kind"],
                    "setting": {"lens": _full_lens(st["lens"]), "deflector": dict(st["deflector"]), "down": []},
                    "cells": (xs, c),
                    "per_m": per_m,
                    "shot_m": shot_m,
                    "px": frame.pixel_m,
                })
    return rows


class NoiseConfig:
    """First-principles physical noise model for L2."""
    def __init__(
        self,
        s1_c_floor_px: float = 0.04,
        s1_tilted_c_floor_px: float = 0.07,
        s1_gun_c_floor_px: float = 0.045,
        s1_r_floor: float = 0.0022,
        s2b_c_floor_px: float = 0.09,
        bragg_rel_floor: float = 0.0005,
        bragg_px_floor: float = 0.20,
        grat_model_per: float = 0.0018,
        grat_px_floor: float = 0.06,
        grat_corr_power: float = 0.30,
    ):
        self.s1_c_floor_px = s1_c_floor_px
        self.s1_tilted_c_floor_px = s1_tilted_c_floor_px
        self.s1_gun_c_floor_px = s1_gun_c_floor_px
        self.s1_r_floor = s1_r_floor
        self.s2b_c_floor_px = s2b_c_floor_px
        self.bragg_rel_floor = bragg_rel_floor
        self.bragg_px_floor = bragg_px_floor
        self.grat_model_per = grat_model_per
        self.grat_px_floor = grat_px_floor
        self.grat_corr_power = grat_corr_power


def _objective_start_l2(rows, spec, centre, prior, lower, upper):
    """Angle-mod-pi scan on isolated objective_lens tilted spots to resolve half-turn ambiguity."""
    drives, angles = [], []
    for row in rows:
        st = row["setting"]
        if row.get("blank") is None:
            continue
        kick = st["deflector"].get("beam_deflector_upper")
        if not kick or not kick[0] or kick[1] or len(st["deflector"]) != 1:
            continue
        if any(v for n, v in st["lens"].items() if n not in ("c1_lens", "c2_lens", "objective_lens")):
            continue
        if st["lens"].get("c1_lens", 1.0) != 1.0 or st["lens"].get("c2_lens", 1.0) != 1.0:
            continue
        x, y = row["blank"][:2]
        if np.hypot(x, y) < 3.0 * row["px"]:
            continue
        drives.append(st["lens"].get("objective_lens", 0.0))
        angles.append(np.arctan2(y, x))
    if 0.0 not in drives or len(set(drives)) < 3:
        return None
    names = [(n, k) for n, k, *_ in spec]
    if ("objective_lens", "gain") not in names or ("objective_lens", "half_width_mm") not in names:
        return None
    width = names.index(("objective_lens", "half_width_mm"))
    gain = names.index(("objective_lens", "gain"))
    st = fs.Setting({}, {n: float(n == "objective_lens") for n in fs.LENSES}, {}, 0.0)
    phase = fs._chi_nb(st.L, st.cm, fs.D["deflectors"]["beam_deflector_upper"]["z"], fs.ZCAM)
    drives, angles = np.array(drives), np.array(angles)
    offset = np.angle(np.exp(2j * angles[drives == 0]).mean()) / 2.0
    idx = [gain, width]
    limits = [np.prod(1.0 + b[idx] * prior[idx] / centre[idx]) for b in (lower, upper)]
    factors = np.linspace(*limits, 1001)
    loss = np.mean(np.sin(angles - offset - phase * factors[:, None] * drives) ** 2, axis=1)
    factor = factors[int(np.argmin(loss))]
    start = np.zeros(len(spec))
    start[width] = np.clip((factor - 1.0) * centre[width] / prior[width], lower[width], upper[width])
    start[gain] = np.clip(
        (factor / (1.0 + start[width] * prior[width] / centre[width]) - 1.0) * centre[gain] / prior[gain],
        lower[gain], upper[gain],
    )
    return start


def _check_l2_derivative_scales(base, evaluate):
    """Recheck only a small, feasible step with inconsistent derivatives."""
    limit = base["stationary_threshold_predicted_reduction"]
    def small_step(d):
        return (d["quadratic_model_valid"]
                and np.isfinite(d["feasible_actual_reduction"])
                and d["feasible_actual_reduction"] < limit
                and d["feasible_predicted_reduction"] < limit
                and np.isfinite(d["proposed_step_gradient_disagreement"]))

    if (base["locally_stationary"] or not small_step(base)
            or base["proposed_step_gradient_disagreement"]
            < base["stationary_threshold_gradient_disagreement"]):
        return base

    checks = [evaluate(h) for h in (5e-5, 2.5e-5, 1.25e-5)]
    accepted = all(small_step(d) and d["locally_stationary"] for d in checks)
    return dict(checks[-1] if accepted else base,
                derivative_recheck=dict(original=base, checks=checks, accepted=accepted))


def fit_joint_l2(
    spec,
    rows: list[dict],
    z_init: np.ndarray | None = None,
    noise: NoiseConfig | None = None,
    use_nonlinear_spots: bool = True,
    robust: bool = True,
    max_nfev: int = 45,
    obj_multistart: bool = False,
    polish: bool = False,
):
    noise = noise or NoiseConfig()
    npar = len(spec)
    centre = np.array([s[2] for s in spec], float)
    prior = np.array([s[3] for s in spec], float)
    lower = np.full(npar, -2.5)
    upper = np.full(npar, 2.5)

    blank_rows = [r for r in rows if r.get("blank") is not None]
    bragg_rows = [r for r in rows if r.get("bragg") is not None]
    cell_rows = [r for r in rows if r.get("cells") is not None]

    blank_settings = [r["setting"] for r in blank_rows]
    blank_px = np.array([r["px"] for r in blank_rows], float)
    blank_half = np.array([r["half"] for r in blank_rows], float)
    bragg_settings = [r["setting"] for r in bragg_rows]
    cell_settings = [r["setting"] for r in cell_rows]
    cell_points = [np.asarray(r["cells"][0], float) for r in cell_rows]
    cell_obs = [np.asarray(r["cells"][1], float) for r in cell_rows]

    blank_sigmas = []
    for r in blank_rows:
        px = r["px"]
        rad_px = math.exp(r["blank"][2]) / px
        shot_c = rad_px / math.sqrt(max(r["detected"], 1.0))
        kind = r["kind"]
        if kind.startswith("s2b_"):
            c_floor = noise.s2b_c_floor_px
        elif kind in ("s1_gun_c3", "s1_gun_cross"):
            c_floor = noise.s1_gun_c_floor_px
        elif kind in ("s1_tilted", "s1_cross"):
            c_floor = noise.s1_tilted_c_floor_px
        else:
            c_floor = noise.s1_c_floor_px
        c_sig = math.hypot(shot_c, c_floor) * px
        r_sig = math.hypot(noise.s1_r_floor, 0.45 / max(rad_px, 1.0) ** 2)
        blank_sigmas.append((c_sig, r_sig))

    cell_sigmas = []
    for r, pts in zip(cell_rows, cell_points):
        K = len(pts)
        shot_m = np.asarray(r["shot_m"], float)
        per_m = np.asarray(r["per_m"], float)
        sg = np.sqrt(shot_m ** 2 + (noise.grat_model_per * per_m) ** 2 + (noise.grat_px_floor * r["px"]) ** 2)
        sg = sg * (K ** noise.grat_corr_power)
        cell_sigmas.append(sg[:, None])

    all_settings = blank_settings + bragg_settings + cell_settings
    energized = {dn for st in all_settings for dn, xy in st.get("deflector", {}).items() if any(xy)}
    active = [j for j, (n, *_) in enumerate(spec) if n not in fs.DEFLECTORS or n in energized]
    eye = np.eye(npar)


    is_std_c1c2 = [
        (abs(r["setting"]["lens"].get("c1_lens", 1.0) - 1.0) < 1e-6
         and abs(r["setting"]["lens"].get("c2_lens", 1.0) - 1.0) < 1e-6
         and "gun_deflector" not in r["setting"]["deflector"])
        for r in blank_rows
    ]

    def raw_residuals(Z: np.ndarray, coarse: bool = False):
        X = centre + np.atleast_2d(Z) * prior
        N = len(X)
        pieces = []

        if blank_rows:
            if use_nonlinear_spots:
                ld_s = 32.0 if coarse else 38.0
                beam = gun_spot_from_spec(
                    spec, X, blank_settings, px=blank_px, half=blank_half, ld=ld_s
                )
            else:

                gun_idx = [i for i, st in enumerate(blank_settings) if "gun_deflector" in st.get("deflector", {})]
                nongun_idx = [i for i in range(len(blank_settings)) if i not in gun_idx]
                beam = np.empty((N, len(blank_settings), 3))
                if nongun_idx:
                    _, _, b_ng = _predict_paraxial_batch(spec, X, [blank_settings[i] for i in nongun_idx])
                    for k, i in enumerate(nongun_idx):
                        p_i = ns.clipped_spot_moments(np.ascontiguousarray(b_ng[:, k]), float(blank_half[i]))
                        beam[:, i] = ns.pixel_moments(p_i, float(blank_px[i]))
                if gun_idx:
                    beam[:, gun_idx] = gun_spot_from_spec(
                        spec, X, [blank_settings[i] for i in gun_idx],
                        px=blank_px[gun_idx], half=blank_half[gun_idx], ld=32.0,
                    )

            for i, r in enumerate(blank_rows):
                c_sig, r_sig = blank_sigmas[i]
                diff = beam[:, i] - r["blank"]
                pieces.append(diff[:, :2] / c_sig)
                if r.get("use_radius", True):


                    pieces.append(diff[:, 2:3] / r_sig)

        if bragg_rows:
            ld_b = 34.0 if coarse else 42.0
            tr = bragg_smooth_from_spec(spec, X, bragg_settings, finite_cone=(not coarse), ld=ld_b)
            for i, r in enumerate(bragg_rows):
                obs = r["bragg"]
                px = r["px"]
                resp = tr[:, i]
                length = np.maximum(np.abs(resp), 1e-20)
                meas = obs["length_m"]
                sig = math.hypot(noise.bragg_px_floor * px / meas, noise.bragg_rel_floor)
                dlog = np.log(length / meas) / sig
                dang = (np.angle(np.exp(4j * (np.angle(resp) - obs["angle_mod_quarter"]))) / 4.0) / sig
                pieces.append(np.column_stack((dlog, dang)))

        if cell_rows:
            ld_c = 28.0 if coarse else 36.0
            pred_list = grating_cells_from_spec(spec, X, cell_settings, cell_points, ld=ld_c)
            for pred_k, obs_c, sg in zip(pred_list, cell_obs, cell_sigmas):
                err = (pred_k - obs_c[None, :, :]) / sg[None, :, :]
                pieces.append(err.reshape(N, -1))

        return np.concatenate(pieces, axis=1) if pieces else np.zeros((N, 0))

    def res_fn(Z: np.ndarray, coarse: bool = False):
        Z2 = np.atleast_2d(Z)
        r = raw_residuals(Z2, coarse=coarse)
        if robust and r.shape[1] > 0:
            r = r * np.sqrt(2.0 / (1.0 + np.hypot(1.0, r / 3.0)))
        return np.concatenate([r, Z2], axis=1)

    from pipeline.v2.numerics import central_jacobian, soft_l1_terms, fit_diagnostics, pixel_moment_jacobian

    def raw_jac_fn(z: np.ndarray, step: float = 2e-4):
        J = central_jacobian(lambda Z: raw_residuals(Z, coarse=False), z, active, step=step)
        if blank_rows and use_nonlinear_spots and active:


            Z = np.vstack((z[None], z + step*eye[active], z - step*eye[active]))
            pre = gun_spot_from_spec(spec, centre + Z*prior, blank_settings,
                                     px=None, half=blank_half, ld=38.0)
            pixel_jac = np.stack([pixel_moment_jacobian(pre[:1, i, :], px)[0]
                                  for i, px in enumerate(blank_px)])
            count = len(active)
            pre_jac = (pre[1:1+count] - pre[1+count:])/(2*step)
            post_jac = np.einsum('bij,pbj->pbi', pixel_jac, pre_jac)
            offset = 0
            for i, row in enumerate(blank_rows):
                c_sig, r_sig = blank_sigmas[i]
                J[offset:offset+2, active] = post_jac[:, i, :2].T/c_sig
                offset += 2
                if row.get('use_radius', True):
                    J[offset, active] = post_jac[:, i, 2]/r_sig
                    offset += 1
        return J

    def jac_fn(z: np.ndarray, step: float = 2e-4):
        J = raw_jac_fn(z, step)
        if robust and len(J):
            r = raw_residuals(z[None], coarse=False)[0]
            root = np.hypot(1., r/3.)

            derivative = np.sqrt(2./(1.+root)) * (.5+.5/root)
            J = derivative[:, None] * J
        return np.vstack((J, eye))

    z0 = np.zeros(npar) if z_init is None else np.clip(z_init.copy(), lower + 1e-4, upper - 1e-4)
    fit = least_squares(
        lambda z: res_fn(z, coarse=False)[0], z0, jac=jac_fn,
        bounds=(lower, upper), ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=max_nfev,
    )

    if obj_multistart:

        alt_starts = []
        ang_st = _objective_start_l2(rows, spec, centre, prior, lower, upper)
        obj_cols = [i for i, (n, k, *_) in enumerate(spec)
                    if n == "objective_lens" and k in ("gain", "half_width_mm")]
        if ang_st is not None and obj_cols:
            s_ang = fit.x.copy()
            s_ang[obj_cols] = ang_st[obj_cols]
            alt_starts.append(s_ang)

        for lname in ("objective_lens", "projector_lens_1"):
            cols = [i for i, (n, k, *_) in enumerate(spec) if n == lname and k in ("gain", "half_width_mm")]
            if len(cols) != 2:
                continue
            cands = np.tile(fit.x, (35, 1))
            cands[:, cols] = np.array([(g, w) for g in np.linspace(-2.4, 2.4, 5)
                                       for w in np.linspace(-2.4, 2.4, 7)])
            costs = np.sum(res_fn(cands, coarse=True) ** 2, axis=1)
            best_c = cands[int(np.argmin(costs))]
            if np.linalg.norm(best_c[cols] - fit.x[cols]) > 0.35:
                alt_starts.append(best_c)
        for s_try in alt_starts:
            s_try = np.clip(s_try, lower + 1e-4, upper - 1e-4)
            alt = least_squares(
                lambda z: res_fn(z, coarse=False)[0], s_try, jac=jac_fn,
                bounds=(lower, upper), ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=max_nfev,
            )
            if alt.cost < fit.cost:
                fit = alt

    polish_info = None
    if polish:
        adequacy = fit_diagnostics(lambda Z: res_fn(Z, coarse=False), fit.x, active, lower, upper, jacobian=jac_fn)
        if not adequacy.get("locally_stationary", False):
            from pipeline.v2.safeguarded_descent import safeguarded_gauss_newton
            original_termination = dict(success=bool(fit.success),status=int(fit.status),
                nfev=int(fit.nfev),message=str(fit.message),cost=float(fit.cost))
            polish_info = safeguarded_gauss_newton(
                lambda Z: res_fn(Z, coarse=False),fit.x,(lower,upper),
                lambda z: jac_fn(z,step=1e-4),
                raw_validity=lambda z: bool(np.isfinite(raw_residuals(z[None],coarse=False)).all()),max_steps=8)
            if polish_info["final_cost"] < float(fit.cost):
                fit.x=np.asarray(polish_info["z"]).copy();fit.fun=res_fn(fit.x,coarse=False)[0]
                fit.cost=.5*float(fit.fun@fit.fun);fit.jac=jac_fn(fit.x);fit.grad=fit.jac.T@fit.fun
                fit.optimality=float(np.max(np.abs(fit.grad)))
                fit.message=str(fit.message)+"; safeguarded decreasing-objective refinement applied"
            polish_info={k:v for k,v in polish_info.items() if k!="z"}
            polish_info["original_termination"]=original_termination

    h_cov = 4e-4
    r_fine_0 = raw_residuals(fit.x[None], coarse=False)[0]
    J_data = raw_jac_fn(fit.x, h_cov)
    if robust and len(r_fine_0) > 0:
        influence, w_rob = soft_l1_terms(r_fine_0, scale=3.0)
        J_w = J_data * w_rob[:, None]
        r_w = influence
    else:
        J_w = J_data
        r_w = r_fine_0
    H = J_w.T @ J_w + eye
    cov_z = np.linalg.inv(H)
    grad_z = (J_data.T @ r_w if len(r_w) else np.zeros(npar)) + fit.x
    numerical_diagnostics = fit_diagnostics(
        lambda Z: res_fn(Z, coarse=False), fit.x, active, lower, upper, jacobian=jac_fn)
    if polish and use_nonlinear_spots and fit.success:
        numerical_diagnostics = _check_l2_derivative_scales(
            numerical_diagnostics,
            lambda h: fit_diagnostics(lambda Z: res_fn(Z, coarse=False), fit.x,
                                      active, lower, upper, step=h, jacobian=jac_fn))
    x_hat = centre + fit.x * prior
    chi2_red = float(np.mean(r_fine_0 ** 2)) if len(r_fine_0) else 1.0
    return {
        "z": fit.x,
        "x": x_hat,
        "cov_z": cov_z,
        "grad_z": grad_z,
        "numerical_diagnostics": numerical_diagnostics,
        "jacobian_policy": "analytic_pixel_chain" if use_nonlinear_spots else "central_difference",
        "polish": polish_info,
        "H": H,
        "chi2_red": chi2_red,
        "raw_residuals": r_fine_0,
        "fit": fit,
    }


def prune_grating_outliers_l2(spec, x_est: np.ndarray, rows: list[dict], thr_sig: float = 4.5) -> list[dict]:
    cell_rows = [r for r in rows if r.get("cells") is not None]
    if not cell_rows:
        return rows
    settings = [r["setting"] for r in cell_rows]
    pts = [np.asarray(r["cells"][0], float) for r in cell_rows]
    preds = grating_cells_from_spec(spec, x_est[None], settings, pts)
    kept_rows = [r for r in rows if r.get("cells") is None]
    for pred_k, r in zip(preds, cell_rows):
        xs, c = np.asarray(r["cells"][0], float), np.asarray(r["cells"][1], float)
        per_m, shot_m = np.asarray(r["per_m"], float), np.asarray(r["shot_m"], float)
        err_m = np.linalg.norm(pred_k[0] - c, axis=1)
        scale_m = np.sqrt(shot_m ** 2 + (0.002 * per_m) ** 2 + (0.05 * r["px"]) ** 2)
        good = err_m <= thr_sig * scale_m

        if int(good.sum()) >= 4 and float(np.median(err_m[good]) / r["px"]) <= 0.32:
            kept_rows.append({**r, "cells": (xs[good], c[good]), "per_m": per_m[good], "shot_m": shot_m[good]})
    return kept_rows


def solve_l2(
    seed: int,
    noise: NoiseConfig | None = None,
    n_bragg: int = 16,
    n_s2b: int = 22,
    z_scale: float = 1.0,
    diag: bool = False,
    verbose: bool = True,
    col=None,
    team: str = "edmore_v2",
):
    _guard_holdout(seed, diag)
    t0 = time.perf_counter()
    noise = noise or NoiseConfig()
    if col is None:
        col = ColumnOracle("L2", seed)
    spec = make_l2_spec(col)
    from pipeline.v2.fit_archive import recorded_fitter
    recorded_fit = recorded_fitter(col, "l2", fit_joint_l2)


    s1_sets = stage1_settings()
    rows = collect_blank_rows(col, s1_sets, exposure_s=3e-5, binning=4)
    t_s1_acq = time.perf_counter() - t0
    fit1_par = recorded_fit(spec, rows, noise=noise, use_nonlinear_spots=False, max_nfev=25, obj_multistart=True)
    fit1 = recorded_fit(spec, rows, z_init=fit1_par["z"], noise=noise, use_nonlinear_spots=True, max_nfev=25)
    x1 = fit1["x"]
    if verbose:
        print(f"[seed {seed}] Stage 1: {col.state()['acquisitions']} imgs ({t_s1_acq:.1f}s), "
              f"chi2_red={fit1['chi2_red']:.2f}", flush=True)


    bragg_sets = select_bragg_settings(spec, x1, max_settings=n_bragg)
    bragg_rows = collect_bragg_rows(col, bragg_sets, exposure_s=2e-4, binning=4)
    rows.extend(bragg_rows)


    fit15 = recorded_fit(spec, rows, z_init=fit1["z"], noise=noise, use_nonlinear_spots=True, max_nfev=25)
    x15 = fit15["x"]
    if verbose:
        print(f"[seed {seed}] Stage 1.5: {col.state()['acquisitions']} imgs (bragg={len(bragg_rows)}), "
              f"chi2_red={fit15['chi2_red']:.2f}", flush=True)


    s2b_sets = select_stage2b_settings(spec, x15, fit15["H"], total_count=n_s2b)
    s2b_rows = collect_blank_rows(col, s2b_sets, exposure_s=3e-5, binning=4)
    rows.extend(s2b_rows)


    fit20 = recorded_fit(spec, rows, z_init=fit15["z"], noise=noise, use_nonlinear_spots=True, max_nfev=25)
    x20 = fit20["x"]
    if verbose:
        print(f"[seed {seed}] Stage 2.0: {col.state()['acquisitions']} imgs (s2b={len(s2b_rows)}), "
              f"chi2_red={fit20['chi2_red']:.2f}", flush=True)


    theta_20 = l1.to_params(spec, x20)

    best_tm = 1050.0
    best_tm_sc = 1e9
    for tm in (1050.0, 1180.0, 1280.0, 920.0):
        try:
            cfg_t = afg.design_imaging_config(theta_20, target_M=tm, dz_robust_mm=0.65)
            sc_t = cfg_t["pred_alpha_wide_mrad"] + (0.0 if cfg_t["branch"] == "4-xover" else 2.0) + 0.002 * abs(tm - 1050.0)
            if sc_t < best_tm_sc:
                best_tm_sc, best_tm = sc_t, tm
        except Exception as error:
            _record_recovery("autofocus_design", error, col=col, settings={"target_M": tm}, fallback="next candidate or existing default")
    _af_acquire = lambda c, exposure_s, binning: camera_image_safe(c, exposure_s, binning, "af")
    af = afg.autofocus_and_acquire_grating(
        col, "L2", theta_20,
        target_M=best_tm,
        max_autofocus_shots=4,
        grating_exposure_s=0.03,
        grating_binning=2,
        bragg_exposure_s=2e-3,
        bragg_binning=4,
        acquire_fn=_af_acquire,
        verbose=False,
    )


    if (not af["success"]) and af.get("grating_setting") is not None:
        le_rec = _full_lens(af["grating_setting"]["lens"])
        rec_cands = []
        for mv in (le_rec.get("mini_condenser", 1.0), 0.0, 0.5, 1.0):
            for c2v in (1.0, 1.5, 0.5):
                for c3v in np.linspace(0.0, 1.6, 17):
                    l_try = {**le_rec, "mini_condenser": mv, "c2_lens": c2v, "c3_lens": float(round(c3v, 2))}
                    R_sp, A_sp = afg._spec_beam_ra(theta_20, l_try)
                    M_p = max(abs(afg._eval_gh(theta_20, l_try)[0]), 150.0)
                    rf = M_p * R_sp / PX1
                    a_mr = A_sp * 1e3
                    if 140.0 <= rf <= 460.0 and a_mr <= 12.0:
                        sc = a_mr * 12.0 + abs(rf - 260.0) * 0.08 + (0.0 if abs(mv - le_rec.get("mini_condenser", 1.0)) < 1e-6 else 10.0)
                        rec_cands.append((sc, l_try, M_p))
        rec_cands.sort(key=lambda t: t[0])
        for _, l_try, M_p in rec_cands[:2]:
            ub = 1 if M_p < 950.0 else 2
            snap_r = _acquire_one(col, l_try, {}, True, 0.03, ub)
            if snap_r is None:
                continue
            img_r = np.asarray(snap_r["image"])
            px_r = float(snap_r["pixel_size_m"])
            try:
                cells_r = l1.measure(img_r, px_r)
                if len(cells_r[0]) >= 10:
                    af["success"] = True
                    af["cells"] = cells_r
                    af["n_cells"] = len(cells_r[0])
                    af["grating_setting"] = {"lens": dict(l_try), "deflector": {}, "down": []}
                    af["grating_snap"] = snap_r
                    af["total_shots"] += 1
                    break
            except Exception as error:
                _record_recovery("recovery_grating", error, col=col, settings={"lens": l_try, "binning": ub}, fallback="anchored clean extraction")

                xs_r, c_r, _, _ = measure_grating_clean_l2(
                    img_r, px_r, float(snap_r["electrons"]), spec, x20,
                    {"lens": l_try, "deflector": {}}, undeflected=True,
                )
                if len(xs_r) >= 10:
                    af["success"] = True
                    af["cells"] = None
                    af["n_cells"] = len(xs_r)
                    af["grating_setting"] = {"lens": dict(l_try), "deflector": {}, "down": []}
                    af["grating_snap"] = snap_r
                    af["total_shots"] += 1
                    break

    if not af["success"]:
        alt_tm = 1180.0 if abs(best_tm - 1180.0) > 10.0 else 1050.0
        af2 = afg.autofocus_and_acquire_grating(
            col, "L2", theta_20,
            target_M=alt_tm,
            max_autofocus_shots=3,
            grating_exposure_s=0.03,
            grating_binning=2,
            bragg_exposure_s=2e-3,
            bragg_binning=4,
            acquire_fn=_af_acquire,
            verbose=False,
        )
        af2["total_shots"] += af["total_shots"]
        if af2["success"]:
            af = af2
        else:

            fb_setting = af2.get("grating_setting") or af.get("grating_setting")
            if fb_setting is not None:
                le_fb = _full_lens(fb_setting["lens"])
                M_fb = max(abs(afg._eval_gh(theta_20, le_fb)[0]), 150.0)
                ub_fb = 1 if M_fb < 950.0 else 2
                c3_cur = float(le_fb.get("c3_lens", 0.5))
                fb_c3s = [v for v in (0.0, 0.5, 1.0) if abs(v - c3_cur) > 0.12][:2]
                for c3_try in fb_c3s:
                    l_try = {**le_fb, "c2_lens": 1.0, "c3_lens": float(c3_try)}
                    snap_fb = _acquire_one(col, l_try, {}, True, 0.03, ub_fb)
                    af2["total_shots"] += 1
                    if snap_fb is None:
                        continue
                    img_fb = np.asarray(snap_fb["image"])
                    px_fb = float(snap_fb["pixel_size_m"])
                    try:
                        cells_fb = l1.measure(img_fb, px_fb)
                        if len(cells_fb[0]) >= 8:
                            af2["success"] = True
                            af2["cells"] = cells_fb
                            af2["n_cells"] = len(cells_fb[0])
                            af2["grating_setting"] = {"lens": dict(l_try), "deflector": {}, "down": []}
                            af2["grating_snap"] = snap_fb
                            af = af2
                            break
                    except Exception as error:
                        _record_recovery("fallback_grating", error, col=col, settings={"lens": l_try, "binning": ub_fb}, fallback="anchored clean extraction")
                        xs_fb, _, _, _ = measure_grating_clean_l2(
                            img_fb, px_fb, float(snap_fb["electrons"]), spec, x20,
                            {"lens": l_try, "deflector": {}}, undeflected=True,
                        )
                        if len(xs_fb) >= 8:
                            af2["success"] = True
                            af2["cells"] = None
                            af2["n_cells"] = len(xs_fb)
                            af2["grating_setting"] = {"lens": dict(l_try), "deflector": {}, "down": []}
                            af2["grating_snap"] = snap_fb
                            af = af2
                            break
            if not af["success"]:
                af["total_shots"] = af2["total_shots"]

    grat_und_rows = []
    grat_defl_rows = []
    if af["success"] and af["grating_setting"] is not None and af["grating_snap"] is not None:
        base_l = _full_lens(af["grating_setting"]["lens"])
        snap0 = af["grating_snap"]
        img0 = np.asarray(snap0["image"])
        px0 = float(snap0["pixel_size_m"])
        use_bin = int(round(px0 / PX1))
        elec0 = float(snap0["electrons"])


        base_row = None
        if af.get("cells") is not None and len(af["cells"][0]) >= 4:
            xs_raw, c_raw, n_raw = af["cells"]
            xs_raw, c_raw, n_raw = np.asarray(xs_raw, float), np.asarray(c_raw, float), np.asarray(n_raw, float)

            st0 = {"lens": dict(base_l), "deflector": {}, "down": []}
            corners_off = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]) * l1.P
            all_c0 = (xs_raw[:, None, :] + corners_off[None, :, :]).reshape(-1, 2)
            _, U_c0 = _illumination_disc_and_U(spec, x20, st0, all_c0)
            u_rad0 = np.linalg.norm(U_c0, axis=1).reshape(len(xs_raw), 4).max(axis=1)
            med_n0 = float(np.median(n_raw))
            keep0 = (u_rad0 <= 0.86) & (n_raw >= 0.88 * med_n0) & (n_raw <= 1.15 * med_n0)
            if int(keep0.sum()) < 6:
                keep0 = (n_raw >= 0.88 * med_n0) & (n_raw <= 1.15 * med_n0)
            if int(keep0.sum()) >= 4:
                A0, _ = l1.local_A(xs_raw[keep0], c_raw[keep0])
                per_m0 = np.full(int(keep0.sum()), float(np.linalg.norm(A0[:, 0]) * l1.P))
                n_sim0 = min(max(elec0, 1.0), MAX_SIM_ELECTRONS)
                scale_w0 = max(elec0 / n_sim0, 1.0)
                n_eff0 = np.maximum(n_raw[keep0] / scale_w0, 100.0)
                shot_m0 = (0.65 * per_m0) / np.sqrt(12.0 * n_eff0)
                base_row = {
                    "kind": "grat_und",
                    "setting": st0,
                    "cells": (xs_raw[keep0], c_raw[keep0]),
                    "per_m": per_m0,
                    "shot_m": shot_m0,
                    "px": px0,
                }
        else:
            xs_fb, c_fb, per_fb, shot_fb = measure_grating_clean_l2(
                img0, px0, elec0, spec, x20, {"lens": base_l, "deflector": {}}, undeflected=True
            )
            if len(xs_fb) >= 4:
                base_row = {
                    "kind": "grat_und",
                    "setting": {"lens": dict(base_l), "deflector": {}, "down": []},
                    "cells": (xs_fb, c_fb),
                    "per_m": per_fb,
                    "shot_m": shot_fb,
                    "px": px0,
                }

        x_af = x20
        z_af = fit20["z"]
        if base_row is not None:
            grat_und_rows.append(base_row)
            rows.append(base_row)
            fit_af = recorded_fit(spec, rows, z_init=fit20["z"], noise=noise,
                                  use_nonlinear_spots=True, max_nfev=20)
            x_af = fit_af["x"]
            z_af = fit_af["z"]

            xs0, c0, per0, shot0 = measure_grating_clean_l2(
                img0, px0, elec0, spec, x_af, {"lens": base_l, "deflector": {}}, undeflected=True
            )
            if len(xs0) >= max(6, int(0.8 * len(base_row["cells"][0]))):
                p_old = grating_cells_from_spec(spec, x_af[None], [base_row["setting"]], [base_row["cells"][0]])[0][0]
                p_new = grating_cells_from_spec(spec, x_af[None], [base_row["setting"]], [xs0])[0][0]
                rms_old = float(np.sqrt(np.mean(np.sum((p_old - base_row["cells"][1]) ** 2, axis=1))) / px0)
                rms_new = float(np.sqrt(np.mean(np.sum((p_new - c0) ** 2, axis=1))) / px0)
                if rms_new <= max(rms_old * 1.15, 0.25):
                    rows[-1] = {
                        "kind": "grat_und",
                        "setting": {"lens": dict(base_l), "deflector": {}, "down": []},
                        "cells": (xs0, c0),
                        "per_m": per0,
                        "shot_m": shot0,
                        "px": px0,
                    }
                    grat_und_rows[0] = rows[-1]


        grat_und_sets = select_undeflected_grating_settings_l2(spec, x_af, base_l, px_cam=px0)
        new_und_rows = collect_grating_rows_l2(
            col, grat_und_sets, spec, x_af, undeflected=True, binning=use_bin, exposure_s=0.02
        )


        if new_und_rows:
            new_und_rows = prune_grating_outliers_l2(spec, x_af, new_und_rows, thr_sig=6.5)
        grat_und_rows.extend(new_und_rows)
        rows.extend(new_und_rows)


        fit25 = recorded_fit(spec, rows, z_init=z_af, noise=noise, use_nonlinear_spots=True, max_nfev=25)
        rows = prune_grating_outliers_l2(spec, fit25["x"], rows, thr_sig=5.5)
        fit25 = recorded_fit(spec, rows, z_init=fit25["z"], noise=noise, use_nonlinear_spots=True, max_nfev=20)
        x25 = fit25["x"]
        if verbose:
            print(f"[seed {seed}] Stage 2.5: {col.state()['acquisitions']} imgs "
                  f"(af_shots={af['total_shots']}, g_und={len(grat_und_rows)}), "
                  f"chi2_red={fit25['chi2_red']:.2f}", flush=True)


        grat_defl_sets = select_deflected_grating_settings_l2(spec, x25, base_l, px_cam=px0)
        grat_defl_rows = collect_grating_rows_l2(
            col, grat_defl_sets, spec, x25, undeflected=False, binning=use_bin, exposure_s=0.02
        )
        rows.extend(grat_defl_rows)
        z_start_final = fit25["z"]
    else:
        if verbose:
            print(f"[seed {seed}] WARNING: autofocus_grating failed (n_cells={af.get('n_cells')}); continuing without gratings", flush=True)
        z_start_final = fit20["z"]


    t_fit0 = time.perf_counter()
    from pipeline.v2.converged_fit import fit_with_convergence
    from pipeline.v2.replay import record_stage
    fit_final = fit_with_convergence(recorded_fit, spec, rows, z_init=z_start_final, noise=noise,
        use_nonlinear_spots=True, polish=True, budgets=(40,120),
        record=lambda entry: record_stage(col, "l2_final_convergence", [], diagnostics=entry))
    rows_clean = prune_grating_outliers_l2(spec, fit_final["x"], rows, thr_sig=4.5)
    n_cells_before = sum(len(r["cells"][0]) for r in rows if r.get("cells") is not None)
    n_cells_after = sum(len(r["cells"][0]) for r in rows_clean if r.get("cells") is not None)
    if n_cells_after != n_cells_before:
        fit_final = fit_with_convergence(recorded_fit, spec, rows_clean, z_init=fit_final["z"], noise=noise,
            use_nonlinear_spots=True, polish=True, budgets=(30,120),
            record=lambda entry: record_stage(col, "l2_postprune_convergence", [], diagnostics=entry))
    t_fit = time.perf_counter() - t_fit0
    t_tot = time.perf_counter() - t0


    chi_infl = math.sqrt(min(max(fit_final["chi2_red"], 1.00), 2.5))
    cov_diag = np.maximum(np.diag(fit_final["cov_z"]), 1e-30)
    grad_z = fit_final["grad_z"]
    est, ident, sig_raw_map = {}, {}, {}
    fallbacks = {}
    for (n, k, v0, s0, _), z_hat, c_ii, g_i in zip(spec, fit_final["z"], cov_diag, grad_z):
        v_z, s_z = honest_posterior_1d(
            float(z_hat), float(c_ii), float(g_i), -2.5, 2.5,
            chi_infl=chi_infl, z_scale=z_scale,
        )
        v_phys = float(v0 + v_z * s0)
        s_rep = float(s_z * s0)
        sig_raw_map[f"{n}.{k}"] = s_rep
        est.setdefault(n, {})[k] = [v_phys, s_rep]
        fallbacks[(n, k)] = (float(v0), float(s0))
        rel = s_rep / s0
        ident[f"{n}.{k}"] = "well" if rel < 0.1 else "coarse" if rel < 0.5 else "not"


    from pipeline.v2.validation import validate_submission
    acq = int(col.state()["acquisitions"])
    sub = dict(team=str(team),level="L2",seed=int(seed),acquisitions=acq,estimates=est,identifiability=ident)
    validate_submission(sub, col.hidden_parameters(), level="L2", seed=seed)
    info = {
        "seed": seed,
        "acquisitions": acq,
        "seconds": t_tot,
        "fit_seconds": t_fit,
        "uncertainty": uncertainty_diagnostics(fit_final, z_scale),
        "chi2_red": fit_final["chi2_red"],
        "counts": {
            "s1": len(s1_sets),
            "bragg": len(bragg_rows),
            "s2b": len(s2b_rows),
            "af_total": af["total_shots"],
            "grat_und": len(grat_und_rows),
            "grat_defl": len(grat_defl_rows),
            "total_cells": n_cells_after,
        },
        "sig_raw": sig_raw_map,
    }

    if diag:
        _print_diagnostics(col, spec, rows_clean, fit_final, sub, info)

    return sub, info


def _print_diagnostics(col, spec, rows, fit_final, sub, info):
    truth = col.truth()
    nom = col.nominal()
    x_true = np.array([truth[n][k] for n, k, *_ in spec], float)
    res = score(sub, truth, nom)
    print(f"\n=== V2 L2 seed={info['seed']}: total={res['total']:.4f} acc={res['accuracy']:.4f} "
          f"itv={res['interval']:.4f} acq={info['acquisitions']} t={info['seconds']:.1f}s "
          f"(fit={info['fit_seconds']:.1f}s) chi2_red={info['chi2_red']:.2f} ===", flush=True)
    print(f"    counts={info['counts']}", flush=True)
    for row in res["rows"]:
        el, k = row["parameter"].split(".")
        s_rep = sub["estimates"][el][k][1]
        s_raw = info["sig_raw"][row["parameter"]]
        z_rep = abs(row["error"]) / s_rep if s_rep > 0 else 999.0
        z_raw = abs(row["error"]) / s_raw if s_raw > 0 else 999.0
        print(f"  {row['parameter']:36s} err={row['error']:+9.4g}  s_rep={s_rep:8.4g} "
              f"|e|/s={z_rep:5.2f} (raw {z_raw:5.2f}) acc={row['accuracy']:.3f} itv={row['interval']:.3f}", flush=True)

    print("  --- Residuals AT TRUTH by observable family ---", flush=True)
    for kind in ("s1_axial", "s1_tilted", "s1_defl", "s1_gun_c3", "s1_cross", "s1_gun_cross",
                 "s2b_gun", "s2b_beam", "s2b_img"):
        sub_r = [r for r in rows if r["kind"] == kind and r.get("blank") is not None]
        if not sub_r:
            continue
        ss = [r["setting"] for r in sub_r]
        pxs = np.array([r["px"] for r in sub_r])
        halfs = np.array([r["half"] for r in sub_r])
        beam = gun_spot_from_spec(spec, x_true[None], ss, px=pxs, half=halfs)[0]
        ce, re = [], []
        for i, r in enumerate(sub_r):
            ce.append(np.hypot(*(beam[i, :2] - r["blank"][:2])) / r["px"])
            if r.get("use_radius", True):
                re.append(abs(beam[i, 2] - r["blank"][2]))
        r_str = f"{np.sqrt(np.mean(np.square(re))):.5f}" if re else "n/a"
        print(f"    {kind:13s} (n={len(sub_r):2d}): c_rms={np.sqrt(np.mean(np.square(ce))):.4f} px4 "
              f"(max={np.max(ce):.4f}), log_r_rms={r_str}", flush=True)

    for bkind in ("bragg", "af_bragg"):
        b_rows = [r for r in rows if r["kind"] == bkind and r.get("bragg") is not None]
        if not b_rows:
            continue
        tr = bragg_smooth_from_spec(spec, x_true[None], [r["setting"] for r in b_rows], finite_cone=True)[0]
        dl, da = [], []
        for i, r in enumerate(b_rows):
            obs = r["bragg"]
            dl.append(abs(math.log(abs(tr[i]) / obs["length_m"])))
            da.append(abs(np.angle(np.exp(4j * (np.angle(tr[i]) - obs["angle_mod_quarter"]))) / 4.0))
        print(f"    {bkind:13s} (n={len(b_rows):2d}): dlog_rms={np.sqrt(np.mean(np.square(dl))):.5f} "
              f"(max={np.max(dl):.5f}), dang_rms={np.sqrt(np.mean(np.square(da))):.5f}", flush=True)

    for kind in ("grat_und", "grat_defl"):
        g_rows = [r for r in rows if r["kind"] == kind and r.get("cells") is not None]
        if not g_rows:
            continue
        preds = grating_cells_from_spec(spec, x_true[None], [r["setting"] for r in g_rows],
                                        [r["cells"][0] for r in g_rows])
        all_z, all_px = [], []
        for pred_k, r in zip(preds, g_rows):
            obs = r["cells"][1]
            e = pred_k[0] - obs
            all_px.append((e / r["px"]).ravel())
            all_z.append((e / r["shot_m"][:, None]).ravel())
        all_px = np.concatenate(all_px)
        all_z = np.concatenate(all_z)
        print(f"    {kind:13s} (n={len(g_rows):2d}, cells={len(all_px)//2:3d}): "
              f"rms={np.sqrt(np.mean(all_px**2)):.4f} px, rms/shot={np.sqrt(np.mean(all_z**2)):.2f}x", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[3, 5, 7])
    ap.add_argument("--z-scale", type=float, default=1.0)
    ap.add_argument("--n-bragg", type=int, default=16)
    ap.add_argument("--n-s2b", type=int, default=22)
    ap.add_argument("--diag", action="store_true")
    args = ap.parse_args()

    totals, accs, itvs, acqs, times, fits = [], [], [], [], [], []
    fam_stats = {}
    for seed in args.seeds:
        _guard_holdout(seed, True)
        sub, info = solve_l2(seed, n_bragg=args.n_bragg, n_s2b=args.n_s2b,
                             z_scale=args.z_scale, diag=args.diag)
        o = ColumnOracle("L2", seed)
        res = score(sub, o.truth(), o.nominal())
        totals.append(res["total"])
        accs.append(res["accuracy"])
        itvs.append(res["interval"])
        acqs.append(info["acquisitions"])
        times.append(info["seconds"])
        fits.append(info["fit_seconds"])
        for row in res["rows"]:
            el, k = row["parameter"].split(".")
            s = sub["estimates"][el][k][1]
            fam = o.nominal()[el]["kind"] + "." + k
            fam_stats.setdefault(fam, []).append((abs(row["error"]), abs(row["error"]) / s, row["accuracy"], row["interval"]))
        if not args.diag:
            print(f"seed={seed:3d}: total={res['total']:.4f} acc={res['accuracy']:.4f} "
                  f"itv={res['interval']:.4f} acq={info['acquisitions']} t={info['seconds']:.1f}s "
                  f"(fit={info['fit_seconds']:.1f}s) chi2={info['chi2_red']:.2f}", flush=True)

    print(f"\n=== SUMMARY L2 over seeds {args.seeds} ===")
    print(f"  mean total={np.mean(totals):.4f} (min={np.min(totals):.4f})  "
          f"acc={np.mean(accs):.4f}  itv={np.mean(itvs):.4f}  "
          f"acq={np.mean(acqs):.1f}  t={np.mean(times):.1f}s (fit={np.mean(fits):.1f}s)")
    for fam, vals in sorted(fam_stats.items()):
        arr = np.array(vals)
        print(f"  {fam:28s}: MAE={arr[:,0].mean():.5g}  med|e|/s={np.median(arr[:,1]):.2f}  "
              f"cov2s={np.mean(arr[:,1]<=2.0):.2f}  acc={arr[:,2].mean():.3f}  itv={arr[:,3].mean():.3f}")


if __name__ == "__main__":
    main()
