from __future__ import annotations

import argparse
import copy
import math
import sys
import time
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
from pipeline.v2 import L3_Z_SCALE
from pipeline.v2 import autofocus_grating as afg
from pipeline.v2.instrument_profile import PROFILE
from pipeline.v2.solve import _guard_holdout
from pipeline.v2 import exact_upstream as eu
from pipeline.v2 import variational_tangent as vt
from pipeline.v2 import nonlinear_spots as ns
from pipeline.v2.replay import record_stage, reject_blank
from pipeline.v2.measurement_covariance import SharedNoiseWhitener, frame_key, cell_key
from pipeline.v2.diagnostics import uncertainty_diagnostics
from pipeline.v2.measurements import CameraFrame
from pipeline.v2.common import build_validated_submission, camera_image_safe, honest_posterior_1d
from tem_twin3.column_oracle import ColumnOracle
from tem_twin3.column_oracle.score import score

LENSES_ALL = PROFILE.lenses
DEFLECTORS_ALL = PROFILE.deflectors
PX1 = PROFILE.pixel_m
PX2 = 2 * PROFILE.pixel_m
PX4 = 4 * PROFILE.pixel_m
HALF_CAM = PROFILE.half_camera_m
MAX_SIM_ELECTRONS = float(PROFILE.max_electrons)
BASE_OFF = {n: 0.0 for n in LENSES_ALL if n not in ("c1_lens", "c2_lens")}
ALL_ZERO = {n: 0.0 for n in LENSES_ALL}

GRATING_OPEN_M = PROFILE.grating_period_m * (1.0 - PROFILE.grating_bar_fraction)
HYST_LO, HYST_HI = PROFILE.hysteresis_bounds
HYST_MID = 0.5 * (HYST_LO + HYST_HI)  # 0.00275


def l3_param_spec(col) -> list[tuple]:
    """Build the fit coordinates in the instrument’s public element order."""
    return PROFILE.parameter_spec(col)


def spec_to_params(spec: list[tuple], x: np.ndarray, apply_up_hyst: bool = False) -> dict:
    p = {}
    for (n, k, *_), v in zip(spec, x):
        p.setdefault(n, {})[k] = float(v)
    if apply_up_hyst:
        for n in LENSES_ALL:
            if n in p and "gain" in p[n] and "hysteresis" in p[n]:
                p[n]["gain"] = p[n]["gain"] * (1.0 + p[n]["hysteresis"])
    return p


def _spec_cols(spec: list[tuple]) -> dict[tuple[str, str], int]:
    return {(n, k): j for j, (n, k, *_) in enumerate(spec)}


def full_lens_dict(lenses: dict) -> dict[str, float]:
    out = {n: 1.0 for n in LENSES_ALL}
    for n, v in lenses.items():
        out[n] = float(v)
    return out


def set_optics_l3(col, lenses: dict, deflectors: dict | None = None, down: tuple | list = ()) -> dict:
    deflectors = deflectors or {}
    down_set = set(down)
    full_l = full_lens_dict(lenses)
    used_down = []
    for n in LENSES_ALL:
        t = float(np.clip(full_l[n], 0.0, 2.0))
        if t <= 0.0:
            t = 0.0
            col.set_lens(n, 0.02)
            col.set_lens(n, 0.0)
        elif n in down_set:
            t = min(t, 1.95)
            app = min(2.0, t + 0.02)
            if not (app > t):
                raise ValueError(f"Invalid DOWN approach for {n}: target={t}, approach={app}")
            col.set_lens(n, app)
            col.set_lens(n, t)
            used_down.append(n)
        else:
            app = max(0.0, t - 0.02)
            if not (app < t):
                raise ValueError(f"Invalid UP approach for {n}: target={t}, approach={app}")
            col.set_lens(n, app)
            col.set_lens(n, t)
        full_l[n] = t
    clean_d = {}
    for n in DEFLECTORS_ALL:
        xy = deflectors.get(n, (0.0, 0.0))
        vx, vy = float(xy[0]), float(xy[1])
        if not np.isfinite([vx, vy]).all():
            raise ValueError(f"Nonfinite deflector command for {n}")
        vx, vy = float(np.clip(vx, -10., 10.)), float(np.clip(vy, -10., 10.))
        col.set_deflector(n, vx, vy)
        if vx != 0.0 or vy != 0.0:
            clean_d[n] = (vx, vy)
    col.set_ht_offset(0.0)
    return {"lens": full_l, "deflector": clean_d, "down": sorted(used_down)}


def acquire_l3(col, lenses: dict, deflectors: dict | None, down: tuple | list,
               specimen: bool, exposure_s: float, binning: int) -> tuple[dict, dict | None]:
    st = set_optics_l3(col, lenses, deflectors, down)
    col.set_specimen(bool(specimen))
    snap = camera_image_safe(col, exposure_s, binning, st)
    return st, snap


@nb.njit(cache=True, fastmath=True, inline="always")
def _next_mag_step_smooth(z, z_end, L, D, ld, df, hmax):
    h = hmax
    active = False
    z_next = z_end
    for i in range(L.shape[0]):
        if L[i, 2] == 0.0:
            continue
        a = L[i, 1]
        z_lo = L[i, 0] - L[i, 4] * a
        z_hi = L[i, 0] + L[i, 4] * a
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_next:
                z_next = z_hi
            zeta = (z - L[i, 0]) / a
            hi = a * (1.0 + zeta * zeta) / ld
            if hi < h:
                h = hi
    for i in range(D.shape[0]):
        if D[i, 4] == 0.0 and D[i, 5] == 0.0:
            continue
        d = D[i, 2]; K = D[i, 3]
        z_lo = D[i, 0] - K * d; z_hi = D[i, 1] + K * d
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_next:
                z_next = z_hi
            hi = df * d
            if hi < h:
                h = hi
    if not active:
        return True, z_next - z
    if h < 1e-6:
        h = 1e-6
    if z + h > z_next:
        h = z_next - z
    return False, h


_next_full_step_smooth = vt.next_full_step_smooth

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
        is_drift, h = _next_mag_step_smooth(z, z_end, L, D, ld, df, hmax)
        if is_drift:
            for k in range(K):
                x[k] += xp[k] * h; y[k] += yp[k] * h
            z += h
            continue
        hh = 0.5 * h
        eps = min(1e-13, 0.01 * h)
        B0, B1, B2, B3 = eu._axial_B_full(z + eps, L)
        by_d, bx_d = eu._dipole_B(z + eps, D)
        ns._eval_mag_accels(K, x, y, xp, yp, cm0, B0, B1, B2, B3, by_d, bx_d, a1x, a1y)
        zh = z + hh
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
        ze = z + h
        B0, B1, B2, B3 = eu._axial_B_full(ze - eps, L)
        by_d, bx_d = eu._dipole_B(ze - eps, D)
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
        z = ze


@nb.njit(cache=True, fastmath=True)
def _trace_full_smooth(L, phi0, steps, D, x, y, xp, yp, dE_arr, z_start, z_end, ef, ld, df, hmax):
    K = x.shape[0]
    x2 = np.empty(K); y2 = np.empty(K); xp2 = np.empty(K); yp2 = np.empty(K)
    x3 = np.empty(K); y3 = np.empty(K); xp3 = np.empty(K); yp3 = np.empty(K)
    x4 = np.empty(K); y4 = np.empty(K); xp4 = np.empty(K); yp4 = np.empty(K)
    a1x = np.empty(K); a1y = np.empty(K); a2x = np.empty(K); a2y = np.empty(K)
    a3x = np.empty(K); a3y = np.empty(K); a4x = np.empty(K); a4y = np.empty(K)
    z = z_start
    while z < z_end - 1e-13:
        is_drift, h = _next_full_step_smooth(z, z_end, L, steps, D, ef, ld, df, hmax)
        if is_drift:
            for k in range(K):
                x[k] += xp[k] * h; y[k] += yp[k] * h
            z += h
            continue
        hh = 0.5 * h
        eps = min(1e-13, 0.01 * h)
        U0, U1, U2, U3, U4 = eu._axial_U_full(z + eps, phi0, steps)
        B0, B1, B2, B3 = eu._axial_B_full(z + eps, L)
        by_d, bx_d = eu._dipole_B(z + eps, D)
        eu._eval_accels_bundle_dE(K, x, y, xp, yp, dE_arr, U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a1x, a1y)
        zh = z + hh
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
        ze = z + h
        U0, U1, U2, U3, U4 = eu._axial_U_full(ze - eps, phi0, steps)
        B0, B1, B2, B3 = eu._axial_B_full(ze - eps, L)
        by_d, bx_d = eu._dipole_B(ze - eps, D)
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
        z = ze


@nb.njit(cache=True, fastmath=True)
def _spot_moments_smooth_one(L, D, z_ap, rap, sig_s, sig_E, de_proj, phi0, steps,
                             ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out_mom, variational=False):
    if D[0, 4] != 0.0 or D[0, 5] != 0.0:

        if variational:
            chief, tangent = vt.trace_source_tangent(
                L, D, z_ap, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut,
                ef, ld, df, hmax)
            refx = chief[0]; refy = chief[1]
            m00 = tangent[0, 0]; m01 = tangent[0, 1]
            m02 = tangent[0, 2]; m03 = tangent[0, 3]
            m10 = tangent[1, 0]; m11 = tangent[1, 1]
            m12 = tangent[1, 2]; m13 = tangent[1, 3]
        else:


            ex = 1e-7; et = 1e-5
            px = np.zeros(9); py = np.zeros(9); pxp = np.zeros(9); pyp = np.zeros(9); dE0 = np.zeros(9)
            px[1] = ex * ra_cut; pxp[1] = ex * rap_cut; px[2] = -ex * ra_cut; pxp[2] = -ex * rap_cut
            py[3] = ex * ra_cut; pyp[3] = ex * rap_cut; py[4] = -ex * ra_cut; pyp[4] = -ex * rap_cut
            px[5] = et * rb_cut; pxp[5] = et * rbp_cut; px[6] = -et * rb_cut; pxp[6] = -et * rbp_cut
            py[7] = et * rb_cut; pyp[7] = et * rbp_cut; py[8] = -et * rb_cut; pyp[8] = -et * rbp_cut
            _trace_full_smooth(L, phi0, steps, D, px, py, pxp, pyp, dE0, eu.Z_CUT, z_ap, ef, ld, df, hmax)
            refx = px[0]; refy = py[0]
            m00 = (px[1] - px[2]) / (2.0 * ex); m10 = (py[1] - py[2]) / (2.0 * ex)
            m01 = (px[3] - px[4]) / (2.0 * ex); m11 = (py[3] - py[4]) / (2.0 * ex)
            m02 = (px[5] - px[6]) / (2.0 * et); m12 = (py[5] - py[6]) / (2.0 * et)
            m03 = (px[7] - px[8]) / (2.0 * et); m13 = (py[7] - py[8]) / (2.0 * et)
        idet = 1.0 / (m02 * m13 - m03 * m12)
        i00 = m13 * idet; i01 = -m03 * idet; i10 = -m12 * idet; i11 = m02 * idet
        rx0 = np.zeros(13); ry0 = np.zeros(13); rxp0 = np.zeros(13); ryp0 = np.zeros(13)
        for k in range(9):
            bx = eu._DISC9_U[k, 0] * rap - refx; by = eu._DISC9_U[k, 1] * rap - refy
            rxp0[k] = i00 * bx + i01 * by; ryp0[k] = i10 * bx + i11 * by
        s_pts_x = np.array([sig_s, -sig_s, 0.0, 0.0]); s_pts_y = np.array([0.0, 0.0, sig_s, -sig_s])
        for m in range(4):
            sx = s_pts_x[m]; sy = s_pts_y[m]
            bx = -refx - (m00 * sx + m01 * sy); by = -refy - (m10 * sx + m11 * sy)
            rx0[9 + m] = sx; ry0[9 + m] = sy
            rxp0[9 + m] = i00 * bx + i01 * by; ryp0[9 + m] = i10 * bx + i11 * by
        bx2 = np.empty(26); by2 = np.empty(26); bxp2 = np.empty(26); byp2 = np.empty(26); bdE2 = np.empty(26)
        for k in range(13):
            bx2[k] = rx0[k]; by2[k] = ry0[k]; bxp2[k] = rxp0[k]; byp2[k] = ryp0[k]; bdE2[k] = +de_proj
            bx2[13 + k] = rx0[k]; by2[13 + k] = ry0[k]; bxp2[13 + k] = rxp0[k]; byp2[13 + k] = ryp0[k]; bdE2[13 + k] = -de_proj
        _trace_full_smooth(L, phi0, steps, D, bx2, by2, bxp2, byp2, bdE2, 0.0, eu.Z_SPEC, ef, ld, df, hmax)
        rx = np.empty(15); ry = np.empty(15); rxp = np.empty(15); ryp = np.empty(15); rdE = np.empty(15)
        for k in range(13):
            rx[k] = 0.5 * (bx2[k] + bx2[13 + k]); ry[k] = 0.5 * (by2[k] + by2[13 + k])
            rxp[k] = 0.5 * (bxp2[k] + bxp2[13 + k]); ryp[k] = 0.5 * (byp2[k] + byp2[13 + k]); rdE[k] = 0.0
        fac_s = sig_E / (2.0 * de_proj)
        rx[13] = rx[0] + fac_s * (bx2[0] - bx2[13]); ry[13] = ry[0] + fac_s * (by2[0] - by2[13])
        rxp[13] = rxp[0] + fac_s * (bxp2[0] - bxp2[13]); ryp[13] = ryp[0] + fac_s * (byp2[0] - byp2[13]); rdE[13] = +sig_E
        rx[14] = rx[0] - fac_s * (bx2[0] - bx2[13]); ry[14] = ry[0] - fac_s * (by2[0] - by2[13])
        rxp[14] = rxp[0] - fac_s * (bxp2[0] - bxp2[13]); ryp[14] = ryp[0] - fac_s * (byp2[0] - byp2[13]); rdE[14] = -sig_E
        _trace_full_smooth(L, phi0, steps, D, rx, ry, rxp, ryp, rdE, eu.Z_SPEC, eu.Z_CAM, ef, ld, df, hmax)
        dex = 0.5 * (rx[13] - rx[14]); dey = 0.5 * (ry[13] - ry[14])
        var_e = dex * dex + dey * dey
    else:
        M0c, ra_a, rb_a, cs_a, sn_a = ns._paraxial_source_to_zconst_and_ap(
            L, z_ap, eu.CM_NOM, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
        )
        inv_rb = 1.0 / rb_a; rat = ra_a * inv_rb
        rx = np.empty(13); ry = np.empty(13); rxp = np.empty(13); ryp = np.empty(13)
        for k in range(9):
            ux = eu._DISC9_U[k, 0] * rap; uy = eu._DISC9_U[k, 1] * rap
            tx = inv_rb * (cs_a * ux + sn_a * uy); ty = inv_rb * (-sn_a * ux + cs_a * uy)
            rx[k] = M0c[0, 2] * tx + M0c[0, 3] * ty; ry[k] = M0c[1, 2] * tx + M0c[1, 3] * ty
            rxp[k] = M0c[2, 2] * tx + M0c[2, 3] * ty; ryp[k] = M0c[3, 2] * tx + M0c[3, 3] * ty
        s_pts_x = np.array([sig_s, -sig_s, 0.0, 0.0]); s_pts_y = np.array([0.0, 0.0, sig_s, -sig_s])
        for m in range(4):
            sx = s_pts_x[m]; sy = s_pts_y[m]; tx = -rat * sx; ty = -rat * sy
            rx[9 + m] = M0c[0, 0] * sx + M0c[0, 1] * sy + M0c[0, 2] * tx + M0c[0, 3] * ty
            ry[9 + m] = M0c[1, 0] * sx + M0c[1, 1] * sy + M0c[1, 2] * tx + M0c[1, 3] * ty
            rxp[9 + m] = M0c[2, 0] * sx + M0c[2, 1] * sy + M0c[2, 2] * tx + M0c[2, 3] * ty
            ryp[9 + m] = M0c[3, 0] * sx + M0c[3, 1] * sy + M0c[3, 2] * tx + M0c[3, 3] * ty
        _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_CONST, eu.Z_CAM, eu.CM_NOM, ld, df, hmax)
        var_e = 0.0

    mux = 0.0; muy = 0.0
    for k in range(9):
        w = eu._DISC9_W[k]; mux += w * rx[k]; muy += w * ry[k]
    var_u = 0.0
    for k in range(9):
        w = eu._DISC9_W[k]; dx = rx[k] - mux; dy = ry[k] - muy
        var_u += w * (dx * dx + dy * dy)
    dmu_sx = 0.5 * (rx[9] + rx[10] + rx[11] + rx[12] - 4.0 * rx[0])
    dmu_sy = 0.5 * (ry[9] + ry[10] + ry[11] + ry[12] - 4.0 * ry[0])
    ds1x = 0.5 * (rx[9] - rx[10]); ds1y = 0.5 * (ry[9] - ry[10])
    ds2x = 0.5 * (rx[11] - rx[12]); ds2y = 0.5 * (ry[11] - ry[12])
    var_s = ds1x * ds1x + ds1y * ds1y + ds2x * ds2x + ds2y * ds2y
    out_mom[0] = mux + dmu_sx
    out_mom[1] = muy + dmu_sy
    out_mom[2] = 0.5 * math.log(max(2.0 * (var_u + var_s + var_e), 1e-40))


@nb.njit(cache=True, parallel=True, fastmath=True)
def _spot_moments_smooth_batch_nb(Ls, Ds, z_aps, rap, sig_s, sig_E, de_proj, phi0, steps,
                                  ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax):
    n = Ls.shape[0]
    out = np.empty((n, 3))
    for i in nb.prange(n):
        _spot_moments_smooth_one(Ls[i], Ds[i], z_aps[i], rap, sig_s, sig_E, de_proj, phi0, steps,
                                 ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out[i])
    return out

@nb.njit(cache=True, parallel=True, fastmath=True)
def _spot_moments_variational_batch_nb(Ls, Ds, z_aps, rap, sig_s, sig_E, de_proj, phi0, steps,
                                  ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax):
    n = Ls.shape[0]
    out = np.empty((n, 3))
    for i in nb.prange(n):
        _spot_moments_smooth_one(Ls[i], Ds[i], z_aps[i], rap, sig_s, sig_E, de_proj, phi0, steps,
                                 ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out[i], True)
    return out


@nb.njit(cache=True, fastmath=True)
def _bragg_smooth_one(L, D, z_ap, rap, finite_cone, phi0, steps,
                      ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out_arm):
    cm0 = eu.CM_NOM
    th = ns.bragg_angle(0.0)
    if not finite_cone:
        rx = np.zeros(1); ry = np.zeros(1); rxp = np.array([th]); ryp = np.zeros(1)
        _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
        ax0 = rx[0]; ay0 = ry[0]
        ang = math.atan2(ay0, ax0)
        ang4 = math.atan2(math.sin(4.0 * ang), math.cos(4.0 * ang)) * 0.25
        Lmag = math.hypot(ax0, ay0)
        out_arm[0] = Lmag * math.cos(ang4); out_arm[1] = Lmag * math.sin(ang4)
        return
    Ku = 5
    M0c, ra_a, rb_a, cs_a, sn_a = ns._paraxial_source_to_zconst_and_ap(
        L, z_ap, cm0, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
    )
    inv_rb = 1.0 / rb_a
    sx = np.empty(Ku); sy = np.empty(Ku); sxp = np.empty(Ku); syp = np.empty(Ku)
    for u in range(Ku):
        ux = ns._DISC5_U[u, 0] * rap; uy = ns._DISC5_U[u, 1] * rap
        tx = inv_rb * (cs_a * ux + sn_a * uy); ty = inv_rb * (-sn_a * ux + cs_a * uy)
        sx[u] = M0c[0, 2] * tx + M0c[0, 3] * ty; sy[u] = M0c[1, 2] * tx + M0c[1, 3] * ty
        sxp[u] = M0c[2, 2] * tx + M0c[2, 3] * ty; syp[u] = M0c[3, 2] * tx + M0c[3, 3] * ty
    _trace_mag_smooth(L, D, sx, sy, sxp, syp, eu.Z_CONST, eu.Z_SPEC, cm0, ld, df, hmax)
    Ktot = 5 * Ku
    bx = np.empty(Ktot); by = np.empty(Ktot); bxp = np.empty(Ktot); byp = np.empty(Ktot)
    kdx = np.array([0.0, th, -th, 0.0, 0.0]); kdy = np.array([0.0, 0.0, 0.0, th, -th])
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
            w = ns._DISC5_W[u]; idx = o * Ku + u
            cx += w * bx[idx]; cy += w * by[idx]
        lobes[o, 0] = cx; lobes[o, 1] = cy
    Lsum = 0.0; pr = 0.0; pi = 0.0
    for o in range(1, 5):
        ax = lobes[o, 0] - lobes[0, 0]; ay = lobes[o, 1] - lobes[0, 1]
        lm = math.hypot(ax, ay); Lsum += lm
        if lm > 1e-20:
            ux = ax / lm; uy = ay / lm
            u2r = ux * ux - uy * uy; u2i = 2.0 * ux * uy
            pr += u2r * u2r - u2i * u2i; pi += 2.0 * u2r * u2i
    Lmean = 0.25 * Lsum; phase = 0.25 * math.atan2(pi, pr)
    out_arm[0] = Lmean * math.cos(phase); out_arm[1] = Lmean * math.sin(phase)


@nb.njit(cache=True, parallel=True, fastmath=True)
def _bragg_smooth_batch_nb(Ls, Ds, z_aps, rap, finite_cone, phi0, steps,
                           ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    n = Ls.shape[0]
    arms = np.empty((n, 2))
    for i in nb.prange(n):
        _bragg_smooth_one(Ls[i], Ds[i], z_aps[i], rap, finite_cone, phi0, steps,
                          ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, arms[i])
    return arms


def spot_moments_smooth_from_spec(spec: list[tuple], X: np.ndarray, settings: list[dict],
                                  px=None, half=None, ld: float = 48.0, tangent_method: str = "finite") -> np.ndarray:
    """Deduplicated smooth boundary-clamped blank spot moments: returns (N, S, 3)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N, S = X.shape[0], len(settings)
    L_list, D_list, ap_list, inv_list = [], [], [], []
    offset = 0
    for st in settings:
        live = _live_cols_l3(spec, st, kind="spot")
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64); inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, _ = eu.encode_LD_batch(spec, X[ix], [st], default_lens=1.0)
        L_list.append(Ls); D_list.append(Ds); ap_list.append(aps)
        inv_list.append(offset + inv)
        offset += len(ix)
    if tangent_method not in ("finite", "variational"):
        raise ValueError("Unknown source tangent method")
    kernel = _spot_moments_smooth_batch_nb if tangent_method == "finite" else _spot_moments_variational_batch_nb
    raw = kernel(
        np.concatenate(L_list, axis=0), np.concatenate(D_list, axis=0), np.concatenate(ap_list, axis=0),
        float(eu.RAP_NOM), float(eu.SIG_S_NOM), float(eu.SIG_E_NOM), float(eu.DE_GL_ORACLE),
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        0.12, float(ld), 0.2, 4e-3,
    )
    out = raw[np.stack(inv_list, axis=1)]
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


def bragg_smooth_from_spec(spec: list[tuple], X: np.ndarray, settings: list[dict],
                           finite_cone: bool = True, ld: float = 48.0) -> np.ndarray:
    """Deduplicated smooth boundary-clamped Bragg arm vector [m]: returns (N, S) complex."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N = X.shape[0]
    L_list, D_list, ap_list, inv_list = [], [], [], []
    offset = 0
    for st in settings:
        live = _live_cols_l3(spec, st, kind="bragg")
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64); inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, _ = eu.encode_LD_batch(spec, X[ix], [st], default_lens=1.0)
        L_list.append(Ls); D_list.append(Ds); ap_list.append(aps)
        inv_list.append(offset + inv)
        offset += len(ix)
    arms = _bragg_smooth_batch_nb(
        np.concatenate(L_list, axis=0), np.concatenate(D_list, axis=0), np.concatenate(ap_list, axis=0),
        float(eu.RAP_NOM), bool(finite_cone),
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), 0.2, 4e-3,
    )
    raw = arms[:, 0] + 1j * arms[:, 1]
    return raw[np.stack(inv_list, axis=1)]


@nb.njit(cache=True, fastmath=True)
def _illum_map_at_spec(L, D, z_ap, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    cm0 = eu.CM_NOM
    M0c, ra_a, rb_a, cs_a, sn_a = ns._paraxial_source_to_zconst_and_ap(
        L, z_ap, cm0, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
    )
    et = 1e-6
    px = np.zeros(5); py = np.zeros(5); pxp = np.zeros(5); pyp = np.zeros(5)
    px[1] = et * M0c[0, 2]; py[1] = et * M0c[1, 2]; pxp[1] = et * M0c[2, 2]; pyp[1] = et * M0c[3, 2]
    px[2] = -px[1]; py[2] = -py[1]; pxp[2] = -pxp[1]; pyp[2] = -pyp[1]
    px[3] = et * M0c[0, 3]; py[3] = et * M0c[1, 3]; pxp[3] = et * M0c[2, 3]; pyp[3] = et * M0c[3, 3]
    px[4] = -px[3]; py[4] = -py[3]; pxp[4] = -pxp[3]; pyp[4] = -pyp[3]
    _trace_mag_smooth(L, D, px, py, pxp, pyp, eu.Z_CONST, eu.Z_SPEC, cm0, ld, df, hmax)
    x0 = px[0]; y0 = py[0]; xp0 = pxp[0]; yp0 = pyp[0]
    s00 = (px[1] - px[2]) / (2.0 * et); s10 = (py[1] - py[2]) / (2.0 * et)
    s20 = (pxp[1] - pxp[2]) / (2.0 * et); s30 = (pyp[1] - pyp[2]) / (2.0 * et)
    s01 = (px[3] - px[4]) / (2.0 * et); s11 = (py[3] - py[4]) / (2.0 * et)
    s21 = (pxp[3] - pxp[4]) / (2.0 * et); s31 = (pyp[3] - pyp[4]) / (2.0 * et)
    det = s00 * s11 - s01 * s10
    idet = 1.0 / det if abs(det) > 1e-30 else 0.0
    isp00 = s11 * idet; isp01 = -s01 * idet
    isp10 = -s10 * idet; isp11 = s00 * idet
    a00 = s20 * isp00 + s21 * isp10; a01 = s20 * isp01 + s21 * isp11
    a10 = s30 * isp00 + s31 * isp10; a11 = s30 * isp01 + s31 * isp11
    return x0, y0, xp0, yp0, a00, a01, a10, a11, isp00, isp01, isp10, isp11, abs(rb_a)


@nb.njit(cache=True, fastmath=True)
def _grating_cells_one(L, D, z_ap, pts, npt, area_quad, phi0, steps,
                       ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out):
    x0, y0, xp0, yp0, a00, a01, a10, a11, _i00, _i01, _i10, _i11, _rb = _illum_map_at_spec(
        L, D, z_ap, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax
    )
    cm0 = eu.CM_NOM
    if area_quad:
        off = GRATING_OPEN_M / (2.0 * math.sqrt(3.0))
        ox = np.array([-off, -off, off, off])
        oy = np.array([-off, off, -off, off])
        K = 4 * npt
        rx = np.empty(K); ry = np.empty(K); rxp = np.empty(K); ryp = np.empty(K)
        for k in range(npt):
            cx = pts[k, 0]; cy = pts[k, 1]
            for q in range(4):
                idx = 4 * k + q
                xx = cx + ox[q]; yy = cy + oy[q]
                dx = xx - x0; dy = yy - y0
                rx[idx] = xx; ry[idx] = yy
                rxp[idx] = xp0 + a00 * dx + a01 * dy
                ryp[idx] = yp0 + a10 * dx + a11 * dy
        _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
        for k in range(npt):
            out[k, 0] = 0.25 * (rx[4 * k] + rx[4 * k + 1] + rx[4 * k + 2] + rx[4 * k + 3])
            out[k, 1] = 0.25 * (ry[4 * k] + ry[4 * k + 1] + ry[4 * k + 2] + ry[4 * k + 3])
    else:
        rx = np.empty(npt); ry = np.empty(npt); rxp = np.empty(npt); ryp = np.empty(npt)
        for k in range(npt):
            xx = pts[k, 0]; yy = pts[k, 1]
            dx = xx - x0; dy = yy - y0
            rx[k] = xx; ry[k] = yy
            rxp[k] = xp0 + a00 * dx + a01 * dy
            ryp[k] = yp0 + a10 * dx + a11 * dy
        _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
        for k in range(npt):
            out[k, 0] = rx[k]; out[k, 1] = ry[k]


@nb.njit(cache=True, parallel=True, fastmath=True)
def _grating_cells_batch_nb(Ls, Ds, z_aps, pts_arr, npts_arr, area_quad,
                            phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    n = Ls.shape[0]
    Kmax = pts_arr.shape[1]
    out = np.zeros((n, Kmax, 2))
    for i in nb.prange(n):
        if npts_arr[i] > 0:
            _grating_cells_one(
                Ls[i], Ds[i], z_aps[i], pts_arr[i], npts_arr[i], area_quad,
                phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out[i],
            )
    return out


def _live_cols_l3(spec: list[tuple], st: dict, kind: str = "spot") -> list[int]:
    """Exact active parameter columns for a setting, exploiting L3 sparsity for fast FD Jacobians."""
    lens = st.get("lens", {})
    defl = st.get("deflector", {})
    if kind == "current":

        return [
            j for j, (n, k, *_) in enumerate(spec)
            if n == "c2_aperture"
            or (n in ("c1_lens", "c2_lens", "c3_lens") and lens.get(n, 1.0) != 0.0)
        ]
    return [
        j for j, (n, k, *_) in enumerate(spec)
        if n == "c2_aperture"
        or (n in LENSES_ALL and lens.get(n, 1.0) != 0.0)
        or (n in DEFLECTORS_ALL and any(defl.get(n, (0.0, 0.0))))
    ]


def log_current_from_spec(spec: list[tuple], X: np.ndarray, settings: list[dict]) -> np.ndarray:
    """Deduplicated exact beam current log(omega) batch predictor: returns (N, S)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N = X.shape[0]
    L_list, ap_list, inv_list = [], [], []
    offset = 0
    for st in settings:
        live = _live_cols_l3(spec, st, kind="current")
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64)
            inv = np.zeros(N, dtype=np.int64)
        Ls, _, aps, _ = eu.encode_LD_batch(spec, X[ix], [st], default_lens=1.0)
        L_list.append(Ls); ap_list.append(aps)
        inv_list.append(offset + inv)
        offset += len(ix)
    raw = eu.log_current_batch(np.concatenate(L_list, axis=0), np.concatenate(ap_list, axis=0))
    return raw[np.stack(inv_list, axis=1)]


def grating_cells_from_spec(
    spec: list[tuple],
    X: np.ndarray,
    settings: list[dict],
    points_list: list[np.ndarray],
    area_quad: bool = True,
    ld: float = 40.0,
) -> np.ndarray:
    """Deduplicated exact Numba L3 grating cell centroids: returns (N, S, Kmax, 2)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N, S = X.shape[0], len(settings)
    Kmax = max(len(p) for p in points_list)
    L_list, D_list, ap_list, pts_list, npts_list, inv_list = [], [], [], [], [], []
    offset = 0
    for st, pts in zip(settings, points_list):
        live = _live_cols_l3(spec, st, kind="grating")
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64)
            inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, _ = eu.encode_LD_batch(spec, X[ix], [st], default_lens=1.0)
        m = len(ix)
        p_pad = np.zeros((m, Kmax, 2), dtype=np.float64)
        p_pad[:, :len(pts), :] = pts[None, :, :]
        L_list.append(Ls); D_list.append(Ds); ap_list.append(aps)
        pts_list.append(p_pad)
        npts_list.append(np.full(m, len(pts), dtype=np.int64))
        inv_list.append(offset + inv)
        offset += m
    raw = _grating_cells_batch_nb(
        np.concatenate(L_list, axis=0),
        np.concatenate(D_list, axis=0),
        np.concatenate(ap_list, axis=0),
        np.concatenate(pts_list, axis=0),
        np.concatenate(npts_list, axis=0),
        bool(area_quad),
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), 0.2, 4e-3,
    )
    return raw[np.stack(inv_list, axis=1)]


def _cell_u_radii(spec: list[tuple], x_est: np.ndarray, st: dict, xs_all: np.ndarray) -> np.ndarray:
    """Compute max normalized C2-aperture radius |u| across the 4 corners of each grating cell."""
    Ls, Ds, aps, _ = eu.encode_LD_batch(spec, x_est[None], [st], default_lens=1.0)
    x0, y0, _, _, _, _, _, _, isp00, isp01, isp10, isp11, abs_rb = _illum_map_at_spec(
        Ls[0], Ds[0], float(aps[0]), eu.PHI0, eu.STEPS,
        eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT, 40.0, 0.2, 4e-3,
    )
    corners_off = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]) * l1.P
    all_c = (xs_all[:, None, :] + corners_off[None, :, :]).reshape(-1, 2)
    dx = all_c[:, 0] - x0
    dy = all_c[:, 1] - y0
    tx = isp00 * dx + isp01 * dy
    ty = isp10 * dx + isp11 * dy
    u_rad = (abs_rb / eu.RAP_NOM) * np.hypot(tx, ty)
    return u_rad.reshape(len(xs_all), 4).max(axis=1)


def stage0_current_settings() -> tuple[list[dict], list[tuple[int, int, str]]]:
    """20 ultra-fast beam_current_A probes (16 UP grid + 4 paired DOWN shots for c1 & c2)."""
    base = dict(BASE_OFF)
    settings = []

    for c1 in (0.0, 0.4, 0.8, 1.15, 1.5, 1.9):
        settings.append({"lens": full_lens_dict({**base, "c1_lens": c1, "c2_lens": 0.0}),
                         "deflector": {}, "down": [], "kind": "s0_curr"})

    for c1 in (0.0, 0.4, 0.8, 1.15, 1.5, 1.9):
        settings.append({"lens": full_lens_dict({**base, "c1_lens": c1, "c2_lens": 1.0}),
                         "deflector": {}, "down": [], "kind": "s0_curr"})

    for c2 in (0.5, 1.4, 1.85):
        settings.append({"lens": full_lens_dict({**base, "c1_lens": 0.0, "c2_lens": c2}),
                         "deflector": {}, "down": [], "kind": "s0_curr"})

    settings.append({"lens": full_lens_dict({**base, "c1_lens": 1.0, "c2_lens": 0.5}),
                     "deflector": {}, "down": [], "kind": "s0_curr"})


    pair_specs = [
        (3, "c1_lens"),
        (10, "c1_lens"),
        (13, "c2_lens"),
        (9, "c2_lens"),
    ]
    pairs = []
    for idx_up, lname in pair_specs:
        st_up = settings[idx_up]
        idx_dn = len(settings)
        settings.append({"lens": dict(st_up["lens"]), "deflector": {}, "down": [lname], "kind": "s0_curr_dn"})
        pairs.append((idx_up, idx_dn, lname))
    return settings, pairs


def collect_stage0_currents(col) -> tuple[list[dict], list[tuple[dict, dict, str]]]:
    s0_sets, pair_idx = stage0_current_settings()
    rows = []
    for st in s0_sets:
        st_used, snap = acquire_l3(col, st["lens"], {}, st["down"], False, 1e-6, 16)
        I_A = float(snap["beam_current_A"]) if (snap is not None and snap.get("beam_current_A", 0.0) > 0.0) else None
        rows.append({
            "kind": st["kind"],
            "frame_id": snap.get("_replay_frame_id") if snap is not None else None,
            "setting": st_used,
            "beam_current_A": I_A,
            "blank": None,
            "bragg": None,
            "cells": None,
        })
    curr_pairs = []
    for iu, idn, lname in pair_idx:
        if rows[iu]["beam_current_A"] is not None and rows[idn]["beam_current_A"] is not None:
            curr_pairs.append((rows[iu], rows[idn], lname))
    return rows, curr_pairs


def prefit_stage0(spec: list[tuple], rows: list[dict], curr_pairs: list[tuple],
                  *, return_info: bool = False, record=None, current_noise_sigma: float = 0.0):
    """Deterministic branch-aware current search, without truth or later-stage data."""
    from pipeline.v2.upstream_search import search_upstream, signed_branch_classifier
    search_options = {}
    if current_noise_sigma != 0.0:
        search_options["current_noise_sigma"] = current_noise_sigma
    result = search_upstream(spec, rows, curr_pairs, log_current_from_spec,
                             branch_labels=signed_branch_classifier(spec, rows), retry_inadequate=True, **search_options)
    z0 = result.pop("z")


    nominal = result["candidates"][0]
    result["search_selected"] = result["selected"]
    nominal_ok = (nominal["current_standardized_rms"] <= 5 and
                  nominal["pair_standardized_rms"] <= 5)
    if nominal_ok:
        z0 = np.zeros(len(spec))
        z0[result["upstream_columns"]] = nominal["z_sub"]
        result["selected"] = nominal
        result["current_gate_passed"] = True
    result["selection"] = "retain_adequate_nominal_else_search"
    result["retained_nominal"] = bool(nominal_ok)
    if record is not None:
        record(result)
    if not result["current_gate_passed"]:
        raise RuntimeError("Stage 0 current model failed its observable adequacy gate; "
                           "refusing adaptive acquisition from an inconsistent fit")
    return (z0, result) if return_info else z0


def _select_safe_gun_amp(spec: list[tuple], x_est: np.ndarray, lcmd: dict, axis: int,
                         try_amps=(4.5, 3.8, 3.2, 2.5, 2.0, 1.5, 1.0, 0.6)) -> float:
    """Pick largest safe gun_deflector amplitude whose spot stays well inside the camera."""
    st0 = {"lens": full_lens_dict(lcmd), "deflector": {}, "down": []}
    for amp in try_amps:
        xy = (amp, 0.0) if axis == 0 else (0.0, amp)
        st = {**st0, "deflector": {"gun_deflector": xy}}
        pred = ns.spot_moments_from_spec(spec, x_est[None], [st])[0, 0]
        r_m = math.exp(pred[2])
        if max(abs(pred[0]), abs(pred[1])) + 1.35 * r_m < 0.78 * HALF_CAM and r_m < 0.35 * HALF_CAM:
            return float(amp)
    return 0.5


def stage1_settings(spec: list[tuple], x0: np.ndarray) -> list[dict]:
    """~66 blank probes: 10 adaptive nonlinear gun probes + 48 isolated prefix + 8 crossed/condenser probes."""
    out = []

    gun_combos = [
        (0.0, 0.0, 0, (4.5, 3.8, 3.0, 2.2, 1.5)),
        (0.0, 0.0, 1, (4.5, 3.8, 3.0, 2.2, 1.5)),
        (0.0, 1.0, 0, (4.5, 3.5, 2.5, 1.8, 1.2)),
        (0.0, 1.0, 1, (4.5, 3.5, 2.5, 1.8, 1.2)),
        (1.0, 0.0, 0, (4.5, 3.5, 2.5, 1.8, 1.2)),
        (1.0, 0.0, 1, (4.5, 3.5, 2.5, 1.8, 1.2)),
        (1.0, 1.0, 0, (4.5, 3.5, 2.5, 1.8, 1.2)),
        (1.0, 1.0, 1, (3.5, 2.5, 1.8, 1.2, 0.8)),
        (1.5, 0.5, 0, (4.5, 3.5, 2.5, 1.8, 1.2)),
        (0.5, 0.5, 1, (4.5, 3.5, 2.5, 1.8, 1.2)),
    ]
    for c1, c2, axis, amps in gun_combos:
        lcmd = full_lens_dict({**ALL_ZERO, "c1_lens": c1, "c2_lens": c2})
        amp = _select_safe_gun_amp(spec, x0, lcmd, axis, try_amps=amps)
        xy = (amp, 0.0) if axis == 0 else (0.0, amp)
        out.append({"lens": lcmd, "deflector": {"gun_deflector": xy}, "down": [],
                    "kind": "s1_gun", "use_radius": True, "use_finite": True})


    down_lenses = ["c3_lens", "mini_condenser", "objective_lens",
                   "diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]
    for n in down_lenses:
        for v in (0.3, 0.65, 1.0, 1.35):
            out.append({"lens": full_lens_dict({**BASE_OFF, n: v}), "deflector": {}, "down": [],
                        "kind": "s1_axial", "use_radius": True, "use_finite": True})
    for n in down_lenses:
        if n == "c3_lens":
            continue
        amp = 0.5 if n == "objective_lens" else 4.0
        for v in (0.45, 0.8):
            out.append({"lens": full_lens_dict({**BASE_OFF, n: v}),
                        "deflector": {"beam_deflector_upper": (amp, 0.0)}, "down": [],
                        "kind": "s1_tilted", "use_radius": True, "use_finite": True})
    for dn in ("beam_deflector_upper", "beam_deflector_lower", "image_deflector_upper", "image_deflector_lower"):
        for ld in ({}, {"diffraction_lens": 0.5}):
            out.append({"lens": full_lens_dict({**BASE_OFF, **ld}),
                        "deflector": {dn: (6.0, 0.0)}, "down": [],
                        "kind": "s1_defl", "use_radius": True, "use_finite": True})


    for c3v, miniv, axis in ((1.0, 0.0, 0), (1.5, 0.0, 1), (1.2, 1.2, 0)):
        lcmd = full_lens_dict({**ALL_ZERO, "c3_lens": c3v, "mini_condenser": miniv})
        amp = _select_safe_gun_amp(spec, x0, lcmd, axis, try_amps=(3.0, 2.2, 1.6, 1.2, 0.8))
        xy = (amp, 0.0) if axis == 0 else (0.0, amp)
        out.append({"lens": lcmd, "deflector": {"gun_deflector": xy}, "down": [],
                    "kind": "s1_gun", "use_radius": True, "use_finite": True})
    out.append({"lens": full_lens_dict({**BASE_OFF, "c3_lens": 1.0, "mini_condenser": 1.3}),
                "deflector": {"beam_deflector_upper": (4.0, 0.0)}, "down": [],
                "kind": "s1_tilted", "use_radius": True, "use_finite": True})


    for c1, c2, dl in ((0.0, 0.0, 0.0), (0.6, 0.0, 0.5), (0.0, 1.0, 0.5), (1.4, 0.6, 0.5)):
        lcmd = full_lens_dict({**ALL_ZERO, "c1_lens": c1, "c2_lens": c2, "diffraction_lens": dl})
        out.append({"lens": lcmd, "deflector": {}, "down": [],
                    "kind": "s1_cond_rad", "use_radius": True, "use_finite": True})
    return out


def collect_blank_rows_l3(col, settings: list[dict], exposure_s: float = 3e-5, binning: int = 4, *, neural_frames=None) -> list[dict]:
    rows = []
    for st in settings:
        exp_i = float(st.get("exposure_s", exposure_s))
        st_used, snap = acquire_l3(col, st["lens"], st.get("deflector", {}), st.get("down", ()), False, exp_i, binning)
        if snap is None:
            continue
        if neural_frames is not None:
            from experimental.neural_start import capture
            capture(neural_frames, st_used, snap, exp_i)
        frame = CameraFrame.from_snapshot(snap)
        stats = frame.blank()
        obs = stats["blank"]
        px = frame.pixel_m
        obs_original = None if obs is None else obs.copy()
        rejection_reasons = []
        pred_r_m = st.get("pred_r_m")
        if obs is not None and pred_r_m is not None and pred_r_m > 0.0:
            r_obs_m = math.exp(obs[2])
            if r_obs_m > 2.2 * pred_r_m or r_obs_m < 0.45 * pred_r_m:
                obs = None
                rejection_reasons.append({"reason": "radius_prediction_guard"})
        rad_px = math.exp(obs[2]) / px if obs is not None else 0.0
        use_r = bool(st.get("use_radius", True)) and (rad_px >= 1.5)
        I_A = float(snap["beam_current_A"]) if snap.get("beam_current_A", 0.0) > 0.0 else None
        rows.append({
            "kind": st["kind"],
            "frame_id": snap.get("_replay_frame_id"),
            "setting": st_used,
            **stats,
            "blank": obs,
            "blank_original": obs_original,
            "rejections": rejection_reasons,
            "bragg": None,
            "cells": None,
            "beam_current_A": I_A,
            "use_radius": use_r,
            "use_finite": True,
        })
        if st["kind"] == "s1_gun":
            from pipeline.v2.gun_model_validation import raw_gun_image_statistics
            rows[-1]["gun_sampling"] = raw_gun_image_statistics(frame.image, px, max(frame.electrons, 1.0), MAX_SIM_ELECTRONS)

    return rows


def objective_start_l3(rows: list[dict], spec: list[tuple]) -> np.ndarray | None:
    """Resolve objective_lens half-turn (pi) Larmor rotation ambiguity from isolated tilted spots."""
    centre = np.array([s[2] for s in spec], float)
    prior = np.array([s[3] for s in spec], float)
    lower = np.array([s[4] for s in spec], float)
    upper = np.array([s[5] for s in spec], float)
    cols = _spec_cols(spec)
    if ("objective_lens", "gain") not in cols:
        return None
    drives, angles = [], []
    for r in rows:
        if r.get("blank") is None or r["setting"]["down"]:
            continue
        defl = r["setting"]["deflector"]
        kick = defl.get("beam_deflector_upper")
        if not kick or not kick[0] or kick[1] or len(defl) != 1:
            continue
        lens = r["setting"]["lens"]
        if any(lens.get(n, 0.0) != 0.0 for n in LENSES_ALL if n not in ("c1_lens", "c2_lens", "objective_lens")):
            continue
        x, y = r["blank"][:2]
        if math.hypot(x, y) < 3.0 * r["px"]:
            continue
        drives.append(float(lens.get("objective_lens", 0.0)))
        angles.append(math.atan2(y, x))
    if 0.0 not in drives or len(set(drives)) < 3:
        return None
    i_w = cols[("objective_lens", "half_width_mm")]
    i_g = cols[("objective_lens", "gain")]
    st_nom = fs.Setting({}, {n: float(n == "objective_lens") for n in fs.LENSES}, {}, 0.0)
    phase = fs._chi_nb(st_nom.L, st_nom.cm, fs.D["deflectors"]["beam_deflector_upper"]["z"], fs.ZCAM)
    drives_a, angles_a = np.array(drives), np.array(angles)
    offset = np.angle(np.exp(2j * angles_a[drives_a == 0.0]).mean()) / 2.0
    idx = [i_g, i_w]
    lim_lo = float(np.prod(1.0 + lower[idx] * prior[idx] / centre[idx]))
    lim_hi = float(np.prod(1.0 + upper[idx] * prior[idx] / centre[idx]))
    factors = np.linspace(lim_lo, lim_hi, 1001)
    loss = np.mean(np.sin(angles_a - offset - phase * factors[:, None] * drives_a) ** 2, axis=1)
    factor = float(factors[int(np.argmin(loss))])
    z_out = np.zeros(len(spec))
    z_out[i_w] = np.clip((factor - 1.0) * centre[i_w] / prior[i_w], lower[i_w], upper[i_w])
    z_out[i_g] = np.clip(
        (factor / (1.0 + z_out[i_w] * prior[i_w] / centre[i_w]) - 1.0) * centre[i_g] / prior[i_g],
        lower[i_g], upper[i_g],
    )
    return z_out


def select_bragg_settings_l3(spec: list[tuple], x_est: np.ndarray, max_settings: int = 15,
                             *, bragg_anchor: bool = False, relay_pairs: bool = False, reserve_ruler: bool = False) -> list[dict]:
    if max_settings <= 0:
        return []

    pairs = [
        ("diffraction_lens", "intermediate_lens"),
        ("diffraction_lens", "projector_lens_1"),
        ("diffraction_lens", "projector_lens_2"),
        ("intermediate_lens", "projector_lens_1"),
        ("intermediate_lens", "projector_lens_2"),
        ("projector_lens_1", "projector_lens_2"),
    ]
    primary, secondary = [], []
    for n1, n2 in pairs:
        grid = [(v1, v2) for v1 in (0.35, 0.5, 0.65) for v2 in (0.45, 0.7, 0.95, 1.2, 1.45)]
        ss = [{"lens": full_lens_dict({**BASE_OFF, n1: v1, n2: v2}), "deflector": {}, "down": []} for v1, v2 in grid]
        arms = ns.bragg_from_spec(spec, x_est[None], ss, finite_cone=False)[0]
        beams = ns.spot_moments_from_spec(spec, x_est[None], ss, ld=32.0)[0]
        cands = []
        for i, st in enumerate(ss):
            arm_px = abs(arms[i]) / PX4
            rad_px = math.exp(beams[i, 2]) / PX4
            if 95.0 <= arm_px <= 355.0 and rad_px < 0.17 * arm_px and arm_px + 2.6 * rad_px < 440.0 and rad_px >= 1.0:
                cands.append((i, arm_px, rad_px))
        if not cands:
            continue
        fin = ns.bragg_from_spec(spec, x_est[None], [ss[c[0]] for c in cands], finite_cone=True)[0]
        scored = []
        for k, (i, arm_c, rad_px) in enumerate(cands):
            arm_f = abs(fin[k]) / PX4
            nl_rel = abs(fin[k] - arms[i]) / max(abs(arms[i]), 1e-12)
            if nl_rel > 0.08 or not (95.0 <= arm_f <= 355.0) or arm_f + 2.6 * rad_px > 440.0:
                continue
            q = (arm_f / max(rad_px, 3.0)) / (1.0 + 15.0 * nl_rel)
            scored.append((q, ss[i], n1, n2))
        scored.sort(key=lambda t: -t[0])
        if scored:
            primary.append(scored[0])
            v0 = scored[0][1]["lens"]
            for alt in scored[1:]:
                va = alt[1]["lens"]
                if abs(v0[n2] - va[n2]) >= 0.35 or abs(v0[n1] - va[n1]) >= 0.2:
                    secondary.append(alt)
                    break


    extra_specs = [
        ("obj_dl",  lambda v1, v2: {**BASE_OFF, "objective_lens": v1, "diffraction_lens": v2},
                    [(v1, v2) for v1 in (0.6, 0.85, 1.05, 1.25) for v2 in (0.35, 0.55, 0.75, 1.0, 1.25)]),
        ("obj_il",  lambda v1, v2: {**BASE_OFF, "objective_lens": v1, "intermediate_lens": v2},
                    [(v1, v2) for v1 in (0.65, 0.9, 1.15) for v2 in (0.45, 0.75, 1.05, 1.3)]),
        ("obj_p1",  lambda v1, v2: {**BASE_OFF, "objective_lens": v1, "projector_lens_1": v2},
                    [(v1, v2) for v1 in (0.65, 0.9, 1.15) for v2 in (0.45, 0.75, 1.05, 1.3)]),
        ("obj_p2",  lambda v1, v2: {**BASE_OFF, "objective_lens": v1, "projector_lens_2": v2},
                    [(v1, v2) for v1 in (0.65, 0.9, 1.15) for v2 in (0.5, 0.85, 1.2, 1.5)]),
        ("up_obj",  lambda v1, v2: {**BASE_OFF, "c3_lens": 0.8, "mini_condenser": 1.0, "objective_lens": v1, "diffraction_lens": v2},
                    [(v1, v2) for v1 in (0.7, 0.95, 1.15) for v2 in (0.45, 0.7, 1.0, 1.25)]),
        ("up_p1",   lambda v1, v2: {**BASE_OFF, "c3_lens": v1, "mini_condenser": 1.2, "projector_lens_1": v2},
                    [(v1, v2) for v1 in (0.5, 1.0) for v2 in (0.4, 0.65, 0.9, 1.2)]),
        ("mini_di", lambda v1, v2: {**BASE_OFF, "mini_condenser": 1.2, "diffraction_lens": v1, "intermediate_lens": v2},
                    [(v1, v2) for v1 in (0.35, 0.55) for v2 in (0.5, 0.8, 1.15)]),
    ]
    extra_chosen = []
    for tag, fn, grid in extra_specs:
        ss = [{"lens": full_lens_dict(fn(v1, v2)), "deflector": {}, "down": []} for v1, v2 in grid]
        arms = ns.bragg_from_spec(spec, x_est[None], ss, finite_cone=False)[0]
        beams = ns.spot_moments_from_spec(spec, x_est[None], ss, ld=32.0)[0]
        cands = []
        for i, st in enumerate(ss):
            arm_px = abs(arms[i]) / PX4
            rad_px = math.exp(beams[i, 2]) / PX4
            if 95.0 <= arm_px <= 355.0 and rad_px < 0.17 * arm_px and arm_px + 2.6 * rad_px < 440.0 and rad_px >= 0.8:
                cands.append((i, arm_px, rad_px))
        if not cands:
            continue
        fin = ns.bragg_from_spec(spec, x_est[None], [ss[c[0]] for c in cands], finite_cone=True)[0]
        best = None
        for k, (i, arm_c, rad_px) in enumerate(cands):
            arm_f = abs(fin[k]) / PX4
            nl_rel = abs(fin[k] - arms[i]) / max(abs(arms[i]), 1e-12)
            if nl_rel > 0.10 or not (95.0 <= arm_f <= 355.0) or arm_f + 2.6 * rad_px > 440.0:
                continue
            q = (arm_f / max(rad_px, 3.0)) / (1.0 + 12.0 * nl_rel)
            if best is None or q > best[0]:
                best = (q, ss[i], tag)
        if best is not None:
            extra_chosen.append(best)

    primary.sort(key=lambda t: -t[0])
    extra_chosen.sort(key=lambda t: -t[0])
    secondary.sort(key=lambda t: -t[0])


    chosen = [{**st, "kind": "bragg"} for _, st, *_ in primary]
    if relay_pairs:
        from experimental import relay_geometry


        views = relay_geometry.sharpest(spec, x_est, PX4)
        def active_relays(st):
            return tuple(n for n in relay_geometry.NAMES if st["lens"][n])
        covered = {active_relays(st) for st in views}
        chosen = views + [st for st in chosen if active_relays(st) not in covered]
    chosen.extend([{**st, "kind": "bragg"} for _, st, *_ in extra_chosen])
    rem = max_settings - len(chosen)
    if rem > 0:
        extra = [{**st, "kind": "bragg"} for _, st, *_ in secondary[:rem]]
        if relay_pairs or reserve_ruler:

            for st in extra[-2:]:
                st["relay_secondary"] = True
        chosen.extend(extra)
        if bragg_anchor and secondary:


            from experimental import bragg_anchor as anchor
            if anchor.visible(spec, x_est, PX4):
                chosen[-1] = anchor.setting()
    return chosen[:max_settings]


def collect_bragg_rows_l3(col, settings: list[dict]) -> list[dict]:
    rows = []
    for st in settings:
        st_used, snap = acquire_l3(col, st["lens"], {}, st.get("down", ()), True, 2e-4, 4)
        if snap is None:
            continue
        frame = CameraFrame.from_snapshot(snap)
        try:
            obs = frame.diffraction()
        except ValueError:
            continue
        rows.append({
            "kind": "bragg",
            "frame_id": snap.get("_replay_frame_id"),
            "setting": st_used,
            "blank": None,
            "bragg": obs,
            "cells": None,
            "beam_current_A": float(snap["beam_current_A"]) if snap.get("beam_current_A", 0.0) > 0.0 else None,
            "px": frame.pixel_m,
        })
    return rows


def select_deflected_blanks_l3(spec: list[tuple], x_est: np.ndarray, H_cur: np.ndarray, count: int = 10) -> list[dict]:
    """A-optimal greedy selection over clean (<0.06 px) multi-lens deflected blank spots (bdu/bdl/idu/idl/gd)."""
    sig0 = np.array([s[3] for s in spec], float)
    pool = []


    beam_combos = [
        {"mini_condenser": 1.4},
        {"mini_condenser": 1.4, "diffraction_lens": 0.65},
        {"c3_lens": 1.1, "mini_condenser": 1.3},
        {"c3_lens": 1.1, "mini_condenser": 1.2, "diffraction_lens": 0.6},
        {"c3_lens": 0.8, "mini_condenser": 1.5, "diffraction_lens": 0.5},
        {"c3_lens": 1.4, "diffraction_lens": 0.5},
        {"c3_lens": 1.2, "mini_condenser": 1.6},
    ]

    img_combos = [
        {"diffraction_lens": 0.75},
        {"intermediate_lens": 0.75},
        {"projector_lens_1": 0.75},
        {"projector_lens_2": 0.85},
    ]

    gun_combos = [
        {**ALL_ZERO, "c1_lens": 0.0, "c2_lens": 0.0, "c3_lens": 1.3, "diffraction_lens": 0.5},
        {**ALL_ZERO, "c1_lens": 0.8, "c2_lens": 0.5, "c3_lens": 1.1},
        {**ALL_ZERO, "c1_lens": 0.0, "c2_lens": 0.8, "c3_lens": 1.2, "mini_condenser": 1.2},
        {**ALL_ZERO, "c1_lens": 0.0, "c2_lens": 0.0, "c3_lens": 1.4, "mini_condenser": 1.4},
    ]

    def _add_to_pool(combos, defl_names, base_dict, max_amp=5.0):
        base_sets = [{"lens": full_lens_dict({**base_dict, **ld}), "deflector": {}, "down": []} for ld in combos]
        b0 = spot_moments_smooth_from_spec(spec, x_est[None], base_sets, ld=36.0)[0]
        for i, ld in enumerate(combos):
            r_px = math.exp(b0[i, 2]) / PX4
            if not (1.5 <= r_px <= 55.0):
                continue
            lcmd = base_sets[i]["lens"]
            for dn in defl_names:
                st1 = {"lens": lcmd, "deflector": {dn: (1.0, 0.0)}, "down": []}
                b1 = spot_moments_smooth_from_spec(spec, x_est[None], [st1], ld=36.0)[0, 0]
                disp1 = float(math.hypot(b1[0], b1[1]))
                if disp1 < 1e-6:
                    continue
                amp = min(max_amp, max(0.25, (0.32 * HALF_CAM - 1.35 * r_px * PX4) / disp1))
                st_a = {"lens": lcmd, "deflector": {dn: (round(amp, 3), 0.0)}, "down": []}
                ba = spot_moments_smooth_from_spec(spec, x_est[None], [st_a], ld=36.0)[0, 0]
                ra = math.exp(ba[2])
                if max(abs(ba[0]), abs(ba[1])) + 1.55 * ra > 0.70 * HALF_CAM or ra / PX4 > 50.0:
                    continue
                pool.append({
                    **st_a, "kind": "s2b_defl", "use_radius": False, "use_finite": True,
                    "pred_r_m": float(ra),
                })

    _add_to_pool(img_combos, ("image_deflector_upper", "image_deflector_lower"), BASE_OFF, max_amp=4.5)
    _add_to_pool(beam_combos, ("beam_deflector_upper", "beam_deflector_lower"), BASE_OFF, max_amp=5.0)
    for lcmd_raw in gun_combos:
        lcmd = full_lens_dict(lcmd_raw)
        amp = _select_safe_gun_amp(spec, x_est, lcmd, 0, try_amps=(3.2, 2.4, 1.8, 1.3, 0.9))
        st_g = {"lens": lcmd, "deflector": {"gun_deflector": (round(amp, 3), 0.0)}, "down": []}
        bg = spot_moments_smooth_from_spec(spec, x_est[None], [st_g], ld=36.0)[0, 0]
        pool.append({**st_g, "kind": "s2b_defl", "use_radius": False, "use_finite": True,
                     "pred_r_m": float(math.exp(bg[2]))})

    if not pool:
        return []


    h = 2e-4
    npar = len(spec)
    X_fd = np.vstack([x_est, x_est + h * sig0 * np.eye(npar)])
    B_fd = ns.spot_moments_from_spec(spec, X_fd, pool, ld=28.0)
    dC = (B_fd[1:, :, :2] - B_fd[0:1, :, :2]) / h  # (npar, P, 2)
    c_sig = 0.08 * PX4


    non_hyst = np.array([j for j, (_, k, *_) in enumerate(spec) if k != "hysteresis"], int)
    H = H_cur.copy()
    chosen = []
    for _ in range(min(count, len(pool))):
        cov = np.linalg.inv(H)
        cur_sd = float(np.sum(np.sqrt(np.maximum(np.diag(cov)[non_hyst], 1e-30))))
        best_i, best_gain = None, -1.0
        for i in range(len(pool)):
            if i in chosen:
                continue
            Ji = (dC[:, i, :] / c_sig).T  # (2, npar)

            C_Jt = cov @ Ji.T  # (npar, 2)
            S2 = np.eye(2) + Ji @ C_Jt
            d_diag = np.sum((C_Jt @ np.linalg.inv(S2)) * C_Jt, axis=1)
            new_var = np.maximum(np.diag(cov) - d_diag, 1e-30)
            gain = cur_sd - float(np.sum(np.sqrt(new_var[non_hyst])))
            if gain > best_gain:
                best_gain, best_i = gain, i
        if best_i is None:
            break
        chosen.append(best_i)
        Ji = (dC[:, best_i, :] / c_sig).T
        H = H + Ji.T @ Ji
    return [pool[i] for i in chosen]


def _evaluate_grating_candidate_l3(
    spec: list[tuple], x_est: np.ndarray, lens_cmd: dict, defl_cmd: dict,
    binning: int = 2, down: tuple | list = (), u_max: float = 0.84, nmax: int = 4,
) -> dict:
    px = PX1 * binning
    st = {"lens": full_lens_dict(lens_cmd), "deflector": dict(defl_cmd), "down": list(down)}
    idx = np.array([(i, j) for i in range(-nmax, nmax + 1) for j in range(-nmax, nmax + 1)], float)
    xs = (idx + (1.0 + l1.BAR) / 2.0) * l1.P
    u_rad = _cell_u_radii(spec, x_est, st, xs)
    xs_in = xs[u_rad <= u_max]
    if len(xs_in) < 6:
        return {"ok": False, "n_cells": int(len(xs_in)), "reason": "few_disc_cells"}
    K = len(xs_in)
    q_all = np.vstack([xs_in, xs_in + [l1.P / 2.0, 0.0], xs_in + [0.0, l1.P / 2.0]])
    pred = grating_cells_from_spec(spec, x_est[None], [st], [q_all], area_quad=False, ld=32.0)[0, 0]
    c0, cx, cy = pred[:K], pred[K:2 * K], pred[2 * K:]
    Jloc = np.stack([(cx - c0) / (l1.P / 2.0), (cy - c0) / (l1.P / 2.0)], -1)


    arm_b = ns.bragg_from_spec(spec, x_est[None], [st], finite_cone=False, ld=32.0)[0, 0]
    bragg_px = float(abs(arm_b) / px)

    good = 0
    pers, max_cond = [], 0.0
    for k in range(K):
        sv = np.linalg.svd(Jloc[k], compute_uv=False)
        if sv[1] <= 1e-6:
            continue
        cond = sv[0] / sv[1]
        per = sv[1] * l1.P / px
        if cond > 1.38 or per < 9.0:
            continue
        if np.max(np.abs(c0[k])) + sv[0] * 0.7 * l1.P > 0.85 * HALF_CAM:
            continue
        good += 1
        pers.append(per)
        max_cond = max(max_cond, cond)
    med_per = float(np.median(pers)) if pers else 0.0
    bragg_per = bragg_px / max(med_per, 1.0)
    ok = (good >= 6) and (bragg_per <= 0.16) and (max_cond <= 1.42)
    return {
        "ok": ok, "n_cells": good, "med_per_px": med_per,
        "bragg_px": bragg_px, "bragg_per": bragg_per, "max_cond": float(max_cond),
    }


def measure_grating_clean_l3(
    img: np.ndarray, px: float, total_electrons: float,
    spec: list[tuple], x_anchor: np.ndarray, st: dict,
    undeflected: bool, u_max: float = 0.84, nmax: int = 4,
):
    npx = img.shape[0]
    n_sim = min(max(total_electrons, 1.0), MAX_SIM_ELECTRONS)
    scale_w = max(total_electrons / n_sim, 1.0)

    if undeflected:
        try:
            xs, c, counts = l1.measure(img, px)
            if len(xs) >= 4:

                med_n = float(np.median(counts))
                good = (counts >= 0.90 * med_n) & (counts <= 1.15 * med_n)

                if int(good.sum()) >= 14:
                    r_cell = np.linalg.norm(c - np.median(c, axis=0), axis=1)
                    r_lim = float(np.percentile(r_cell[good], 88))
                    good = good & (r_cell <= r_lim + 1e-12)
                if int(good.sum()) >= 4:
                    xs_g, c_g, cnt_g = xs[good], c[good], counts[good]
                    A_loc, _ = l1.local_A(xs_g, c_g)
                    sv = np.linalg.svd(A_loc, compute_uv=False)
                    per_m = np.full(len(xs_g), 0.5 * (sv[0] + sv[1]) * l1.P, dtype=float)
                    n_eff = np.maximum(cnt_g / scale_w, 100.0)
                    shot_m = (0.65 * per_m) / np.sqrt(12.0 * n_eff)
                    return xs_g, c_g, per_m, shot_m
        except Exception:
            pass


    idx = np.array([(i, j) for i in range(-nmax, nmax + 1) for j in range(-nmax, nmax + 1)], float)
    xs_all = (idx + (1.0 + l1.BAR) / 2.0) * l1.P
    u_rad = _cell_u_radii(spec, x_anchor, st, xs_all)

    K = len(xs_all)
    q_all = np.vstack([xs_all, xs_all + [l1.P / 2.0, 0.0], xs_all + [0.0, l1.P / 2.0]])
    pred_a = grating_cells_from_spec(spec, x_anchor[None], [st], [q_all], area_quad=False, ld=40.0)[0, 0]
    c0_a, cx_a, cy_a = pred_a[:K], pred_a[K:2 * K], pred_a[2 * K:]
    Jloc_a = np.stack([(cx_a - c0_a) / (l1.P / 2.0), (cy_a - c0_a) / (l1.P / 2.0)], -1)

    keep, per_keep = [], []
    for k in range(K):
        if u_rad[k] > u_max:
            continue
        sv = np.linalg.svd(Jloc_a[k], compute_uv=False)
        if sv[1] < 1e-6 or sv[0] / sv[1] > 1.38 or sv[1] * l1.P / px < 8.5:
            continue
        corners = np.array([c0_a[k] + Jloc_a[k] @ (np.array(s) * 0.55 * l1.P)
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
        c = c0_a[k].copy()
        Ji = np.linalg.inv(Jloc_a[k])
        w_sum = 0.0
        for _ in range(4):
            r = 0.75 * np.abs(Jloc_a[k]).sum(1).max() * l1.P / px + 2.0
            pc = l1.cam_to_pix(c[None], px, npx)[0]
            c_lo = np.maximum(np.floor(pc - r).astype(int), 0)
            c_hi = np.minimum(np.ceil(pc + r).astype(int), npx - 1)
            cols_g, rows_g = np.meshgrid(np.arange(c_lo[0], c_hi[0] + 1), np.arange(c_lo[1], c_hi[1] + 1))
            cam = l1.pix_to_cam(np.c_[cols_g.ravel(), rows_g.ravel()], px, npx)
            u = (cam - c) @ Ji.T
            w = img[rows_g.ravel(), cols_g.ravel()].astype(float) * np.all(np.abs(u) <= 0.5 * l1.P, 1)
            w_sum = float(w.sum())
            if w_sum <= 0.0:
                break
            c = (w[:, None] * cam).sum(0) / w_sum
        out_c.append(c)
        out_n.append(w_sum)

    out_c = np.array(out_c).reshape(-1, 2)
    out_n = np.array(out_n)
    med_n = np.median(out_n[out_n > 0]) if np.any(out_n > 0) else 0.0
    good = (out_n >= 0.85 * med_n) & (out_n <= 1.18 * med_n)
    for idx_i, k in enumerate(keep):
        if good[idx_i]:
            du = np.linalg.solve(Jloc_a[k], out_c[idx_i] - c0_a[k]) / l1.P
            if np.linalg.norm(du) > 0.30:
                good[idx_i] = False

    n_eff = np.maximum(out_n[good] / scale_w, 100.0)
    per_m = per_keep[good] * px
    shot_m = (0.65 * per_m) / np.sqrt(12.0 * n_eff)
    return xs_all[keep][good], out_c[good], per_m, shot_m


def select_undeflected_grating_steps_l3(
    spec: list[tuple], x_est: np.ndarray, base_l: dict, binning: int, focus_knob: str = "objective_lens",
) -> list[dict]:
    """Choose ~9-10 clean undeflected grating steps around autofocused base_l (supports 4-xover & 3-xover)."""
    settings = []

    for n in ("objective_lens", "diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"):
        v0 = float(base_l[n])
        for sign in (-1.0, +1.0):
            chosen_v = None
            if n == focus_knob:
                deltas = (0.006, 0.004, 0.0025, 0.0015, 0.0008)
            elif n == "objective_lens":
                deltas = (0.015, 0.008, 0.004, 0.002)
            else:
                deltas = (0.06, 0.04, 0.025, 0.015, 0.008)
            for delta in deltas:
                v = round(float(np.clip(v0 * (1.0 + sign * delta), 0.15, 1.95)), 4)
                if abs(v - v0) < 1e-4:
                    continue
                l_try = {**base_l, n: v}
                qt = _evaluate_grating_candidate_l3(spec, x_est, l_try, {}, binning=binning)
                if qt["ok"] and qt["n_cells"] >= 6:
                    chosen_v = v
                    break
            if chosen_v is not None:
                settings.append({"lens": {**base_l, n: chosen_v}, "deflector": {}, "down": [], "kind": "grat_und"})


    for n1, n2 in (("diffraction_lens", "intermediate_lens"), ("projector_lens_1", "projector_lens_2")):
        v1_0, v2_0 = float(base_l[n1]), float(base_l[n2])
        for d in (0.05, 0.035, 0.02, 0.01):
            v1 = round(float(np.clip(v1_0 * (1.0 - d), 0.15, 1.95)), 4)
            v2 = round(float(np.clip(v2_0 * (1.0 + d), 0.15, 1.95)), 4)
            l_try = {**base_l, n1: v1, n2: v2}
            qt = _evaluate_grating_candidate_l3(spec, x_est, l_try, {}, binning=binning)
            if qt["ok"] and qt["n_cells"] >= 6:
                settings.append({"lens": l_try, "deflector": {}, "down": [], "kind": "grat_und"})
                break
    return settings[:10]


def select_deflected_grating_steps_l3(
    spec: list[tuple], x_est: np.ndarray, base_l: dict, binning: int, focus_knob: str = "objective_lens",
) -> list[dict]:
    """Choose ~7-8 safe deflected grating steps (idu, idl, bdu, bdl) anchored by Stage-2.5 fit."""
    settings = []
    step_lens = "intermediate_lens" if focus_knob == "diffraction_lens" else "diffraction_lens"

    for dn, try_amps in (
        ("image_deflector_upper", (1.2, 0.9, 0.65, 0.45, 0.3, 0.2)),
        ("image_deflector_lower", (1.8, 1.4, 1.0, 0.7, 0.45, 0.3)),
    ):
        amp = None
        for a in try_amps:
            qt = _evaluate_grating_candidate_l3(spec, x_est, base_l, {dn: (a, 0.0)}, binning=binning)
            if qt["ok"] and qt["n_cells"] >= 6 and qt["max_cond"] <= 1.40:
                amp = a
                break
        if amp is not None:
            settings.append({"lens": dict(base_l), "deflector": {dn: (amp, 0.0)}, "down": [], "kind": "grat_defl"})
            settings.append({"lens": dict(base_l), "deflector": {dn: (0.0, amp)}, "down": [], "kind": "grat_defl"})
            v0 = float(base_l[step_lens])
            for d in (-0.04, 0.04, -0.025, 0.025, -0.012, 0.012):
                l_try = {**base_l, step_lens: round(float(np.clip(v0 * (1.0 + d), 0.15, 1.95)), 4)}
                qt = _evaluate_grating_candidate_l3(spec, x_est, l_try, {dn: (amp, 0.0)}, binning=binning)
                if qt["ok"] and qt["n_cells"] >= 6:
                    settings.append({"lens": l_try, "deflector": {dn: (amp, 0.0)}, "down": [], "kind": "grat_defl"})
                    break


    return settings


def collect_grating_rows_l3(
    col, settings: list[dict], spec: list[tuple], x_anchor: np.ndarray,
    undeflected: bool, binning: int, exposure_s: float = 0.05,
) -> list[dict]:
    rows = []
    for st in settings:
        st_used, snap = acquire_l3(col, st["lens"], st.get("deflector", {}), st.get("down", ()), True, exposure_s, binning)
        if snap is None:
            continue
        frame = CameraFrame.from_snapshot(snap)
        xs, c, per_m, shot_m = frame.grating(
            measure_grating_clean_l3, spec, x_anchor, st_used, undeflected=undeflected
        )
        if len(xs) >= 4:
            rows.append({
                "kind": st["kind"],
                "frame_id": snap.get("_replay_frame_id"),
                "setting": st_used,
                "blank": None,
                "bragg": None,
                "cells": (xs, c),
                "per_m": per_m,
                "shot_m": shot_m,
                "px": frame.pixel_m,
                "beam_current_A": float(snap["beam_current_A"]) if snap.get("beam_current_A", 0.0) > 0.0 else None,
            })
    record_stage(col, "grating_extraction", rows, anchor=x_anchor, undeflected=undeflected)
    return rows


def _best_blank_hyst_setting(spec: list[tuple], x_est: np.ndarray, lname: str) -> dict:
    cols = _spec_cols(spec)
    j_h = cols[(lname, "hysteresis")]
    cands = []
    if lname == "c3_lens":
        for c3v in (1.2, 1.5, 1.75):
            for dlv in (0.0, 0.5, 0.8):
                lcmd = full_lens_dict({**ALL_ZERO, "c3_lens": c3v, "diffraction_lens": dlv})
                amp = _select_safe_gun_amp(spec, x_est, lcmd, 0, try_amps=(3.2, 2.5, 2.0, 1.5, 1.0))
                cands.append({"lens": lcmd, "deflector": {"gun_deflector": (round(amp, 3), 0.0)}, "down": []})
    elif lname == "mini_condenser":
        for mv in (1.35, 1.65, 1.85):
            for dlv in (0.0, 0.5, 0.8):
                lcmd = full_lens_dict({**BASE_OFF, "mini_condenser": mv, "diffraction_lens": dlv})
                cands.append({"lens": lcmd, "deflector": {"beam_deflector_upper": (6.0, 0.0)}, "down": []})
    elif lname == "objective_lens":
        for ov in (0.75, 0.95, 1.05, 1.15, 1.25, 1.35):
            for dlv in (0.0, 0.5):
                lcmd = full_lens_dict({**BASE_OFF, "objective_lens": ov, "diffraction_lens": dlv})
                st1 = {"lens": lcmd, "deflector": {"beam_deflector_upper": (1.0, 0.0)}, "down": []}
                b1 = ns.spot_moments_from_spec(spec, x_est[None], [st1], ld=32.0)[0, 0]
                disp1 = max(float(math.hypot(b1[0], b1[1])), 1e-6)
                amp = float(np.clip(0.40 * HALF_CAM / disp1, 0.3, 5.0))
                amps_try = sorted({round(a, 3) for a in (0.8, 1.5, 0.5 * amp, amp) if 0.3 <= a <= 5.0})
                for a_try in amps_try:
                    cands.append({"lens": lcmd, "deflector": {"beam_deflector_upper": (a_try, 0.0)}, "down": []})
    else:
        for lv in (0.85, 1.15, 1.45):
            lcmd = full_lens_dict({**BASE_OFF, lname: lv})
            st1 = {"lens": lcmd, "deflector": {"beam_deflector_upper": (1.0, 0.0)}, "down": []}
            b1 = ns.spot_moments_from_spec(spec, x_est[None], [st1], ld=32.0)[0, 0]
            disp1 = max(float(math.hypot(b1[0], b1[1])), 1e-6)
            amp = float(np.clip(0.38 * HALF_CAM / disp1, 0.5, 6.0))
            amps_try = sorted({round(a, 3) for a in (0.5 * amp, 0.72 * amp, amp) if 0.4 <= a <= 6.0})
            for a_try in amps_try:
                cands.append({"lens": lcmd, "deflector": {"beam_deflector_upper": (a_try, 0.0)}, "down": []})

    best = None
    best_fb = None
    x_p = x_est.copy()
    x_p[j_h] = HYST_MID  # Evaluate UP/DOWN shift at realistic mid-prior hysteresis (0.00275)
    for st in cands:
        st_u = {**st, "down": []}
        st_d = {**st, "down": [lname]}
        dn = next(iter(st["deflector"]))
        ax, ay = st["deflector"][dn]
        st_lin = {**st_u, "deflector": {dn: (0.1 * ax, 0.1 * ay)}}
        b = spot_moments_smooth_from_spec(spec, x_p[None], [st_u, st_d, st_lin], ld=36.0)[0]
        if not np.all(np.isfinite(b)):
            continue
        r_u = math.exp(b[0, 2])
        r_d = math.exp(b[1, 2])
        if max(abs(b[0, 0]), abs(b[0, 1])) + 1.4 * r_u > 0.78 * HALF_CAM:
            continue
        if max(abs(b[1, 0]), abs(b[1, 1])) + 1.4 * r_d > 0.78 * HALF_CAM:
            continue
        if r_u / PX4 > 120.0 or r_u / PX4 < 1.5 or r_d / PX4 < 1.5:
            continue


        c_u_px = float(math.hypot(b[0, 0], b[0, 1])) / PX4
        c_par = 10.0 * b[2, :2]
        nl_px = float(math.hypot(b[0, 0] - c_par[0], b[0, 1] - c_par[1])) / PX4
        nl_rel = nl_px / max(c_u_px, 1.0)


        diff_sig_px = float(math.hypot(b[0, 0] - b[1, 0], b[0, 1] - b[1, 1])) / PX4
        dlog_r = abs(float(b[0, 2] - b[1, 2]))
        sens = (diff_sig_px * PX4) / HYST_MID  # m per unit hyst
        shot = math.hypot(math.sqrt(2.0) * r_u / math.sqrt(MAX_SIM_ELECTRONS), 0.015 * PX4)
        sig_h = shot / max(sens, 1e-12)

        nl_ok = (nl_px <= 2.0 and nl_rel <= 0.04) if dn == "gun_deflector" else (nl_px <= 0.8 and nl_rel <= 0.025)
        if best_fb is None or (nl_px + 0.1 * max(0.0, diff_sig_px - 12.0), sig_h) < best_fb[0]:
            best_fb = ((nl_px + 0.1 * max(0.0, diff_sig_px - 12.0), sig_h), st)
        if not nl_ok or diff_sig_px > 12.0 or dlog_r > 0.25:
            continue
        if best is None or sig_h < best[0]:
            best = (sig_h, st)
    if best is not None:
        return best[1]
    return best_fb[1] if best_fb is not None else cands[0]


def collect_stage2d_hysteresis(
    col, spec: list[tuple], x_est: np.ndarray,
    base_grat_row: dict | None, binning: int,
) -> tuple[list[dict], list[tuple], list[tuple]]:
    cols = _spec_cols(spec)
    new_rows, blank_pairs, grating_pairs = [], [], []
    rem_lenses = ["c3_lens", "mini_condenser", "objective_lens",
                  "diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"]

    for lname in rem_lenses:
        used_grating = False

        if base_grat_row is not None and lname in ("diffraction_lens", "intermediate_lens",
                                                   "projector_lens_1", "projector_lens_2", "objective_lens"):
            base_l = base_grat_row["setting"]["lens"]
            v_l = float(base_l.get(lname, 0.0))
            if 0.25 <= v_l <= 1.94:
                qt_dn = _evaluate_grating_candidate_l3(spec, x_est, base_l, {}, binning=binning, down=[lname])
                if qt_dn["ok"] and qt_dn["n_cells"] >= 10:
                    xs_u = base_grat_row["cells"][0]
                    shot_u = base_grat_row["shot_m"]
                    st_u = base_grat_row["setting"]
                    st_d = {**st_u, "down": [lname]}
                    x_p = x_est.copy()
                    x_p[cols[(lname, "hysteresis")]] = 0.002
                    preds = grating_cells_from_spec(spec, x_p[None], [st_u, st_d], [xs_u, xs_u], area_quad=False, ld=36.0)[0]
                    dp = (preds[0, :len(xs_u)] - preds[1, :len(xs_u)]) / 0.002  # m per unit hyst
                    sig_pair = np.sqrt(2.0 * shot_u ** 2 + (0.04 * base_grat_row["px"]) ** 2)
                    info_h = float(np.sum(np.sum(dp ** 2, axis=1) / (sig_pair ** 2)))
                    sig_h_pred = 1.0 / math.sqrt(max(info_h, 1e-12))
                    if sig_h_pred <= 7.0e-5:

                        st_used, snap = acquire_l3(col, base_l, {}, [lname], True, 0.05, binning)
                        if snap is not None:
                            px = float(snap["pixel_size_m"])
                            xs_d, c_d, per_d, shot_d = measure_grating_clean_l3(
                                np.asarray(snap["image"]), px, float(snap["electrons"]),
                                spec, x_est, st_used, undeflected=True,
                            )
                            if len(xs_d) >= 6:

                                c_u = base_grat_row["cells"][1]
                                m_u, m_d = [], []
                                for iu, xu in enumerate(xs_u):
                                    dd = np.linalg.norm(xs_d - xu, axis=1)
                                    jd = int(np.argmin(dd))
                                    if dd[jd] < 1e-12:
                                        m_u.append(iu); m_d.append(jd)
                                if len(m_u) >= 6:
                                    row_dn = {
                                        "kind": "grat_hyst_dn",
                                        "frame_id": snap.get("_replay_frame_id"),
                                        "setting": st_used,
                                        "blank": None,
                                        "bragg": None,
                                        "cells": (xs_d, c_d),
                                        "per_m": per_d,
                                        "shot_m": shot_d,
                                        "px": px,
                                        "beam_current_A": float(snap["beam_current_A"]) if snap.get("beam_current_A", 0.0) > 0.0 else None,
                                        "paired_only": True,
                                    }
                                    new_rows.append(row_dn)
                                    grating_pairs.append((
                                        base_grat_row, row_dn,
                                        xs_u[m_u], c_u[m_u], c_d[m_d],
                                        shot_u[m_u], shot_d[m_d], px, lname,
                                    ))
                                    used_grating = True

        if not used_grating:

            st_opt = _best_blank_hyst_setting(spec, x_est, lname)
            pair_sets = [
                {**st_opt, "down": [], "kind": "hyst_up", "use_radius": False, "exposure_s": 1e-3},
                {**st_opt, "down": [lname], "kind": "hyst_dn", "use_radius": False, "exposure_s": 1e-3},
            ]
            prows = collect_blank_rows_l3(col, pair_sets, exposure_s=1e-3, binning=4)
            if len(prows) == 2 and prows[0]["blank"] is not None and prows[1]["blank"] is not None:


                ru, rd = prows[0], prows[1]
                px_p = ru["px"]
                p_chk = spot_moments_smooth_from_spec(
                    spec, x_est[None], [ru["setting"], rd["setting"]],
                    px=np.array([ru["px"], rd["px"]]), half=np.array([ru["half"], rd["half"]]), ld=44.0,
                )[0]
                res_up_px = math.hypot(*(p_chk[0, :2] - ru["blank"][:2])) / px_p
                diff_obs_px = (ru["blank"][:2] - rd["blank"][:2]) / px_p
                diff_pred_px = (p_chk[0, :2] - p_chk[1, :2]) / px_p
                diff_pred_mag = float(math.hypot(*diff_pred_px))

                h_cur = max(float(x_est[cols[(lname, "hysteresis")]]), 1e-4)
                if diff_pred_mag > 0.25:
                    t_max = 0.0055 / h_cur
                    t_opt = float(np.clip(np.dot(diff_obs_px, diff_pred_px) / (diff_pred_mag ** 2), 0.0, t_max))
                    diff_manifold_err = float(math.hypot(*(diff_obs_px - t_opt * diff_pred_px)))
                else:
                    diff_manifold_err = float(math.hypot(*(diff_obs_px - diff_pred_px)))
                r_err = max(abs(float(ru["blank"][2] - p_chk[0, 2])), abs(float(rd["blank"][2] - p_chk[1, 2])))
                if res_up_px <= 1.5 and diff_manifold_err <= 1.5 and r_err <= 0.25:
                    ru["paired_blank"] = True
                    rd["paired_blank"] = True
                    new_rows.extend(prows)
                    blank_pairs.append((ru, rd, lname))
                elif res_up_px <= 4.0 and diff_manifold_err <= 1.0 and r_err <= 0.10:

                    ru["paired_blank"] = True
                    rd["paired_blank"] = True
                    ru["diff_only"] = True
                    new_rows.extend(prows)
                    blank_pairs.append((ru, rd, lname))
                else:

                    new_rows.extend([reject_blank(ru, "hysteresis_prediction_guard",
                                                     residual_up_px=res_up_px, diff_error_px=diff_manifold_err, radius_error=r_err),
                                     reject_blank(rd, "hysteresis_prediction_guard",
                                                     residual_up_px=res_up_px, diff_error_px=diff_manifold_err, radius_error=r_err)])
            else:
                new_rows.extend(prows)

    return new_rows, blank_pairs, grating_pairs


class NoiseConfigL3:
    def __init__(
        self,
        curr_rel: float = PROFILE.noise["curr_rel"],
        curr_pair_rel: float = PROFILE.noise["curr_pair_rel"],
        s1_c_floor_px: float = PROFILE.noise["s1_c_floor_px"],
        s1_tilted_c_floor_px: float = PROFILE.noise["s1_tilted_c_floor_px"],
        s1_gun_c_floor_px: float = PROFILE.noise["s1_gun_c_floor_px"],
        s1_r_floor: float = PROFILE.noise["s1_r_floor"],
        s2b_c_floor_px: float = PROFILE.noise["s2b_c_floor_px"],
        hyst_blank_diff_px: float = PROFILE.noise["hyst_blank_diff_px"],
        bragg_rel_floor: float = PROFILE.noise["bragg_rel_floor"],
        bragg_px_floor: float = PROFILE.noise["bragg_px_floor"],
        grat_model_per: float = PROFILE.noise["grat_model_per"],
        grat_px_floor: float = PROFILE.noise["grat_px_floor"],
        grat_corr_power: float = PROFILE.noise["grat_corr_power"],
        grat_diff_px: float = PROFILE.noise["grat_diff_px"],
    ):
        self.curr_rel = curr_rel
        self.curr_pair_rel = curr_pair_rel
        self.s1_c_floor_px = s1_c_floor_px
        self.s1_tilted_c_floor_px = s1_tilted_c_floor_px
        self.s1_gun_c_floor_px = s1_gun_c_floor_px
        self.s1_r_floor = s1_r_floor
        self.s2b_c_floor_px = s2b_c_floor_px
        self.hyst_blank_diff_px = hyst_blank_diff_px
        self.bragg_rel_floor = bragg_rel_floor
        self.bragg_px_floor = bragg_px_floor
        self.grat_model_per = grat_model_per
        self.grat_px_floor = grat_px_floor
        self.grat_corr_power = grat_corr_power
        self.grat_diff_px = grat_diff_px


BRAGG_SCATTER_MODES = ("off", "radius", "angle", "both")


def _bragg_scales(obs, px, noise, mode):
    """Experimental four-arm dispersion sensitivity in log-radius and radians."""
    meas = obs["length_m"]
    base = math.hypot(noise.bragg_px_floor * px / meas, noise.bragg_rel_floor)
    if mode == "off":
        return base, base
    scatter = float(obs["arm_scatter_px"])
    if not math.isfinite(scatter) or scatter < 0:
        raise ValueError("Invalid Bragg arm scatter")
    widened = math.hypot(noise.bragg_px_floor * px / meas, noise.bragg_rel_floor,
                         scatter * px / meas)
    return (widened if mode in ("radius", "both") else base,
            widened if mode in ("angle", "both") else base)


def fit_joint_l3(
    spec: list[tuple],
    rows: list[dict],
    curr_pairs: list[tuple] = (),
    blank_pairs: list[tuple] = (),
    grating_pairs: list[tuple] = (),
    z_init: np.ndarray | None = None,
    noise: NoiseConfigL3 | None = None,
    robust: bool = True,
    max_nfev: int = 40,
    multistart_obj: bool = False,
    multistart_p1: bool = False,
    area_quad: bool = True,
    hyst_prior_reg: float = 0.0,
    shared_sampling: bool = False,
    return_model: bool = False,
    polish: bool = False,
    current_noise_sigma: float = 0.0,
    bragg_scatter: str = "off",
    reuse_jacobians: bool = False,
) -> dict:
    if bragg_scatter not in BRAGG_SCATTER_MODES:
        raise ValueError("Unknown Bragg scatter mode")


    if not np.isfinite(current_noise_sigma) or current_noise_sigma < 0:
        raise ValueError("current_noise_sigma must be finite and nonnegative")
    noise = noise or NoiseConfigL3()
    npar = len(spec)
    centre = np.array([s[2] for s in spec], float)
    prior = np.array([s[3] for s in spec], float)
    lower = np.array([s[4] for s in spec], float)
    upper = np.array([s[5] for s in spec], float)
    pw = np.array([s[6] if s[1] != "hysteresis" else hyst_prior_reg for s in spec], float)


    curr_unique = {}
    for r in rows:
        if r.get("beam_current_A") is None or r["kind"] == "s0_curr_dn":
            continue
        st = r["setting"]
        if any(any(v) for v in st.get("deflector", {}).values()):
            continue
        key = tuple((round(st["lens"].get(n, 1.0), 5), n in st["down"]) for n in ("c1_lens", "c2_lens", "c3_lens"))
        curr_unique.setdefault(key, r)
    curr_rows = list(curr_unique.values())
    curr_sets = [r["setting"] for r in curr_rows]
    curr_logI = np.log([r["beam_current_A"] for r in curr_rows]) if curr_rows else np.zeros(0)

    cp_sets_u = [ru["setting"] for ru, rd, _ in curr_pairs]
    cp_sets_d = [rd["setting"] for ru, rd, _ in curr_pairs]
    cp_dlogI = np.array([math.log(ru["beam_current_A"] / rd["beam_current_A"]) for ru, rd, _ in curr_pairs])

    current_covariance = None
    if current_noise_sigma > 0:
        from pipeline.v2.current_measurement_noise import build_added_current_noise
        current_covariance = build_added_current_noise(
            [frame_key(r) for r in curr_rows],
            [(frame_key(ru), frame_key(rd)) for ru, rd, _ in curr_pairs],
            sigma_noise=current_noise_sigma, general_floor=noise.curr_rel,
            pair_floor=noise.curr_pair_rel)


    paired_blank_ids = set()
    for ru, rd, _ in blank_pairs:
        paired_blank_ids.add(id(ru)); paired_blank_ids.add(id(rd))
    blank_rows = [r for r in rows if r.get("blank") is not None and id(r) not in paired_blank_ids]
    blank_sets = [r["setting"] for r in blank_rows]
    blank_px = np.array([r["px"] for r in blank_rows], float) if blank_rows else np.zeros(0)
    blank_half = np.array([r["half"] for r in blank_rows], float) if blank_rows else np.zeros(0)

    blank_sigmas = []
    blank_loadings, blank_model_variance = [], []
    for r in blank_rows:
        px = r["px"]
        rad_px = math.exp(r["blank"][2]) / px
        shot_c = rad_px / math.sqrt(max(r["detected"], 1.0))
        if r["kind"] == "s1_gun":
            c_floor = noise.s1_gun_c_floor_px
        elif r["kind"] == "s1_tilted":
            c_floor = noise.s1_tilted_c_floor_px
        elif r["kind"] == "s2b_defl":
            c_floor = noise.s2b_c_floor_px
        else:
            c_floor = noise.s1_c_floor_px
        c_sig = math.hypot(shot_c, c_floor) * px
        r_sig = math.hypot(noise.s1_r_floor, 0.45 / max(rad_px, 1.0) ** 2)
        blank_sigmas.append((c_sig, r_sig))
        blank_loadings.append({frame_key(r): shot_c * px})
        blank_model_variance.append((c_floor * px) ** 2)

    bp_sets = []
    bp_px = []
    bp_half = []
    for ru, rd, _ in blank_pairs:
        bp_sets.append(ru["setting"]); bp_sets.append(rd["setting"])
        px = ru["px"]
        bp_px.extend([px, rd["px"]])
        bp_half.extend([ru["half"], rd["half"]])
        r_px = math.exp(ru["blank"][2]) / px
        shot_u = r_px / math.sqrt(max(ru["detected"], 1.0))
        shot_d = (math.exp(rd["blank"][2]) / px) / math.sqrt(max(rd["detected"], 1.0))
        ku, kd = frame_key(ru), frame_key(rd)
        if ku == kd:
            raise ValueError("Blank UP/DOWN pair must contain distinct frames")
        if not ru.get("diff_only", False):
            blank_loadings.append({ku: 0.5 * shot_u * px, kd: 0.5 * shot_d * px})
            blank_model_variance.append((noise.s2b_c_floor_px * px) ** 2)
        blank_loadings.append({ku: shot_u * px, kd: -shot_d * px})
        blank_model_variance.append((noise.hyst_blank_diff_px * px) ** 2)

    blank_whiten = SharedNoiseWhitener(blank_loadings, blank_model_variance, enabled=shared_sampling)

    all_blank_sets = blank_sets + bp_sets
    all_blank_px = np.concatenate([blank_px, np.asarray(bp_px, float)]) if all_blank_sets else np.zeros(0)
    all_blank_half = np.concatenate([blank_half, np.asarray(bp_half, float)]) if all_blank_sets else np.zeros(0)


    bragg_rows = [r for r in rows if r.get("bragg") is not None]
    bragg_sets = [r["setting"] for r in bragg_rows]


    cell_rows = [r for r in rows if r.get("cells") is not None and not r.get("paired_only", False)]
    cell_sets = [r["setting"] for r in cell_rows]
    cell_pts = [np.asarray(r["cells"][0], float) for r in cell_rows]
    cell_obs = [np.asarray(r["cells"][1], float) for r in cell_rows]
    cell_loadings, cell_model_variance = [], []
    for r, pts in zip(cell_rows, cell_pts):
        K = len(pts)
        shot_m = np.asarray(r["shot_m"], float)
        per_m = np.asarray(r["per_m"], float)
        sg = np.sqrt(shot_m ** 2 + (noise.grat_model_per * per_m) ** 2 + (noise.grat_px_floor * r["px"]) ** 2)
        sg = sg * (K ** noise.grat_corr_power)
        for point, shot, total in zip(pts, shot_m, sg):
            cell_loadings.append({cell_key(r, point): float(shot)})


            cell_model_variance.append(max(float(total ** 2 - shot ** 2), 0.0))


    gp_sets_u, gp_sets_d, gp_pts, gp_dobs = [], [], [], []
    for ru, rd, xs_m, cu_m, cd_m, su_m, sd_m, px_g, _ in grating_pairs:
        gp_sets_u.append(ru["setting"])
        gp_sets_d.append(rd["setting"])
        gp_pts.append(xs_m)
        gp_dobs.append(cu_m - cd_m)
        for point, su, sd in zip(xs_m, su_m, sd_m):
            ku, kd = cell_key(ru, point), cell_key(rd, point)
            if ku == kd:
                raise ValueError("Grating UP/DOWN pair must contain distinct frames")
            cell_loadings.append({ku: float(su), kd: -float(sd)})
            cell_model_variance.append((noise.grat_diff_px * px_g) ** 2)

    cell_whiten = SharedNoiseWhitener(cell_loadings, cell_model_variance, enabled=shared_sampling)

    all_cell_sets = cell_sets + gp_sets_u + gp_sets_d
    all_cell_pts = cell_pts + gp_pts + gp_pts
    n_c, n_gp = len(cell_sets), len(gp_sets_u)


    all_sets_used = curr_sets + cp_sets_u + cp_sets_d + all_blank_sets + bragg_sets + all_cell_sets
    energized_d = {dn for st in all_sets_used for dn, xy in st.get("deflector", {}).items() if any(xy)}
    has_down_l = {ln for st in all_sets_used for ln in st.get("down", ())}
    active = [
        j for j, (n, k, *_) in enumerate(spec)
        if (n not in DEFLECTORS_ALL or n in energized_d)
        and (k != "hysteresis" or n in has_down_l or hyst_prior_reg > 0.0)
    ]
    eye = np.eye(npar)

    def raw_residuals(Z: np.ndarray, coarse: bool = False) -> np.ndarray:
        X = centre + np.atleast_2d(Z) * prior
        N = len(X)
        pieces = []


        c_all = curr_sets + cp_sets_u + cp_sets_d
        if c_all:
            pred_c = log_current_from_spec(spec, X, c_all)
            n_g, n_p = len(curr_sets), len(cp_sets_u)
            current_pieces = []
            if n_g >= 2:
                dg = pred_c[:, :n_g] - curr_logI[None, :]
                centered = dg - np.mean(dg, axis=1, keepdims=True)
                if current_covariance is None:
                    pieces.append(centered / noise.curr_rel)
                else:
                    current_pieces.append(centered)
            if n_p > 0:
                pu = pred_c[:, n_g:n_g + n_p]
                pd = pred_c[:, n_g + n_p:]
                paired = (pu - pd) - cp_dlogI[None, :]
                if current_covariance is None:
                    pieces.append(paired / noise.curr_pair_rel)
                else:
                    current_pieces.append(paired)
            if current_pieces:
                pieces.append(np.concatenate(current_pieces, axis=1) @ current_covariance["matrix"].T)


        if all_blank_sets:
            ld_b = 36.0 if coarse else 48.0
            pred_b = spot_moments_smooth_from_spec(
                spec, X, all_blank_sets,
                px=all_blank_px, half=all_blank_half, ld=ld_b,
            )
            n_bu = len(blank_rows)
            centroid_errors = []
            for i, r in enumerate(blank_rows):
                c_sig, r_sig = blank_sigmas[i]
                diff = pred_b[:, i, :] - r["blank"][None, :]
                centroid_errors.append(diff[:, :2])
                if r.get("use_radius", True):
                    pieces.append(diff[:, 2:3] / r_sig)
            for k, (ru, rd, _) in enumerate(blank_pairs):
                iu = n_bu + 2 * k
                idn = iu + 1
                if not ru.get("diff_only", False):
                    p_mean = 0.5 * (pred_b[:, iu, :2] + pred_b[:, idn, :2])
                    o_mean = 0.5 * (ru["blank"][:2] + rd["blank"][:2])
                    centroid_errors.append(p_mean - o_mean[None, :])
                p_diff = pred_b[:, iu, :2] - pred_b[:, idn, :2]
                o_diff = ru["blank"][:2] - rd["blank"][:2]
                centroid_errors.append(p_diff - o_diff[None, :])
            if centroid_errors:
                pieces.append(blank_whiten(np.stack(centroid_errors, axis=1)).reshape(N, -1))


        if bragg_rows:
            ld_br = 36.0 if coarse else 48.0
            tr = bragg_smooth_from_spec(spec, X, bragg_sets, finite_cone=True, ld=ld_br)
            for i, r in enumerate(bragg_rows):
                obs = r["bragg"]
                px = r["px"]
                resp = tr[:, i]
                length = np.maximum(np.abs(resp), 1e-20)
                meas = obs["length_m"]
                radial_sd, angle_sd = _bragg_scales(obs, px, noise, bragg_scatter)
                dlog = np.log(length / meas) / radial_sd
                dang = (np.angle(np.exp(4j * (np.angle(resp) - obs["angle_mod_quarter"]))) / 4.0) / angle_sd
                pieces.append(np.column_stack((dlog, dang)))


        if all_cell_sets:
            ld_g = 28.0 if coarse else 40.0
            aq = False if coarse else area_quad
            pred_g = grating_cells_from_spec(spec, X, all_cell_sets, all_cell_pts, area_quad=aq, ld=ld_g)
            cell_errors = []
            for k, obs_c in enumerate(cell_obs):
                cell_errors.append(pred_g[:, k, :len(obs_c), :] - obs_c[None, :, :])
            for k, dobs in enumerate(gp_dobs):
                iu = n_c + k
                idn = n_c + n_gp + k
                p_diff = pred_g[:, iu, :len(dobs), :] - pred_g[:, idn, :len(dobs), :]
                cell_errors.append(p_diff - dobs[None, :, :])
            if cell_errors:
                pieces.append(cell_whiten(np.concatenate(cell_errors, axis=1)).reshape(N, -1))

        return np.concatenate(pieces, axis=1) if pieces else np.zeros((N, 0))

    def res_fn(Z: np.ndarray, coarse: bool = False) -> np.ndarray:
        Z2 = np.atleast_2d(Z)
        r = raw_residuals(Z2, coarse=coarse)
        if r.shape[1] > 0:
            r = np.nan_to_num(r, nan=1e4, posinf=1e4, neginf=-1e4)
            if robust:
                r = r * np.sqrt(2.0 / (1.0 + np.hypot(1.0, r / 3.0)))
        return np.concatenate([r, Z2 * pw[None, :]], axis=1)

    from pipeline.v2.numerics import central_jacobian, soft_l1_terms, fit_diagnostics, stable_precision_inverse

    from pipeline.v2.numerics import fit_central_cache
    fine = lambda Z: res_fn(Z, coarse=False)
    cache = fit_central_cache(fine, active) if reuse_jacobians else None

    def jac_fn(z: np.ndarray, step: float = 2e-4):
        J = cache(z, step) if cache else central_jacobian(fine, z, active, step=step)
        J[-npar:] = np.diag(pw)
        return J

    z0 = np.zeros(npar) if z_init is None else np.clip(z_init.copy(), lower + 1e-4, upper - 1e-4)
    fit = least_squares(
        lambda z: res_fn(z, coarse=False)[0], z0, jac=jac_fn,
        bounds=(lower, upper), x_scale="jac", ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=max_nfev,
    )

    if multistart_obj:
        cols_map = _spec_cols(spec)
        obj_cols = [cols_map[("objective_lens", "gain")], cols_map[("objective_lens", "half_width_mm")]]
        alt_starts = []
        z_ang = objective_start_l3(rows, spec)
        if z_ang is not None and np.linalg.norm(z_ang[obj_cols] - fit.x[obj_cols]) > 0.25:
            z_try = fit.x.copy()
            z_try[obj_cols] = z_ang[obj_cols]
            alt_starts.append(z_try)

        grid = np.array([(g, w) for g in np.linspace(-2.3, 2.3, 6) for w in np.linspace(-2.3, 2.3, 8)])
        cands = np.tile(fit.x, (len(grid), 1))
        cands[:, obj_cols] = grid
        costs = np.sum(res_fn(cands, coarse=True) ** 2, axis=1)
        best_c = cands[int(np.argmin(costs))]
        if np.linalg.norm(best_c[obj_cols] - fit.x[obj_cols]) > 0.30:
            alt_starts.append(best_c)
        for zs in alt_starts:
            alt = least_squares(
                lambda z: res_fn(z, coarse=False)[0], np.clip(zs, lower + 1e-4, upper - 1e-4),
                jac=jac_fn, bounds=(lower, upper), x_scale="jac", max_nfev=max_nfev,
            )
            if alt.cost < fit.cost:
                fit = alt

    if multistart_p1:
        cols_map = _spec_cols(spec)
        p1_cols = [cols_map[("projector_lens_1", "gain")], cols_map[("projector_lens_1", "half_width_mm")]]
        grid = np.array([(g, w) for g in np.linspace(-2.3, 2.3, 5) for w in np.linspace(-2.3, 2.3, 7)])
        cands = np.tile(fit.x, (len(grid), 1))
        cands[:, p1_cols] = grid
        costs = np.sum(res_fn(cands, coarse=True) ** 2, axis=1)
        best_c = cands[int(np.argmin(costs))]
        if np.linalg.norm(best_c[p1_cols] - fit.x[p1_cols]) > 0.35:
            alt = least_squares(
                lambda z: res_fn(z, coarse=False)[0], np.clip(best_c, lower + 1e-4, upper - 1e-4),
                jac=jac_fn, bounds=(lower, upper), x_scale="jac", max_nfev=max_nfev,
            )
            if alt.cost < fit.cost:
                fit = alt


    polish_info = None
    if polish:
        pre_polish = fit_diagnostics(fine, fit.x, active, lower, upper, central_cache=cache)
        if not pre_polish.get("locally_stationary", False):
            from pipeline.v2.safeguarded_descent import safeguarded_gauss_newton
            original_termination = dict(success=bool(fit.success),status=int(fit.status),
                message=str(fit.message),nfev=int(fit.nfev),optimality=float(fit.optimality),cost=float(fit.cost))
            polish_info = safeguarded_gauss_newton(
                lambda Z: res_fn(Z, coarse=False), fit.x, (lower, upper),
                lambda z: jac_fn(z, step=1e-4),
                raw_validity=lambda z: bool(np.isfinite(raw_residuals(z[None], coarse=False)).all()),
                max_steps=8,
            )
            if polish_info["final_cost"] < float(fit.cost):
                fit.x = np.asarray(polish_info["z"]).copy()
                fit.fun = res_fn(fit.x, coarse=False)[0]
                fit.cost = .5 * float(fit.fun @ fit.fun)
                fit.jac = jac_fn(fit.x)
                fit.grad = fit.jac.T @ fit.fun
                fit.optimality = float(np.max(np.abs(fit.grad)))
                fit.message = str(fit.message) + "; safeguarded decreasing-objective refinement applied"
            polish_info = {k:v for k,v in polish_info.items() if k != "z"}
            polish_info["original_termination"] = original_termination


    h_cov = 4e-4
    r_fine_0 = raw_residuals(fit.x[None], coarse=False)[0]
    r_fine_p = raw_residuals(fit.x + h_cov * eye[active], coarse=False)
    r_fine_m = raw_residuals(fit.x - h_cov * eye[active], coarse=False)
    J_data = np.zeros((len(r_fine_0), npar))
    J_data[:, active] = ((r_fine_p - r_fine_m) / (2.0 * h_cov)).T
    if robust and len(r_fine_0) > 0:
        influence, w_rob = soft_l1_terms(r_fine_0, scale=3.0)
        J_w = J_data * w_rob[:, None]
        r_w = influence
    else:
        J_w = J_data
        r_w = r_fine_0

    prior_diag = np.where(pw > 0.0, pw ** 2, 1e-4)
    H = J_w.T @ J_w + np.diag(prior_diag)
    cov_z = stable_precision_inverse(H)
    grad_z = (J_data.T @ r_w if len(r_w) else np.zeros(npar)) + (pw ** 2) * fit.x
    numerical_diagnostics = fit_diagnostics(
        fine, fit.x, active, lower, upper, central_cache=cache)
    x_hat = centre + fit.x * prior
    chi2_red = float(np.mean(r_fine_0 ** 2)) if len(r_fine_0) else 1.0
    result = {
        "z": fit.x,
        "x": x_hat,
        "cov_z": cov_z,
        "grad_z": grad_z,
        "numerical_diagnostics": numerical_diagnostics,
        "polish": polish_info,
        "observed_down_lenses": sorted(has_down_l),
        "current_noise": {"added_log_readout_sigma": float(current_noise_sigma),
                          "shared_frame_covariance": current_covariance is not None,
                          "legacy_model_floors_retained": True,
                          "scale_policy": "prespecified_fixed",
                          "rank": None if current_covariance is None else int(current_covariance["rank"]),
                          "pseudo_logdet": None if current_covariance is None else float(current_covariance["pseudo_logdet"]),
                          "common_session_offset": "cancels in centered and pair contrasts"},
        "measurement_covariance": {"shared_sampling": bool(shared_sampling),
            "limitations": ("independent cross-cell/x-y/model discrepancy; current observations unchanged, shared-frame current covariance enabled"
                            if current_covariance is not None else
                            "independent cross-cell/x-y/model discrepancy; current ratios unchanged")},
        "H": H,
        "chi2_red": chi2_red,
        "raw_residuals": r_fine_0,
        "fit": fit,
    }
    if return_model:

        result["model"] = dict(batch_residual=lambda Z: res_fn(Z, coarse=False),
                               lower=lower.copy(), upper=upper.copy())
    return result


def prune_grating_outliers_l3(spec: list[tuple], x_est: np.ndarray, rows: list[dict], thr_sig: float = 4.5) -> list[dict]:
    cell_rows = [r for r in rows if r.get("cells") is not None and not r.get("paired_only", False)]
    if not cell_rows:
        return rows
    sets = [r["setting"] for r in cell_rows]
    pts = [np.asarray(r["cells"][0], float) for r in cell_rows]
    pred = grating_cells_from_spec(spec, x_est[None], sets, pts, area_quad=True, ld=40.0)[0]
    kept = [r for r in rows if r.get("cells") is None or r.get("paired_only", False)]
    for k, r in enumerate(cell_rows):
        xs, c = np.asarray(r["cells"][0], float), np.asarray(r["cells"][1], float)
        per_m, shot_m = np.asarray(r["per_m"], float), np.asarray(r["shot_m"], float)
        err_m = np.linalg.norm(pred[k, :len(xs)] - c, axis=1)
        scale_m = np.sqrt(shot_m ** 2 + (0.002 * per_m) ** 2 + (0.06 * r["px"]) ** 2)
        good = err_m <= thr_sig * scale_m
        if int(good.sum()) >= 4:
            kept.append({**r, "cells_original": r.get("cells_original", r["cells"]),
                         "cell_selection": {"keep_mask": good, "threshold_sigma": thr_sig,
                                            "residual_m": err_m, "scale_m": scale_m},
                         "cells": (xs[good], c[good]), "per_m": per_m[good], "shot_m": shot_m[good]})
    return kept


def _causal_stage1_init(spec: list[tuple], s0_rows: list[dict], s1_rows: list[dict],
                        curr_pairs: list[tuple], z0: np.ndarray, noise: NoiseConfigL3,
                        objective_seed=None, *, relay_seed=False) -> np.ndarray:
    centre = np.array([s[2] for s in spec], float)
    prior = np.array([s[3] for s in spec], float)
    lower = np.array([s[4] for s in spec], float)
    upper = np.array([s[5] for s in spec], float)
    cols = _spec_cols(spec)
    down_lenses = ("c3_lens", "mini_condenser", "objective_lens",
                   "diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")


    up_rows = s0_rows + [
        r for r in s1_rows
        if all(r["setting"]["lens"].get(n, 0.0) == 0.0 for n in down_lenses)
    ]
    f_up = fit_joint_l3(
        spec, up_rows, curr_pairs=curr_pairs, z_init=z0, noise=noise,
        robust=False, max_nfev=45, hyst_prior_reg=0.1,
    )
    z_cur = f_up["z"].copy()


    coil = "beam_deflector_upper"
    coil_cols = [cols[(coil, key)] for key in ("z_mm", "gain_mT_per_unit", "rotation_deg")]
    use_coil_seed = objective_seed is not None and any(
        r["kind"] == "s1_tilted" and r["setting"]["lens"]["objective_lens"] > 0
        and r["setting"]["lens"]["c2_lens"] == 0 for r in s1_rows)
    if use_coil_seed:
        z_cur[coil_cols] = objective_seed[coil_cols]

    def _fit_subblock(sub_cols: list[int], sub_rows: list[dict], grid_2d: tuple[int, int] | None = None):
        nonlocal z_cur
        b_rows = [r for r in sub_rows if r.get("blank") is not None]
        if not b_rows:
            return
        b_sets = [r["setting"] for r in b_rows]
        b_px = np.array([r["px"] for r in b_rows], float)
        b_half = np.array([r["half"] for r in b_rows], float)

        def eval_sub(Z_sub: np.ndarray) -> np.ndarray:
            Z_sub2 = np.atleast_2d(Z_sub)
            Z_full = np.tile(z_cur, (len(Z_sub2), 1))
            Z_full[:, sub_cols] = Z_sub2
            X_full = centre + Z_full * prior
            pred = spot_moments_smooth_from_spec(spec, X_full, b_sets, px=b_px, half=b_half, ld=40.0)
            pcs = []
            for i, r in enumerate(b_rows):
                px = r["px"]
                rad_px = math.exp(r["blank"][2]) / px
                c_sig = math.hypot(rad_px / math.sqrt(max(r["detected"], 1.0)), 0.08) * px
                r_sig = math.hypot(0.004, 0.45 / max(rad_px, 1.0) ** 2)
                diff = pred[:, i, :] - r["blank"][None, :]
                pcs.append(diff[:, :2] / c_sig)
                if r.get("use_radius", True):
                    pcs.append(diff[:, 2:3] / r_sig)
            pcs.append(Z_sub2)
            return np.concatenate(pcs, axis=1)

        z_sub0 = z_cur[sub_cols].copy()
        if grid_2d is not None:
            i0, i1 = grid_2d
            pts = np.array([(g, w) for g in np.linspace(-2.3, 2.3, 7) for w in np.linspace(-2.3, 2.3, 9)])
            cands = np.tile(z_sub0, (len(pts), 1))
            cands[:, i0] = pts[:, 0]
            cands[:, i1] = pts[:, 1]
            costs = np.sum(eval_sub(cands) ** 2, axis=1)
            z_sub0 = cands[int(np.argmin(costs))].copy()
        fit_s = least_squares(
            lambda zs: eval_sub(zs)[0],
            np.clip(z_sub0, lower[sub_cols] + 1e-4, upper[sub_cols] - 1e-4),
            bounds=(lower[sub_cols], upper[sub_cols]),
            x_scale="jac", diff_step=2e-4, max_nfev=35,
        )
        z_cur[sub_cols] = fit_s.x


    for dn in ("beam_deflector_upper", "beam_deflector_lower", "image_deflector_upper", "image_deflector_lower"):
        d_rows = [
            r for r in s1_rows
            if r["kind"] == "s1_defl" and dn in r["setting"]["deflector"]
            and all(r["setting"]["lens"].get(n, 0.0) == 0.0 for n in down_lenses)
        ]
        d_cols = [cols[(dn, "gain_mT_per_unit")], cols[(dn, "rotation_deg")]]
        _fit_subblock(d_cols, d_rows)


    z_obj_ang = objective_start_l3(s1_rows, spec) if objective_seed is None else None
    solved = {"objective_lens"}
    if relay_seed:
        from experimental import relay_start
        solved.update(relay_start.NAMES)
    for ln in down_lenses:
        l_rows = [
            r for r in s1_rows
            if r["setting"]["lens"].get(ln, 0.0) > 0.0
            and all(r["setting"]["lens"].get(o, 0.0) == 0.0 for o in down_lenses if o != ln)
        ]
        l_cols = [cols[(ln, "z_mm")], cols[(ln, "half_width_mm")], cols[(ln, "gain")]]
        if ln in solved and objective_seed is not None:
            z_cur[l_cols] = objective_seed[l_cols]
            continue
        if ln == "objective_lens" and z_obj_ang is not None:
            z_cur[cols[(ln, "gain")]] = z_obj_ang[cols[(ln, "gain")]]
            z_cur[cols[(ln, "half_width_mm")]] = z_obj_ang[cols[(ln, "half_width_mm")]]

        g2d = (2, 1) if ln in ("objective_lens", "diffraction_lens", "intermediate_lens", "projector_lens_1") else None
        _fit_subblock(l_cols, l_rows, grid_2d=g2d)


    for dn in ("beam_deflector_upper", "beam_deflector_lower", "image_deflector_upper", "image_deflector_lower"):
        d_rows = [r for r in s1_rows if r["kind"] == "s1_defl" and dn in r["setting"]["deflector"]]
        if dn == coil and use_coil_seed:
            d_rows.extend(r for r in s1_rows if r["kind"] == "s1_tilted"
                          and r["setting"]["lens"]["objective_lens"] > 0
                          and dn in r["setting"]["deflector"])
        d_cols = [cols[(dn, "z_mm")], cols[(dn, "gain_mT_per_unit")], cols[(dn, "rotation_deg")]]
        _fit_subblock(d_cols, d_rows)

    return z_cur


def _compact_plan(settings, single_tilt, relays=False):
    """Partition the blank plan, replacing only the selected isolated tilts."""
    from experimental import bragg_anchor as anchor
    names = ()
    if relays:
        from experimental import relay_start
        names = relay_start.NAMES
    kept, delayed = [], []
    for st in settings:
        lens = st["lens"]
        if st["kind"] == "s1_axial" and any(lens.get(n, 0.) > 0 for n in (anchor.OBJ, *names)):
            delayed.append(st)
            continue
        if st["kind"] == "s1_tilted":
            if single_tilt and lens == {**anchor.BASE, anchor.OBJ: anchor.TILTS[1]}:
                delayed.append(st)
                continue
            if single_tilt and lens == {**anchor.BASE, anchor.OBJ: anchor.TILTS[0]}:
                kept.append(anchor.isolated_tilt())
                continue
            name = next((n for n in names if lens[n] in anchor.TILTS
                         and lens == {**anchor.BASE, n: lens[n]}), None)
            if name:
                if lens[name] == anchor.TILTS[1]:
                    kept.append(relay_start.setting(name))
                else:
                    delayed.append(st)
                continue
        kept.append(st)
    return kept, delayed


def _compact_stage1(col, spec, settings, x0, z0, *, single_tilt=False, relays=False):
    """Only omit the deferred poses when the inverse also determines scale."""
    from experimental import bragg_anchor as anchor
    kept, delayed = _compact_plan(settings, single_tilt, relays)
    blanks = collect_blank_rows_l3(col, kept, exposure_s=1e-4)
    early, spent, seed = [], 0, None
    diag = {}
    c2 = anchor.SINGLE_TILT_C2 if single_tilt else 1.
    if anchor.visible(spec, x0, PX4, c2=c2):
        spent = 1  # Charge even an unusable image against the Bragg budget.
        early = collect_bragg_rows_l3(col, [anchor.setting(c2=c2)])
        try:
            starts = anchor.starts(spec, z0, blanks, early, require_scale=True,
                                   single_tilt=single_tilt, c2=c2, require_coil=relays)
            if starts and relays:
                from experimental import relay_start
                seed = relay_start.extend(spec, starts[-1], blanks)
            elif starts:
                seed = starts[-1]
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            diag["failure"] = str(exc)
    if seed is None:
        blanks.extend(collect_blank_rows_l3(col, delayed, exposure_s=1e-4))
    skipped = delayed if seed is not None else []
    diag.update(bragg_attempted=bool(spent), skipped_axial=sum(s["kind"]=="s1_axial" for s in skipped),
                skipped_tilt=sum(s["kind"]=="s1_tilted" for s in skipped))
    stage = "seven_optics" if relays else "three_objective" if single_tilt else "four_objective"
    record_stage(col, stage, [], diagnostics=diag)
    return blanks, early, spent, seed


def _relay_followup(col, spec, fit, reserved):
    """Spend each deferred secondary slot once, even if extraction fails."""
    from experimental import relay_ruler
    diag = {"reserved": len(reserved)}
    probes = []
    if fit["fit"].success:
        try:
            probes, forecast = relay_ruler.select(
                spec, fit["x"], fit["cov_z"], PX4, spot_moments_smooth_from_spec,
                count=len(reserved))
            diag["mean_position_sd_mm"] = forecast
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            diag["failure"] = str(exc)
    remaining = reserved[:len(reserved)-len(probes)]
    diffraction = collect_bragg_rows_l3(col, remaining) if remaining else []
    blanks = collect_blank_rows_l3(col, probes, exposure_s=1e-4) if probes else []
    diag["ruler_attempts"] = len(probes)
    record_stage(col, "relay_followup", diffraction+blanks, anchor=fit["x"], diagnostics=diag)
    return diffraction, blanks


def solve_l3(
    seed: int,
    noise: NoiseConfigL3 | None = None,
    n_bragg: int = 15,
    n_s2b: int = 10,
    z_scale: float = L3_Z_SCALE,
    diag: bool = False,
    verbose: bool = True,
    col=None,
    team: str = "edmore_v2",
    branch_policy: str = "on_residual",
    final_bragg_scatter: str = "off",
    bragg_depth: bool = False,
    bragg_anchor: bool = False,
    four_objective: bool = False,
    three_objective: bool = False,
    seven_optics: bool = False,
    ruler_only: bool = False,
    neural_checkpoint=None,
) -> tuple[dict, dict]:
    _guard_holdout(seed, diag)
    if not math.isfinite(z_scale) or z_scale <= 0:
        raise ValueError("uncertainty scale must be finite and positive")
    if final_bragg_scatter not in BRAGG_SCATTER_MODES:
        raise ValueError("Unknown final Bragg scatter mode")
    if sum((three_objective, four_objective, seven_optics, ruler_only, neural_checkpoint is not None)) > 1:
        raise ValueError("Choose only one experimental L3 protocol")
    frames = None
    if neural_checkpoint is not None:
        from experimental import neural_start
        neural_checkpoint = neural_start.checkpoint_path(neural_checkpoint)
        frames = []
    single_tilt = three_objective or seven_optics
    if branch_policy not in ("on_residual", "verify_objective"):
        raise ValueError("Unknown deterministic objective branch policy")
    t0 = time.perf_counter()
    noise = noise or NoiseConfigL3()
    if col is None:
        col = ColumnOracle("L3", seed)
    spec = l3_param_spec(col)
    centre = np.array([s[2] for s in spec], float)
    prior = np.array([s[3] for s in spec], float)


    s0_rows, curr_pairs = collect_stage0_currents(col)
    z0, upstream_info = prefit_stage0(
        spec, s0_rows, curr_pairs, return_info=True,
        record=lambda result: record_stage(col, "stage0_search", s0_rows, search=result))
    x0 = centre + z0 * prior
    if verbose:
        print(f"[seed {seed}] Stage 0: {col.state()['acquisitions']} imgs ({time.perf_counter()-t0:.1f}s)", flush=True)


    s1_sets = stage1_settings(spec, x0)
    early, spent, objective_seed = [], 0, None
    compact = single_tilt or four_objective
    if compact and n_bragg > 0:
        s1_rows, early, spent, objective_seed = _compact_stage1(
            col, spec, s1_sets, x0, z0, single_tilt=single_tilt, relays=seven_optics)
    else:
        s1_rows = collect_blank_rows_l3(col, s1_sets, exposure_s=1e-4, binning=4, neural_frames=frames)

    while True:
        rows = s0_rows + s1_rows + early
        z1_init = _causal_stage1_init(spec, s0_rows, s1_rows, curr_pairs, z0, noise, objective_seed,
                                      relay_seed=seven_optics and objective_seed is not None)
        def fit_start(start):
            return fit_joint_l3(
                spec, rows, curr_pairs=curr_pairs, z_init=start, noise=noise,
                robust=False, max_nfev=40, multistart_obj=False, multistart_p1=False, hyst_prior_reg=0.1,
            )

        fit1 = fit_start(z1_init)
        if frames is not None:
            proposal = neural_start.propose(frames, spec, z1_init, neural_checkpoint)
            alt = fit_start(proposal)
            selected = bool(alt["fit"].cost < fit1["fit"].cost and np.isfinite(alt["z"]).all())
            details = dict(physics_cost=float(fit1["fit"].cost), neural_cost=float(alt["fit"].cost),
                           selected=selected, frames=len(frames), sha256=neural_start.ROUND1B_SHA256)
            record_stage(col, "neural_start", [], diagnostics=details)
            if verbose:
                print("Neural Eyes", details, flush=True)
            if selected:
                fit1 = alt
        if not single_tilt or objective_seed is None:
            break


        opt = fit1["fit"]
        error = opt.fun[-len(spec)-2:-len(spec)]
        if opt.success and np.all(np.abs(error) <= 5.):
            break
        stage = "seven_optics_fallback" if seven_optics else "three_objective_fallback"
        record_stage(col, stage, [], diagnostics={"restored_blanks": True})
        _, delayed = _compact_plan(s1_sets, True, seven_optics)
        s1_rows.extend(collect_blank_rows_l3(col, delayed, exposure_s=1e-4))
        objective_seed = None
    from pipeline.v2.physics_diagnostics import physics_feature_diagnostics
    physics_features = physics_feature_diagnostics(s0_rows, s1_rows)
    record_stage(col, "physics_features", [], diagnostics=physics_features)
    x1 = fit1["x"]
    record_stage(col, "stage1_fit", rows, anchor=x1, z=fit1["z"])
    if verbose:
        print(f"[seed {seed}] Stage 1: {col.state()['acquisitions']} imgs ({time.perf_counter()-t0:.1f}s), "
              f"chi2_red={fit1['chi2_red']:.2f}", flush=True)


    bragg_sets = select_bragg_settings_l3(spec, x1, max_settings=n_bragg-spent,
                                        bragg_anchor=bragg_anchor and not spent,
                                        relay_pairs=seven_optics and objective_seed is not None,
                                        reserve_ruler=ruler_only)
    reserved = [st for st in bragg_sets if st.get("relay_secondary")]
    later = collect_bragg_rows_l3(col, [st for st in bragg_sets if not st.get("relay_secondary")])
    bragg_rows = early + later
    rows.extend(later)

    fit15 = fit_joint_l3(
        spec, rows, curr_pairs=curr_pairs, z_init=fit1["z"], noise=noise,
        robust=False, max_nfev=35, multistart_obj=False, hyst_prior_reg=0.1,
    )
    if (bragg_depth or bragg_anchor or compact) and bragg_rows:
        from experimental.bragg_depth import objective_depth
        from experimental.bragg_folds import propose as unfold
        depth_check = {"selected": False}
        starts = []
        if bragg_anchor or early:
            from experimental import bragg_anchor as anchor
            try:
                starts = anchor.starts(spec, fit1["z"], s1_rows, bragg_rows,
                                       single_tilt=single_tilt and objective_seed is not None,
                                       c2=anchor.SINGLE_TILT_C2 if single_tilt and early else 1.)
                depth_check["anchor_starts"] = [s.tolist() for s in starts]
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                depth_check["anchor_failure"] = str(exc)
        try:


            proposal = starts[-1] if starts else objective_depth(
                spec, fit1["z"], [r["setting"] for r in bragg_rows],
                [r["bragg"]["length_m"] for r in bragg_rows],
                [r["bragg"]["angle_mod_quarter"] for r in bragg_rows],
            )
            if not np.array_equal(proposal, fit1["z"]):
                other = fit_joint_l3(
                    spec, rows, curr_pairs=curr_pairs, z_init=proposal, noise=noise,
                    robust=False, max_nfev=35, multistart_obj=False, hyst_prior_reg=0.1,
                )
                depth_check.update(start=proposal.tolist(), original_cost=float(fit15["fit"].cost),
                                   alternative_cost=float(other["fit"].cost))
                if other["fit"].success and other["fit"].cost < fit15["fit"].cost:
                    fit15 = other
                    depth_check["selected"] = True
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            depth_check["failure"] = str(exc)
        record_stage(col, "bragg_depth", [], diagnostics=depth_check)


        try:
            opt = fit15["fit"]
            n = len(bragg_rows)
            index = len(opt.fun)-len(spec)-2*n+2*np.arange(n)
            sigma = [math.hypot(noise.bragg_px_floor*r["px"]/r["bragg"]["length_m"],
                                noise.bragg_rel_floor) for r in bragg_rows]
            proposal, check = unfold(opt.x, opt.fun, opt.jac, index, sigma,
                                     *np.array([s[4:6] for s in spec]).T)
            check["selected"] = False
            check["frames"] = [bragg_rows[i].get("frame_id") for i in check["flips"]]
            if check["flips"]:
                other = fit_joint_l3(
                    spec, rows, curr_pairs=curr_pairs, z_init=proposal, noise=noise,
                    robust=False, max_nfev=35, multistart_obj=False, hyst_prior_reg=0.1,
                )
                check.update(original_cost=float(opt.cost), alternative_cost=float(other["fit"].cost))
                if other["fit"].success and other["fit"].cost < opt.cost:
                    fit15 = other
                    check["selected"] = True
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            check = {"selected": False, "failure": str(exc)}
        record_stage(col, "bragg_folds", [], diagnostics=check)
    ruler_rows = []
    if reserved:
        extra, ruler_rows = _relay_followup(col, spec, fit15, reserved)
        bragg_rows.extend(extra)
        rows.extend(extra+ruler_rows)
        if extra or any(r.get("blank") is not None for r in ruler_rows):
            fit15 = fit_joint_l3(spec, rows, curr_pairs=curr_pairs, z_init=fit15["z"], noise=noise,
                                 robust=False, max_nfev=35, hyst_prior_reg=0.1)
    x15 = fit15["x"]
    record_stage(col, "stage15_fit", rows, anchor=x15, z=fit15["z"])
    if verbose:
        print(f"[seed {seed}] Stage 1.5 (Bragg={len(bragg_rows)}): {col.state()['acquisitions']} imgs "
              f"({time.perf_counter()-t0:.1f}s), chi2_red={fit15['chi2_red']:.2f}", flush=True)


    s2b_sets = select_deflected_blanks_l3(spec, x15, fit15["H"], count=n_s2b)
    s2b_rows = collect_blank_rows_l3(col, s2b_sets, exposure_s=1e-4, binning=4)
    record_stage(col, "stage2b_original", s2b_rows, anchor=x15)

    if s2b_rows:
        valid_b = [r for r in s2b_rows if r.get("blank") is not None]
        if valid_b:
            p_chk = spot_moments_smooth_from_spec(
                spec, x15[None], [r["setting"] for r in valid_b],
                px=np.array([r["px"] for r in valid_b]), half=np.array([r["half"] for r in valid_b]), ld=40.0,
            )[0]
            for i_b, rb in enumerate(valid_b):
                if math.hypot(*(p_chk[i_b, :2] - rb["blank"][:2])) / rb["px"] > 4.0:
                    selected = reject_blank(rb, "stage2b_prediction_guard", threshold_px=4.0)
                    s2b_rows[next(j for j, r in enumerate(s2b_rows) if r is rb)] = selected
    record_stage(col, "stage2b_selected", s2b_rows, anchor=x15)
    rows.extend(s2b_rows)


    theta_up = spec_to_params(spec, x15, apply_up_hyst=True)
    af = afg.autofocus_and_acquire_grating(
        col, "L3", theta_up, max_autofocus_shots=4,
        acquire_fn=lambda c, exposure_s, binning: camera_image_safe(c, exposure_s, binning, "af"),
        verbose=False,
    )

    grat_und_rows = []
    grat_defl_rows = []
    base_grat_row = None
    grat_bin = 2
    focus_knob = af["design"]["knob"]
    if af["grating_snap"] is not None:
        base_st = {
            "lens": full_lens_dict(af["grating_setting"]["lens"]),
            "deflector": {},
            "down": [],
        }
        snap0 = af["grating_snap"]
        px0 = float(snap0["pixel_size_m"])
        grat_bin = int(round(px0 / PX1))
        xs0, c0, per0, shot0 = measure_grating_clean_l3(
            np.asarray(snap0["image"]), px0, float(snap0["electrons"]),
            spec, x15, base_st, undeflected=True,
        )
        z20_init = fit15["z"].copy()
        if len(xs0) >= 4:
            base_grat_row = {
                "kind": "grat_und",
                "frame_id": snap0.get("_replay_frame_id"),
                "setting": base_st,
                "blank": None,
                "bragg": None,
                "cells": (xs0, c0),
                "per_m": per0,
                "shot_m": shot0,
                "px": px0,
                "beam_current_A": float(snap0["beam_current_A"]) if snap0.get("beam_current_A", 0.0) > 0.0 else None,
            }
            grat_und_rows.append(base_grat_row)
            rows.append(base_grat_row)

            j_oz = _spec_cols(spec)[("objective_lens", "z_mm")]
            lo_oz, hi_oz = spec[j_oz][4], spec[j_oz][5]
            z_grid = np.clip(z20_init[j_oz] + np.linspace(-0.75, 0.75, 17), lo_oz + 1e-4, hi_oz - 1e-4)
            Z_try = np.tile(z20_init, (len(z_grid), 1))
            Z_try[:, j_oz] = z_grid
            X_try = centre + Z_try * prior
            p_try = grating_cells_from_spec(spec, X_try, [base_st], [xs0], area_quad=False, ld=32.0)[:, 0, :len(xs0), :]
            errs = np.mean(np.sum((p_try - c0[None, :, :]) ** 2, axis=2), axis=1)
            errs = np.where(np.isfinite(errs), errs, np.inf)
            if np.isfinite(np.min(errs)):
                z20_init[j_oz] = float(z_grid[int(np.argmin(errs))])


        fit20 = fit_joint_l3(
            spec, rows, curr_pairs=curr_pairs, z_init=z20_init, noise=noise,
            robust=False, max_nfev=35, hyst_prior_reg=0.1,
        )
        x20, z20 = fit20["x"], fit20["z"]
        if verbose:
            print(f"[seed {seed}] Post-AF fit20 (branch={af['design']['branch']}, base_cells={len(xs0)}): chi2_red={fit20['chi2_red']:.2f}", flush=True)


        base_l_sharp = dict(base_st["lens"])
        q_cur = _evaluate_grating_candidate_l3(spec, x20, base_l_sharp, {}, binning=grat_bin)
        if not q_cur["ok"] or q_cur.get("bragg_per", 99.0) > 0.06:
            vk0 = float(base_l_sharp[focus_knob])
            med_p0 = max(float(q_cur.get("med_per_px", 15.0)), 10.0)
            vk_best = vk0
            bp_best = float(q_cur.get("bragg_per", 99.0))
            span = 0.035 if focus_knob == "diffraction_lens" else 0.08
            for _lvl in range(3):
                grid_v = np.clip(vk_best + np.linspace(-span, span, 25), 0.15, 1.94)
                ss_v = [{"lens": {**base_l_sharp, focus_knob: float(vk)}, "deflector": {}, "down": []} for vk in grid_v]
                arms_v = bragg_smooth_from_spec(spec, x20[None], ss_v, finite_cone=False, ld=36.0)[0]
                bps = np.abs(arms_v) / (PX1 * grat_bin * med_p0)
                idx_m = int(np.argmin(bps))
                if float(bps[idx_m]) < bp_best:
                    bp_best = float(bps[idx_m])
                    vk_best = float(grid_v[idx_m])
                span = span / 10.0
            if abs(vk_best - vk0) > 1e-4:
                base_l_sharp[focus_knob] = round(vk_best, 6)
                sharp_rows = collect_grating_rows_l3(
                    col, [{"lens": base_l_sharp, "deflector": {}, "down": [], "kind": "grat_und"}],
                    spec, x20, undeflected=True, binning=grat_bin,
                )
                if sharp_rows:
                    base_grat_row = sharp_rows[0]
                    base_st = base_grat_row["setting"]
                    grat_und_rows.extend(sharp_rows)
                    rows.extend(sharp_rows)

        und_sets = select_undeflected_grating_steps_l3(spec, x20, base_l_sharp, binning=grat_bin, focus_knob=focus_knob)
        more_und = collect_grating_rows_l3(col, und_sets, spec, x20, undeflected=True, binning=grat_bin)
        grat_und_rows.extend(more_und)
        rows.extend(more_und)


        fit25 = fit_joint_l3(
            spec, rows, curr_pairs=curr_pairs, z_init=z20, noise=noise,
            robust=False, max_nfev=30, hyst_prior_reg=0.1,
        )
        record_stage(col, "stage25_before_pruning", rows, anchor=fit25["x"])
        rows = prune_grating_outliers_l3(spec, fit25["x"], rows, thr_sig=5.5)
        record_stage(col, "stage25_after_pruning", rows, anchor=fit25["x"])
        fit25 = fit_joint_l3(
            spec, rows, curr_pairs=curr_pairs, z_init=fit25["z"], noise=noise,
            robust=False, max_nfev=25, hyst_prior_reg=0.1,
        )
        x25 = fit25["x"]
        for r in rows:
            if r.get("cells") is not None and r["setting"] == base_st:
                base_grat_row = r
                break

        defl_sets = select_deflected_grating_steps_l3(spec, x25, base_l_sharp, binning=grat_bin, focus_knob=focus_knob)
        grat_defl_rows = collect_grating_rows_l3(col, defl_sets, spec, x25, undeflected=False, binning=grat_bin)
        rows.extend(grat_defl_rows)
    else:
        fit25 = fit_joint_l3(
            spec, rows, curr_pairs=curr_pairs, z_init=fit15["z"], noise=noise,
            robust=False, max_nfev=25, hyst_prior_reg=0.1,
        )
        x25 = fit25["x"]

    if verbose:
        print(f"[seed {seed}] Stage 2C (AF={af['total_shots']}, g_und={len(grat_und_rows)}, g_defl={len(grat_defl_rows)}): "
              f"{col.state()['acquisitions']} imgs ({time.perf_counter()-t0:.1f}s), chi2_red={fit25['chi2_red']:.2f}", flush=True)


    s2d_rows, blank_pairs, grating_pairs = collect_stage2d_hysteresis(col, spec, x25, base_grat_row, binning=grat_bin)
    rows.extend(s2d_rows)
    if verbose:
        print(f"[seed {seed}] Stage 2D (blank_pairs={len(blank_pairs)}, grat_pairs={len(grating_pairs)}): "
              f"{col.state()['acquisitions']} imgs ({time.perf_counter()-t0:.1f}s)", flush=True)


    t_fit0 = time.perf_counter()
    from pipeline.v2.final_fit_controller import fit_final_with_branches
    from pipeline.v2.posterior_summary import submission_posterior
    cols_final = _spec_cols(spec)
    objective_indices = [cols_final[("objective_lens", key)] for key in ("gain", "half_width_mm", "z_mm")]
    record_stage(col, "final_fit_input", rows, anchor=fit25["x"],
                 curr_pairs=curr_pairs, blank_pairs=blank_pairs, grating_pairs=grating_pairs,
                 current_run_starts={"fit1":fit1["z"], "fit15":fit15["z"]})
    fit_final = fit_final_with_branches(
        fit_joint_l3, spec, rows, curr_pairs=curr_pairs, blank_pairs=blank_pairs, grating_pairs=grating_pairs,
        z_init=fit25["z"], noise=noise, robust=False, hyst_prior_reg=0.0,
        return_model=True, polish=True, budgets=(40,120), branch_budgets=(120,),
        objective_indices=objective_indices, residual_trigger=1., branch_policy=branch_policy,
        additional_starts=[("fit1",fit1["z"]),("fit15",fit15["z"])],
        record=lambda entry: record_stage(col, "final_fit_attempt", [], diagnostics=entry),
    )
    record_stage(col, "final_before_pruning", rows, anchor=fit_final["x"],
                 curr_pairs=curr_pairs, blank_pairs=blank_pairs, grating_pairs=grating_pairs)
    rows_clean = prune_grating_outliers_l3(spec, fit_final["x"], rows, thr_sig=4.5)
    scatter_mode = final_bragg_scatter if any(r.get("bragg") for r in rows_clean) else "off"
    record_stage(col, "final_after_pruning", rows_clean, anchor=fit_final["x"],
                 final_bragg_scatter=scatter_mode,
                 curr_pairs=curr_pairs, blank_pairs=blank_pairs, grating_pairs=grating_pairs)
    n_cb = sum(len(r["cells"][0]) for r in rows if r.get("cells") is not None and not r.get("paired_only"))
    n_ca = sum(len(r["cells"][0]) for r in rows_clean if r.get("cells") is not None and not r.get("paired_only"))
    if n_ca != n_cb or scatter_mode != "off":
        preprune_controller = fit_final["final_fit_controller"]

        start = fit_final["z"] if scatter_mode == "off" else (fit_final["x"] - centre) / prior
        fit_final = fit_final_with_branches(
            fit_joint_l3, spec, rows_clean, curr_pairs=curr_pairs, blank_pairs=blank_pairs, grating_pairs=grating_pairs,
            z_init=start, noise=noise, robust=False, hyst_prior_reg=0.0, bragg_scatter=scatter_mode,
            polish=True, budgets=(35,120), enable_branches=False,
            record=lambda entry: record_stage(col, "postprune_fit_attempt", [], diagnostics=entry,
                                              final_bragg_scatter=scatter_mode),
        )
        fit_final["preprune_controller"] = preprune_controller
    t_fit = time.perf_counter() - t_fit0
    t_tot = time.perf_counter() - t0


    posterior = submission_posterior(spec, fit_final, z_scale=z_scale)
    record_stage(col, "final_posterior", [], diagnostics=posterior["metadata"],
                 releasable=posterior["releasable"], reason=posterior["reason"])
    est, ident = posterior["estimates"], posterior["identifiability"]
    sig_raw_map = posterior["sig_raw_map"]


    from pipeline.v2.validation import validate_submission
    acq = int(col.state()["acquisitions"])
    sub = dict(team=str(team),level="L3",seed=int(seed),acquisitions=acq,
               estimates=est,identifiability=ident)
    validate_submission(sub, col.hidden_parameters(), level="L3", seed=seed)
    info = {
        "seed": seed,
        "acquisitions": acq,
        "seconds": t_tot,
        "fit_seconds": t_fit,
        "uncertainty": {**uncertainty_diagnostics(fit_final, z_scale), **posterior["metadata"]},
        "final_fit_controller": fit_final["final_fit_controller"],
        "preprune_controller": fit_final.get("preprune_controller"),
        "final_bragg_scatter": scatter_mode,
        "grating_cells_removed": n_cb - n_ca,
        "polish": fit_final.get("polish"),
        "upstream_search": upstream_info,
        "physics_features": physics_features,
        "chi2_red": fit_final["chi2_red"] if np.isfinite(fit_final["chi2_red"]) else None,
        "counts": {
            "s0": len(s0_rows),
            "s1": len(s1_rows),
            "bragg": len(bragg_rows),
            **({"relay_ruler": len(ruler_rows)} if seven_optics or ruler_only else {}),
            "s2b": len(s2b_rows),
            "af": af["total_shots"],
            "grat_und": len(grat_und_rows),
            "grat_defl": len(grat_defl_rows),
            "hyst_blank_pairs": len(blank_pairs),
            "hyst_grat_pairs": len(grating_pairs),
            "total_cells": n_ca,
        },
        "sig_raw_map": sig_raw_map,
    }

    if diag:
        _print_diagnostics_l3(col, spec, rows_clean, curr_pairs, blank_pairs, grating_pairs, fit_final, sub, info)

    return sub, info


def _print_diagnostics_l3(col, spec, rows, curr_pairs, blank_pairs, grating_pairs, fit_final, sub, info):
    truth = col.truth()
    nom = col.nominal()
    x_true = np.array([truth[n][k] for n, k, *_ in spec], float)
    res = score(sub, truth, nom)
    print(f"\n=== V2 L3 seed={info['seed']}: total={res['total']:.4f} acc={res['accuracy']:.4f} "
          f"itv={res['interval']:.4f} acq={info['acquisitions']} t={info['seconds']:.1f}s "
          f"(fit={info['fit_seconds']:.1f}s) chi2_red={info['chi2_red']:.2f} ===", flush=True)
    print(f"    counts={info['counts']}", flush=True)

    for row in res["rows"]:
        el, k = row["parameter"].split(".")
        s_rep = sub["estimates"][el][k][1]
        s_raw = info["sig_raw_map"][row["parameter"]]
        z_rep = abs(row["error"]) / s_rep if s_rep > 0 else 999.0
        z_raw = abs(row["error"]) / s_raw if s_raw > 0 else 999.0
        flag = " <<<" if row["accuracy"] < 0.85 or z_rep > 2.0 else ""
        print(f"  {row['parameter']:36s} err={row['error']:+9.4g}  s_rep={s_rep:8.4g} "
              f"|e|/s={z_rep:5.2f} (raw {z_raw:5.2f}) acc={row['accuracy']:.3f} itv={row['interval']:.3f}{flag}", flush=True)

    print("  --- Residuals AT TRUTH by observable family ---", flush=True)

    c_rows = [r for r in rows if r.get("beam_current_A") is not None and r["kind"] != "s0_curr_dn"
              and not any(any(v) for v in r["setting"].get("deflector", {}).values())]
    if len(c_rows) >= 2:
        pc = log_current_from_spec(spec, x_true[None], [r["setting"] for r in c_rows])[0]
        oc = np.log([r["beam_current_A"] for r in c_rows])
        dc = (pc - oc) - np.mean(pc - oc)
        print(f"    {'curr_gen':14s} (n={len(c_rows):2d}): dlogI_rms={np.sqrt(np.mean(dc**2)):.2e} (max={np.max(np.abs(dc)):.2e})", flush=True)
    if curr_pairs:
        pu = log_current_from_spec(spec, x_true[None], [ru["setting"] for ru, _, _ in curr_pairs])[0]
        pd = log_current_from_spec(spec, x_true[None], [rd["setting"] for _, rd, _ in curr_pairs])[0]
        do = np.array([math.log(ru["beam_current_A"] / rd["beam_current_A"]) for ru, rd, _ in curr_pairs])
        e = (pu - pd) - do
        print(f"    {'curr_pairs':14s} (n={len(curr_pairs):2d}): err_rms={np.sqrt(np.mean(e**2)):.2e} (max={np.max(np.abs(e)):.2e})", flush=True)

    for kind in ("s1_gun", "s1_axial", "s1_tilted", "s1_defl", "s1_cond_rad", "s2b_defl"):
        sub_r = [r for r in rows if r["kind"] == kind and r.get("blank") is not None]
        if not sub_r:
            continue
        pxs = np.array([r["px"] for r in sub_r])
        halfs = np.array([r["half"] for r in sub_r])
        pred = ns.spot_moments_from_spec(spec, x_true[None], [r["setting"] for r in sub_r], px=pxs, half=halfs)[0]
        ce = [math.hypot(*(pred[i, :2] - r["blank"][:2])) / r["px"] for i, r in enumerate(sub_r)]
        re = [abs(pred[i, 2] - r["blank"][2]) for i, r in enumerate(sub_r) if r.get("use_radius", True)]
        r_str = f"{np.sqrt(np.mean(np.square(re))):.5f}" if re else "n/a"
        print(f"    {kind:14s} (n={len(sub_r):2d}): c_rms={np.sqrt(np.mean(np.square(ce))):.4f} px4 "
              f"(max={np.max(ce):.4f}), log_r_rms={r_str}", flush=True)

    if blank_pairs:
        for ru, rd, lname in blank_pairs:
            p = ns.spot_moments_from_spec(spec, x_true[None], [ru["setting"], rd["setting"]],
                                          px=ru["px"], half=ru["half"])[0]
            sig = math.hypot(*(ru["blank"][:2] - rd["blank"][:2])) / ru["px"]
            err = math.hypot(*((p[0, :2] - p[1, :2]) - (ru["blank"][:2] - rd["blank"][:2]))) / ru["px"]
            print(f"    hyst_b[{lname:14s}]: diff_sig={sig:6.3f} px4, diff_err={err:.4f} px4", flush=True)

    if grating_pairs:
        for ru, rd, xs_m, cu_m, cd_m, su_m, sd_m, px_g, lname in grating_pairs:
            p = grating_cells_from_spec(spec, x_true[None], [ru["setting"], rd["setting"]], [xs_m, xs_m])[0]
            d_o = (cu_m - cd_m) / px_g
            d_p = (p[0, :len(xs_m)] - p[1, :len(xs_m)]) / px_g
            sig = np.sqrt(np.mean(np.sum(d_o ** 2, axis=1)))
            err = np.sqrt(np.mean(np.sum((d_o - d_p) ** 2, axis=1)))
            print(f"    hyst_g[{lname:14s}]: n={len(xs_m):2d} diff_sig={sig:6.3f} px, diff_err={err:.4f} px", flush=True)

    b_rows = [r for r in rows if r.get("bragg") is not None]
    if b_rows:
        tr = ns.bragg_from_spec(spec, x_true[None], [r["setting"] for r in b_rows], finite_cone=True)[0]
        dl, da = [], []
        for i, r in enumerate(b_rows):
            obs = r["bragg"]
            dl.append(abs(math.log(abs(tr[i]) / obs["length_m"])))
            da.append(abs(np.angle(np.exp(4j * (np.angle(tr[i]) - obs["angle_mod_quarter"]))) / 4.0))
        print(f"    {'bragg':14s} (n={len(b_rows):2d}): dlog_rms={np.sqrt(np.mean(np.square(dl))):.5f} "
              f"(max={np.max(dl):.5f}), dang_rms={np.sqrt(np.mean(np.square(da))):.5f}", flush=True)

    for kind in ("grat_und", "grat_defl"):
        g_rows = [r for r in rows if r["kind"] == kind and r.get("cells") is not None and not r.get("paired_only")]
        if not g_rows:
            continue
        pred_c = grating_cells_from_spec(spec, x_true[None], [r["setting"] for r in g_rows],
                                         [r["cells"][0] for r in g_rows], area_quad=True)[0]
        all_z, all_px = [], []
        for i, r in enumerate(g_rows):
            obs = r["cells"][1]
            e = pred_c[i, :len(obs)] - obs
            all_px.append((e / r["px"]).ravel())
            all_z.append((e / r["shot_m"][:, None]).ravel())
        all_px = np.concatenate(all_px)
        all_z = np.concatenate(all_z)
        print(f"    {kind:14s} (n={len(g_rows):2d}, cells={len(all_px)//2:3d}): "
              f"rms={np.sqrt(np.mean(all_px**2)):.4f} px, rms/shot={np.sqrt(np.mean(all_z**2)):.2f}x", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[3, 5, 7])
    ap.add_argument("--z-scale", type=float, default=L3_Z_SCALE)
    ap.add_argument("--diag", action="store_true")
    args = ap.parse_args()

    totals, accs, itvs, acqs, times, fit_times = [], [], [], [], [], []
    fam_stats = {}
    for seed in args.seeds:
        _guard_holdout(seed, True)
        sub, info = solve_l3(seed, z_scale=args.z_scale, diag=args.diag)
        o = ColumnOracle("L3", seed)
        res = score(sub, o.truth(), o.nominal())
        totals.append(res["total"])
        accs.append(res["accuracy"])
        itvs.append(res["interval"])
        acqs.append(info["acquisitions"])
        times.append(info["seconds"])
        fit_times.append(info["fit_seconds"])
        for row in res["rows"]:
            el, k = row["parameter"].split(".")
            s = sub["estimates"][el][k][1]
            fam = o.nominal()[el]["kind"] + "." + k
            fam_stats.setdefault(fam, []).append((abs(row["error"]), abs(row["error"]) / s, row["accuracy"], row["interval"]))
        if not args.diag:
            print(f"seed={seed:3d}: total={res['total']:.4f} acc={res['accuracy']:.4f} "
                  f"itv={res['interval']:.4f} acq={info['acquisitions']} t={info['seconds']:.1f}s "
                  f"(fit={info['fit_seconds']:.1f}s) chi2={info['chi2_red']:.2f}", flush=True)

    print(f"\n=== V2 L3 SUMMARY over seeds {args.seeds} ===")
    print(f"  mean total={np.mean(totals):.4f} (min={np.min(totals):.4f})  "
          f"acc={np.mean(accs):.4f}  itv={np.mean(itvs):.4f}  "
          f"acq={np.mean(acqs):.1f}  t={np.mean(times):.1f}s (fit={np.mean(fit_times):.1f}s)")
    for fam, vals in sorted(fam_stats.items()):
        arr = np.array(vals)
        print(f"  {fam:28s}: MAE={arr[:,0].mean():.5g}  med|e|/s={np.median(arr[:,1]):.2f}  "
              f"cov2s={np.mean(arr[:,1]<=2.0):.2f}  acc={arr[:,2].mean():.3f}  itv={arr[:,3].mean():.3f}")


if __name__ == "__main__":
    main()
