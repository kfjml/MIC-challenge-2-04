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
for p in (
    str(ROOT_DIR),
    str(PIPELINE_DIR),
    str(ROOT_DIR / "analytic"),
    str(ROOT_DIR / "EDMORE" / "vendor" / "talos-twin"),
    str(ROOT_DIR / "EDMORE" / "vendor" / "emtwin"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import bragg
import column_fit as cf
import fastsim as fs
import l1
from pipeline.v2.instrument_profile import PROFILE
from pipeline.v2.solve import _guard_holdout
from pipeline.v2 import exact_upstream as eu
from pipeline.v2 import nonlinear_spots as ns
from pipeline.v2.diagnostics import uncertainty_diagnostics
from pipeline.v2.measurements import CameraFrame
from pipeline.v2.common import build_validated_submission, camera_image_safe, honest_posterior_1d
from pipeline.v2.level2 import (
    _NODE4,
    _trace_mag_smooth,
    bragg_smooth_from_spec,
    gun_spot_from_spec,
)
from tem_twin3.column_oracle import ColumnOracle
from tem_twin3.column_oracle.score import score

BASE_OFF = {n: 0.0 for n in fs.LENSES if n not in ("c1_lens", "c2_lens")}
WIDE_ILLUM = {"c3_lens": 0.0, "mini_condenser": 1.8}
PX2 = 2 * PROFILE.pixel_m
PX4 = 4 * PROFILE.pixel_m
HALF_CAM = PROFILE.half_camera_m
MAX_SIM_ELECTRONS = float(PROFILE.max_electrons)
CRYSTAL_SCATTER_FRAC = PROFILE.crystal_scatter_fraction


def _build_disc21():
    pts = [(0.0, 0.0)]
    for rad, m in ((0.5, 4), (0.8, 8), (1.0, 8)):
        for k in range(m):
            ang = 2.0 * math.pi * k / m
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    return np.ascontiguousarray(pts, dtype=np.float64)


_U21 = _build_disc21()
_MONO3 = np.ascontiguousarray(
    [(m, n) for d in range(4) for m in range(d + 1) for n in [d - m]], dtype=np.int64
)
_V21 = np.column_stack([(_U21[:, 0] ** m) * (_U21[:, 1] ** n) for m, n in _MONO3])
_PINV3 = np.ascontiguousarray(np.linalg.pinv(_V21))  # (10, 21)


@nb.njit(cache=True, fastmath=True, inline="always")
def _eval_poly3_xy(u, v, cf_xy, mono):
    xp = np.ones(4)
    yp = np.ones(4)
    for i in range(1, 4):
        xp[i] = xp[i - 1] * u
        yp[i] = yp[i - 1] * v
    x = 0.0; y = 0.0
    a = 0.0; b = 0.0; c = 0.0; d = 0.0
    for j in range(10):
        m = mono[j, 0]
        n = mono[j, 1]
        base = xp[m] * yp[n]
        du = m * xp[m - 1] * yp[n] if m > 0 else 0.0
        dv = n * xp[m] * yp[n - 1] if n > 0 else 0.0
        cx = cf_xy[j, 0]; cy = cf_xy[j, 1]
        x += cx * base; y += cy * base
        a += cx * du; b += cx * dv
        c += cy * du; d += cy * dv
    return x, y, a, b, c, d


@nb.njit(cache=True, fastmath=True, inline="always")
def _eval_poly3_tp(u, v, cf_tp, mono):
    xp = np.ones(4)
    yp = np.ones(4)
    for i in range(1, 4):
        xp[i] = xp[i - 1] * u
        yp[i] = yp[i - 1] * v
    tx = 0.0; ty = 0.0
    for j in range(10):
        base = xp[mono[j, 0]] * yp[mono[j, 1]]
        tx += cf_tp[j, 0] * base
        ty += cf_tp[j, 1] * base
    return tx, ty


@nb.njit(cache=True, fastmath=True)
def _illum_poly3_one(L, D, z_ap, rap, u21, pinv3, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    cm0 = eu.CM_NOM
    M0c, ra_a, rb_a, cs_a, sn_a = ns._paraxial_source_to_zconst_and_ap(
        L, z_ap, cm0, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
    )
    inv_rb = 1.0 / rb_a
    sx = np.empty(21); sy = np.empty(21); sxp = np.empty(21); syp = np.empty(21)
    for k in range(21):
        ux = u21[k, 0] * rap
        uy = u21[k, 1] * rap
        tx = inv_rb * (cs_a * ux + sn_a * uy)
        ty = inv_rb * (-sn_a * ux + cs_a * uy)
        sx[k] = M0c[0, 2] * tx + M0c[0, 3] * ty
        sy[k] = M0c[1, 2] * tx + M0c[1, 3] * ty
        sxp[k] = M0c[2, 2] * tx + M0c[2, 3] * ty
        syp[k] = M0c[3, 2] * tx + M0c[3, 3] * ty

    _trace_mag_smooth(L, D, sx, sy, sxp, syp, eu.Z_CONST, eu.Z_SPEC, cm0, ld, df, hmax)

    cf_xy = np.zeros((10, 2))
    cf_tp = np.zeros((10, 2))
    for j in range(10):
        s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
        for k in range(21):
            w = pinv3[j, k]
            s0 += w * sx[k]; s1 += w * sy[k]
            s2 += w * sxp[k]; s3 += w * syp[k]
        cf_xy[j, 0] = s0; cf_xy[j, 1] = s1
        cf_tp[j, 0] = s2; cf_tp[j, 1] = s3
    return cf_xy, cf_tp


@nb.njit(cache=True, fastmath=True, inline="always")
def _invert_poly3_pt(xq, yq, x0, y0, a0, b0, c0, d0, det0, idet0, cf_xy, mono3):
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
        px_e, py_e, a, b, c, d = _eval_poly3_xy(u, v, cf_xy, mono3)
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
    return u, v, abs(det)


@nb.njit(cache=True, fastmath=True)
def _invert_poly3_batch(xs, cf_xy, mono3):
    K = xs.shape[0]
    U_out = np.empty((K, 2))
    x0 = cf_xy[0, 0]; y0 = cf_xy[0, 1]
    _, _, a0, b0, c0, d0 = _eval_poly3_xy(0.0, 0.0, cf_xy, mono3)
    det0 = a0 * d0 - b0 * c0
    if abs(det0) < 1e-30:
        U_out[:] = 1e9
        return U_out
    idet0 = 1.0 / det0
    for k in range(K):
        u, v, _ = _invert_poly3_pt(xs[k, 0], xs[k, 1], x0, y0, a0, b0, c0, d0, det0, idet0, cf_xy, mono3)
        U_out[k, 0] = u; U_out[k, 1] = v
    return U_out


@nb.njit(cache=True, fastmath=True)
def _cells_l1_one(L, D, z_ap, pts, npt, rap, u21, pinv3, mono3, node4, bragg_frac,
                  phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out):
    cm0 = eu.CM_NOM
    cf_xy, cf_tp = _illum_poly3_one(
        L, D, z_ap, rap, u21, pinv3, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax
    )
    x0 = cf_xy[0, 0]; y0 = cf_xy[0, 1]
    _, _, a0, b0, c0, d0 = _eval_poly3_xy(0.0, 0.0, cf_xy, mono3)
    det0 = a0 * d0 - b0 * c0
    idet0 = 1.0 / det0 if abs(det0) > 1e-30 else 0.0

    K4 = 4 * npt
    use_bragg = bragg_frac > 0.0
    ntot = 9 * npt if use_bragg else K4
    rx = np.empty(ntot); ry = np.empty(ntot)
    rxp = np.empty(ntot); ryp = np.empty(ntot)
    ws = np.empty(K4)
    th = ns.bragg_angle(0.0)
    kdx = np.array([0.0, th, -th, 0.0, 0.0])
    kdy = np.array([0.0, 0.0, 0.0, th, -th])

    for k in range(npt):
        for q in range(4):
            idx = 4 * k + q
            xq = pts[k, 0] + node4[q, 0]
            yq = pts[k, 1] + node4[q, 1]
            u, v, adet = _invert_poly3_pt(xq, yq, x0, y0, a0, b0, c0, d0, det0, idet0, cf_xy, mono3)
            tx, ty = _eval_poly3_tp(u, v, cf_tp, mono3)
            rx[idx] = xq; ry[idx] = yq
            rxp[idx] = tx; ryp[idx] = ty
            ws[idx] = 1.0 / max(adet, 1e-30)
        if use_bragg:
            uc, vc, _ = _invert_poly3_pt(pts[k, 0], pts[k, 1], x0, y0, a0, b0, c0, d0, det0, idet0, cf_xy, mono3)
            txc, tyc = _eval_poly3_tp(uc, vc, cf_tp, mono3)
            base = K4 + 5 * k
            for o in range(5):
                rx[base + o] = pts[k, 0]; ry[base + o] = pts[k, 1]
                rxp[base + o] = txc + kdx[o]; ryp[base + o] = tyc + kdy[o]

    _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)

    for k in range(npt):
        wsum = 0.0; cx = 0.0; cy = 0.0
        for q in range(4):
            idx = 4 * k + q
            w = ws[idx]
            wsum += w
            cx += w * rx[idx]; cy += w * ry[idx]
        cx /= wsum; cy /= wsum
        if use_bragg:
            base = K4 + 5 * k
            bx_m = 0.25 * (rx[base + 1] + rx[base + 2] + rx[base + 3] + rx[base + 4])
            by_m = 0.25 * (ry[base + 1] + ry[base + 2] + ry[base + 3] + ry[base + 4])
            cx += bragg_frac * (bx_m - rx[base])
            cy += bragg_frac * (by_m - ry[base])
        out[k, 0] = cx; out[k, 1] = cy


@nb.njit(cache=True, parallel=True, fastmath=True)
def _cells_l1_batch_nb(Ls, Ds, z_aps, pts_arr, npts, rap, u21, pinv3, mono3, node4, bragg_frac,
                       phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    N = Ls.shape[0]
    Kmax = pts_arr.shape[1]
    out = np.zeros((N, Kmax, 2))
    for i in nb.prange(N):
        if npts[i] > 0:
            _cells_l1_one(
                Ls[i], Ds[i], z_aps[i], pts_arr[i], npts[i], rap, u21, pinv3, mono3, node4, bragg_frac,
                phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out[i],
            )
    return out


@nb.njit(cache=True, fastmath=True)
def _point_rays_l1_one(L, D, z_ap, pts, npt, rap, u21, pinv3, mono3,
                       phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out):
    cm0 = eu.CM_NOM
    cf_xy, cf_tp = _illum_poly3_one(
        L, D, z_ap, rap, u21, pinv3, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax
    )
    x0 = cf_xy[0, 0]; y0 = cf_xy[0, 1]
    _, _, a0, b0, c0, d0 = _eval_poly3_xy(0.0, 0.0, cf_xy, mono3)
    det0 = a0 * d0 - b0 * c0
    idet0 = 1.0 / det0 if abs(det0) > 1e-30 else 0.0
    rx = np.empty(npt); ry = np.empty(npt); rxp = np.empty(npt); ryp = np.empty(npt)
    for k in range(npt):
        xq = pts[k, 0]; yq = pts[k, 1]
        u, v, _ = _invert_poly3_pt(xq, yq, x0, y0, a0, b0, c0, d0, det0, idet0, cf_xy, mono3)
        tx, ty = _eval_poly3_tp(u, v, cf_tp, mono3)
        rx[k] = xq; ry[k] = yq; rxp[k] = tx; ryp[k] = ty
    _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
    for k in range(npt):
        out[k, 0] = rx[k]; out[k, 1] = ry[k]


def grating_cells_from_spec(spec, X, settings, pts_list, default_lens=1.0,
                            bragg_frac=CRYSTAL_SCATTER_FRAC, ld=36.0, df=0.25, hmax=4e-3):
    """Deduplicated smooth breakpoint-clamped RK4 grating cell centroids (deg-3 disc + 25% Bragg)."""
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
        L_list.append(Ls); D_list.append(Ds); ap_list.append(aps)
        pts_jobs.append(p_pad); npts_jobs.append(np.full(M, len(pts), dtype=np.int64))
        inv_list.append(offset + inv)
        offset += M

    raw = _cells_l1_batch_nb(
        np.concatenate(L_list, axis=0),
        np.concatenate(D_list, axis=0),
        np.concatenate(ap_list, axis=0),
        np.concatenate(pts_jobs, axis=0),
        np.concatenate(npts_jobs, axis=0),
        eu.RAP_NOM, _U21, _PINV3, _MONO3, _NODE4, float(bragg_frac),
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), float(df), float(hmax),
    )
    return [raw[inv_list[s], : len(pts_list[s]), :] for s in range(S)]


def _predict_points_rk4(spec, x_vec, st, pts, ld=36.0, df=0.25, hmax=4e-3):
    L, D, apz, _ = eu.encode_LD_batch(spec, np.asarray(x_vec, float)[None], [st], default_lens=1.0)
    pts_a = np.ascontiguousarray(pts, dtype=np.float64)
    out = np.empty((len(pts_a), 2), dtype=np.float64)
    _point_rays_l1_one(
        L[0], D[0], float(apz[0]), pts_a, len(pts_a), eu.RAP_NOM, _U21, _PINV3, _MONO3,
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), float(df), float(hmax), out,
    )
    return out


def _illumination_disc_and_U(spec, x_vec, st, xs_pts):
    L, D, apz, _ = eu.encode_LD_batch(spec, np.asarray(x_vec, float)[None], [st], default_lens=1.0)
    cf_xy, _ = _illum_poly3_one(
        L[0], D[0], float(apz[0]), eu.RAP_NOM, _U21, _PINV3,
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        36.0, 0.25, 4e-3,
    )
    U = _invert_poly3_batch(np.ascontiguousarray(xs_pts, dtype=np.float64), cf_xy, _MONO3)
    return cf_xy[0].copy(), U


def _acquire_one(col, lens_cmd: dict, defl_cmd: dict, specimen: bool, exposure_s: float, binning: int):
    col.reset()
    for n, v in lens_cmd.items():
        col.set_lens(n, float(v))
    for n, xy in defl_cmd.items():
        col.set_deflector(n, float(xy[0]), float(xy[1]))
    col.set_specimen(bool(specimen))
    return camera_image_safe(col, exposure_s, binning, {"lens": lens_cmd, "deflector": defl_cmd})


def _full_lens_dict(lens_partial: dict) -> dict:
    out = {n: 1.0 for n in fs.LENSES}
    out.update(lens_partial)
    return out


def stage1_settings() -> list[dict]:
    """28 L1-only isolated blank probes: 4 lenses x (4 axial + 2 tilted) + 2 deflectors x 2."""
    out = []
    for n in l1.L1_LENSES:
        for v in (0.3, 0.65, 1.0, 1.35):
            out.append({"lens": {**BASE_OFF, n: v}, "deflector": {}, "down": [], "kind": "s1_axial"})
        for v in (0.45, 0.8):
            out.append({"lens": {**BASE_OFF, n: v}, "deflector": {"beam_deflector_upper": (4.0, 0.0)},
                        "down": [], "kind": "s1_tilted"})
    for n in l1.L1_DEFL:
        for ld in ({}, {"diffraction_lens": 0.5}):
            out.append({"lens": {**BASE_OFF, **ld}, "deflector": {n: (6.0, 0.0)}, "down": [], "kind": "s1_defl"})
    return out


def collect_blank_rows(col, settings: list[dict], exposure_s: float = 3e-5, binning: int = 4) -> list[dict]:
    rows = []
    for st in settings:
        snap = _acquire_one(col, st["lens"], st["deflector"], False, exposure_s, binning)
        if snap is None:
            continue
        frame = CameraFrame.from_snapshot(snap)
        stats = frame.blank()
        obs = stats["blank"]
        px = frame.pixel_m
        rad_px = math.exp(obs[2]) / px if obs is not None else 0.0
        use_r = bool(st.get("use_radius", True)) and (rad_px >= 1.5)
        rows.append({
            "kind": st["kind"],
            "setting": {"lens": _full_lens_dict(st["lens"]), "deflector": dict(st["deflector"]), "down": []},
            **stats,
            "use_radius": use_r,
            "use_finite": st.get("use_finite", bool(st["deflector"])),
        })
    return rows


def _predict_paraxial_batch(spec, X: np.ndarray, settings: list[dict]):
    X = np.atleast_2d(X)
    N, S = len(X), len(settings)
    full_sets = [
        {"lens": _full_lens_dict(st.get("lens", {})), "deflector": st.get("deflector", {}), "down": []}
        for st in settings
    ]
    enc = l1.encode_batch(spec, X, full_sets)
    maps = np.empty((N * S, 42))
    fs._run_batch_nb(*enc, maps)
    ap = fs.D["apertures"]["c2_aperture"]
    z_ap = np.full(N * S, ap["z"])
    beam = cf._blank_features(
        enc[0], enc[1], enc[2], maps, z_ap, ap["diameter"] / 2.0, fs.D["source_size_fwhm"] / 2.3548
    ).reshape(N, S, 3)
    return enc, maps, beam


def select_bragg_settings(spec, x_est: np.ndarray, max_settings: int = 8) -> list[dict]:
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
        grid = [(v1, v2) for v1 in (0.3, 0.4, 0.5, 0.6) for v2 in (0.45, 0.65, 0.85, 1.05, 1.25, 1.45)]
        ss = [{"lens": {**BASE_OFF, n1: v1, n2: v2}, "deflector": {}, "down": []} for v1, v2 in grid]
        enc, maps, beam = _predict_paraxial_batch(spec, x_est[None], ss)
        tr_lin = bragg.angular_transfer(maps)
        good_idx = []
        for i in range(len(ss)):
            arm_px = abs(tr_lin[i]) / PX4
            rad_px = math.exp(beam[0, i, 2]) / PX4
            if 95.0 <= arm_px <= 360.0 and rad_px < 0.17 * arm_px and arm_px + 2.5 * rad_px < 445.0 and rad_px >= 1.2:
                good_idx.append((i, arm_px, rad_px))
        if not good_idx:
            continue
        ss_g = [ss[g[0]] for g in good_idx]
        tr_fin = bragg_smooth_from_spec(spec, x_est[None], ss_g, finite_cone=True)[0]
        pair_best = []
        for k, (i, arm_px, rad_px) in enumerate(good_idx):
            arm_fin = abs(tr_fin[k]) / PX4
            nl_len = abs(abs(tr_fin[k]) - abs(tr_lin[i])) / max(abs(tr_lin[i]), 1e-12)
            nl_ang = abs(np.angle(np.exp(4j * (np.angle(tr_fin[k]) - np.angle(tr_lin[i])))) / 4.0)
            nl_rel = math.hypot(nl_len, nl_ang)
            if nl_rel > 0.06 or not (95.0 <= arm_fin <= 360.0) or arm_fin + 2.5 * rad_px > 445.0:
                continue
            q = (arm_fin / max(rad_px, 3.0)) / (1.0 + 20.0 * nl_rel)
            pair_best.append((q, ss[i], n1, n2))
        pair_best.sort(key=lambda t: -t[0])
        if pair_best:
            primary.append(pair_best[0])

            v_main = pair_best[0][1]["lens"]
            for alt in pair_best[1:]:
                v_alt = alt[1]["lens"]
                if abs(v_main[n2] - v_alt[n2]) >= 0.35 or abs(v_main[n1] - v_alt[n1]) >= 0.2:
                    secondary.append(alt)
                    break

    primary.sort(key=lambda t: -t[0])
    secondary.sort(key=lambda t: -t[0])
    chosen = [{**st, "kind": "bragg"} for _, st, *_ in (primary + secondary)[:max_settings]]
    return chosen


def collect_bragg_rows(col, settings: list[dict]) -> list[dict]:
    rows = []
    for st in settings:
        snap = _acquire_one(col, st["lens"], {}, True, 1.2e-4, 4)
        if snap is None:
            continue
        frame = CameraFrame.from_snapshot(snap)
        try:
            obs = frame.diffraction()
        except ValueError:
            continue
        rows.append({
            "kind": "bragg",
            "setting": {"lens": _full_lens_dict(st["lens"]), "deflector": {}, "down": []},
            "bragg": obs,
            "px": frame.pixel_m,
        })
    return rows


def select_obj_deflected_settings(spec, x_est: np.ndarray, H_cur: np.ndarray, count: int = 10) -> list[dict]:
    """Select compact, high-Fisher-info obj=1 (on-axis) + downstream + image_deflector blank spots."""
    sig0 = np.array([s[3] for s in spec])
    combos = [
        {"objective_lens": 1.0, "diffraction_lens": 0.7},
        {"objective_lens": 1.0, "diffraction_lens": 1.0},
        {"objective_lens": 1.0, "diffraction_lens": 1.3},
        {"objective_lens": 1.0, "intermediate_lens": 0.75},
        {"objective_lens": 1.0, "projector_lens_1": 0.75},
        {"objective_lens": 1.0, "projector_lens_2": 1.0},
        {"objective_lens": 1.0, "projector_lens_2": 1.35},
        {"objective_lens": 1.0, "diffraction_lens": 1.0, "intermediate_lens": 0.6},
        {"objective_lens": 1.0, "diffraction_lens": 0.85, "intermediate_lens": 0.85},
        {"objective_lens": 1.0, "diffraction_lens": 1.0, "projector_lens_2": 1.0},
        {"objective_lens": 1.0, "intermediate_lens": 1.0, "projector_lens_1": 0.8},
        {"objective_lens": 1.0, "intermediate_lens": 0.8, "projector_lens_2": 1.0},
        {"objective_lens": 1.0, "projector_lens_1": 1.0, "projector_lens_2": 1.0},
        {"objective_lens": 1.0, "projector_lens_1": 0.8, "projector_lens_2": 1.2},
    ]
    pool = []
    base_sets = [{"lens": {**BASE_OFF, **ld}, "deflector": {}, "down": []} for ld in combos]
    _, _, b0 = _predict_paraxial_batch(spec, x_est[None], base_sets)
    for i, ld in enumerate(combos):
        r_px = math.exp(b0[0, i, 2]) / PX4
        if not (4.0 <= r_px <= 55.0):
            continue
        lcmd = {**BASE_OFF, **ld}
        for dn in l1.L1_DEFL:
            st1 = {"lens": lcmd, "deflector": {dn: (1.0, 0.0)}, "down": []}
            _, _, b1 = _predict_paraxial_batch(spec, x_est[None], [st1])
            disp1 = float(np.hypot(b1[0, 0, 0], b1[0, 0, 1]))
            if disp1 < 1e-6:
                continue
            amp = min(6.0, max(0.3, (0.36 * HALF_CAM - r_px * PX4) / disp1))
            if disp1 * amp + r_px * PX4 > 0.65 * HALF_CAM:
                continue
            pool.append({
                "lens": _full_lens_dict(lcmd), "deflector": {dn: (round(amp, 3), 0.0)}, "down": [],
                "kind": "obj_defl", "use_radius": False, "use_finite": True,
            })
    if not pool:
        return []
    h = 4e-4
    npar = len(spec)
    X_fd = np.vstack([x_est, x_est + h * sig0 * np.eye(npar)])
    B_fd = gun_spot_from_spec(spec, X_fd, pool, ld=34.0)
    dC = (B_fd[1:, :, :2] - B_fd[0:1, :, :2]) / h
    c_sig = 0.07 * PX4
    H = H_cur.copy()
    chosen = []
    for _ in range(min(count, len(pool))):
        cov = np.linalg.inv(H)
        cur_sd = np.sum(np.sqrt(np.maximum(np.diag(cov), 1e-30)))
        best_i, best_gain = None, -1.0
        for i in range(len(pool)):
            if i in chosen:
                continue
            Ji = (dC[:, i, :] / c_sig).T
            Hi = H + Ji.T @ Ji
            sd_i = np.sum(np.sqrt(np.maximum(np.diag(np.linalg.inv(Hi)), 1e-30)))
            gain = cur_sd - sd_i
            if gain > best_gain:
                best_gain, best_i = gain, i
        if best_i is None:
            break
        chosen.append(best_i)
        Ji = (dC[:, best_i, :] / c_sig).T
        H = H + Ji.T @ Ji
    return [pool[i] for i in chosen]


def _evaluate_grating_candidate(spec, x_est: np.ndarray, lens_cmd: dict, defl_cmd: dict,
                                u_max: float = 0.84, nmax: int = 4) -> dict:
    st = {"lens": _full_lens_dict(lens_cmd), "deflector": dict(defl_cmd), "down": []}
    idx = np.array([(i, j) for i in range(-nmax, nmax + 1) for j in range(-nmax, nmax + 1)], float)
    xs = (idx + (1.0 + l1.BAR) / 2.0) * l1.P
    corners_off = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]) * l1.P
    all_c = (xs[:, None, :] + corners_off[None, :, :]).reshape(-1, 2)
    _, U_c = _illumination_disc_and_U(spec, x_est, st, all_c)
    u_rad = np.linalg.norm(U_c, axis=1).reshape(len(xs), 4).max(axis=1)
    xs_in = xs[u_rad <= u_max]
    if len(xs_in) < 6:
        return {"ok": False, "n_cells": int(len(xs_in)), "reason": "few_disc_cells"}
    K = len(xs_in)
    q_all = np.vstack([xs_in, xs_in + [l1.P / 2.0, 0.0], xs_in + [0.0, l1.P / 2.0]])
    pred = _predict_points_rk4(spec, x_est, st, q_all)
    c0, cx, cy = pred[:K], pred[K:2 * K], pred[2 * K:]
    Jloc = np.stack([(cx - c0) / (l1.P / 2.0), (cy - c0) / (l1.P / 2.0)], -1)
    arm_b = bragg_smooth_from_spec(spec, x_est[None], [st], finite_cone=False)[0, 0]
    bragg_px = float(abs(arm_b) / PX2)
    good = 0
    pers, max_cond = [], 0.0
    for k in range(K):
        sv = np.linalg.svd(Jloc[k], compute_uv=False)
        if sv[1] <= 1e-6:
            continue
        cond = sv[0] / sv[1]
        per = sv[1] * l1.P / PX2
        if cond > 1.24 or per < 10.0:
            continue
        if np.max(np.abs(c0[k])) + sv[0] * 0.7 * l1.P > 0.85 * HALF_CAM:
            continue
        good += 1
        pers.append(per)
        max_cond = max(max_cond, cond)
    med_per = float(np.median(pers)) if pers else 0.0

    bragg_per = bragg_px / max(med_per, 1.0)
    ok = (good >= 8) and (bragg_per <= 0.12) and (max_cond <= 1.24)
    return {"ok": ok, "n_cells": good, "med_per_px": med_per, "bragg_px": bragg_px,
            "bragg_per": bragg_per, "max_cond": float(max_cond)}


def select_undeflected_grating_settings(spec, x_est: np.ndarray) -> tuple[dict, list[dict]]:
    """Choose adaptive base focus (staying at nominal design conjugation whenever sharp!) + single- & 2-lens steps."""
    def _find_single_lens_steps(base_cand: dict) -> list[dict]:
        steps_out = []
        for n in l1.L1_LENSES:
            v0 = base_cand.get(n, 1.0)
            for sign in (-1.0, +1.0):
                chosen_v = None
                for delta in (0.08, 0.06, 0.045, 0.03, 0.02, 0.015):
                    v = round(v0 * (1.0 + sign * delta), 4)
                    l_try = {**base_cand, n: v}
                    qt = _evaluate_grating_candidate(spec, x_est, l_try, {})
                    if qt["ok"] and qt["n_cells"] >= 10:
                        chosen_v = v
                        break
                if chosen_v is not None:
                    steps_out.append({"lens": {**base_cand, n: chosen_v}, "deflector": {}, "kind": "grat_und"})
        return steps_out

    def _search_focus_2d(require_min_steps: int = 0) -> tuple[dict | None, list[dict] | None]:
        grid_l = []
        for dl in np.linspace(0.84, 1.16, 11):
            grid_l.append({**WIDE_ILLUM, "diffraction_lens": round(float(dl), 3)})
            for p2 in (0.75, 0.85, 0.92, 1.10, 1.25):
                grid_l.append({**WIDE_ILLUM, "diffraction_lens": round(float(dl), 3),
                               "projector_lens_2": round(float(p2), 3)})
            for il in (0.90, 1.10):
                grid_l.append({**WIDE_ILLUM, "diffraction_lens": round(float(dl), 3),
                               "intermediate_lens": round(float(il), 3)})
        ss_pre = [{"lens": l_try, "deflector": {}, "down": []} for l_try in grid_l]
        _, maps_pre, _ = _predict_paraxial_batch(spec, x_est[None], ss_pre)
        A_pre = maps_pre[:, 38:42].reshape(-1, 2, 2)
        tr_pre = np.abs(bragg.angular_transfer(maps_pre)) / PX2
        per_pre = np.linalg.norm(A_pre[:, :, 0], axis=1) * l1.P / PX2
        bragg_per_pre = tr_pre / np.maximum(per_pre, 1e-6)
        dev_pre = np.array([sum((l_try.get(n, 1.0) - 1.0) ** 2 for n in l1.L1_LENSES) for l_try in grid_l])
        score_pre = bragg_per_pre + 0.5 * dev_pre + np.where(per_pre < 12.0, 2.0, 0.0)

        if require_min_steps <= 0:
            best = (q0["bragg_per"], dict(WIDE_ILLUM)) if q0["ok"] else None
            for idx_c in np.argsort(score_pre)[:14]:
                l_try = grid_l[int(idx_c)]
                qt = _evaluate_grating_candidate(spec, x_est, l_try, {})
                if qt["ok"] and qt["n_cells"] >= 10:
                    dev = sum((l_try.get(n, 1.0) - 1.0) ** 2 for n in l1.L1_LENSES)
                    pen = qt["bragg_per"] + 0.4 * dev
                    if best is None or pen < best[0]:
                        best = (pen, l_try)
            return (best[1], None) if best is not None else (None, None)

        best_enough = None
        best_any = None
        for idx_c in np.argsort(score_pre)[:18]:
            l_try = grid_l[int(idx_c)]
            qt = _evaluate_grating_candidate(spec, x_est, l_try, {})
            if not (qt["ok"] and qt["n_cells"] >= 10):
                continue
            cand_steps = _find_single_lens_steps(l_try)
            dev = sum((l_try.get(n, 1.0) - 1.0) ** 2 for n in l1.L1_LENSES)
            pen = qt["bragg_per"] + 0.4 * dev
            if len(cand_steps) >= require_min_steps:
                if best_enough is None or pen < best_enough[0]:
                    best_enough = (pen, l_try, cand_steps)
            key_any = (-len(cand_steps), pen)
            if best_any is None or key_any < best_any[0]:
                best_any = (key_any, l_try, cand_steps)
        if best_enough is not None:
            return best_enough[1], best_enough[2]
        if best_any is not None:
            return best_any[1], best_any[2]
        return None, None

    base_l = dict(WIDE_ILLUM)
    q0 = _evaluate_grating_candidate(spec, x_est, base_l, {})


    if not q0["ok"] or q0["bragg_per"] > 0.06:
        found_l, _ = _search_focus_2d(require_min_steps=0)
        if found_l is not None:
            base_l = found_l
        elif not q0["ok"]:
            base_l = {"c3_lens": 0.5}

    single_steps = _find_single_lens_steps(base_l)


    if base_l == WIDE_ILLUM and len(single_steps) < 6:
        better_l, better_steps = _search_focus_2d(require_min_steps=6)
        if better_l is not None and better_steps is not None and len(better_steps) > len(single_steps):
            base_l = better_l
            single_steps = better_steps

    settings = [{"lens": dict(base_l), "deflector": {}, "kind": "grat_und"}] + single_steps


    for n1, n2 in [
        ("diffraction_lens", "intermediate_lens"),
        ("intermediate_lens", "projector_lens_1"),
        ("projector_lens_1", "projector_lens_2"),
    ]:
        v1_0, v2_0 = base_l.get(n1, 1.0), base_l.get(n2, 1.0)
        for d in (0.06, 0.045, 0.03, 0.02):
            l_try = {**base_l, n1: round(v1_0 * (1.0 - d), 4), n2: round(v2_0 * (1.0 + d), 4)}
            qt = _evaluate_grating_candidate(spec, x_est, l_try, {})
            if qt["ok"] and qt["n_cells"] >= 10:
                settings.append({"lens": l_try, "deflector": {}, "kind": "grat_und"})
                break
    return base_l, settings


def select_deflected_grating_settings(spec, x_est: np.ndarray, base_l: dict) -> list[dict]:
    """Choose 8 safe, high-signal deflected grating settings using Stage-1.5 fit."""
    settings = []
    amps = {}
    for dn, try_amps in (
        ("image_deflector_upper", (1.2, 1.0, 0.8, 0.6)),
        ("image_deflector_lower", (2.0, 1.6, 1.3, 1.0, 0.7)),
    ):
        chosen = 0.8
        for a in try_amps:
            qt = _evaluate_grating_candidate(spec, x_est, base_l, {dn: (a, 0.0)})
            if qt["ok"] and qt["n_cells"] >= 10 and qt["max_cond"] <= 1.18:
                chosen = a
                break
        amps[dn] = chosen

    lens_mods = {}
    for n in ("diffraction_lens", "intermediate_lens"):
        v0 = base_l.get(n, 1.0)
        lens_mods[n] = round(v0 * 0.96, 4)
        for delta in (-0.05, +0.05, -0.035, +0.035, -0.02, +0.02):
            l_try = {**base_l, n: round(v0 * (1.0 + delta), 4)}
            if _evaluate_grating_candidate(spec, x_est, l_try, {"image_deflector_upper": (amps["image_deflector_upper"], 0.0)})["ok"]:
                lens_mods[n] = round(v0 * (1.0 + delta), 4)
                break

    for dn in l1.L1_DEFL:
        a = amps[dn]
        settings.append({"lens": dict(base_l), "deflector": {dn: (a, 0.0)}, "kind": "grat_defl"})
        settings.append({"lens": dict(base_l), "deflector": {dn: (0.0, a)}, "kind": "grat_defl"})
        settings.append({"lens": {**base_l, "diffraction_lens": lens_mods["diffraction_lens"]},
                         "deflector": {dn: (a, 0.0)}, "kind": "grat_defl"})
        settings.append({"lens": {**base_l, "intermediate_lens": lens_mods["intermediate_lens"]},
                         "deflector": {dn: (0.0, a)}, "kind": "grat_defl"})
    return settings


def measure_grating_clean(img: np.ndarray, px: float, total_electrons: float, spec, x_anchor: np.ndarray,
                          st: dict, undeflected: bool, u_max: float = 0.84, nmax: int = 4):
    """Extract clean interior bright grating cell centroids and per-cell MC shot-noise sigmas."""
    npx = img.shape[0]
    st_full = {"lens": _full_lens_dict(st["lens"]), "deflector": dict(st.get("deflector", {})), "down": []}

    idx = np.array([(i, j) for i in range(-nmax, nmax + 1) for j in range(-nmax, nmax + 1)], float)
    xs_all = (idx + (1.0 + l1.BAR) / 2.0) * l1.P
    corners_off = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]) * l1.P
    all_c = (xs_all[:, None, :] + corners_off[None, :, :]).reshape(-1, 2)
    _, U_c = _illumination_disc_and_U(spec, x_anchor, st_full, all_c)
    u_rad = np.linalg.norm(U_c, axis=1).reshape(len(xs_all), 4).max(axis=1)

    K = len(xs_all)
    q_all = np.vstack([xs_all, xs_all + [l1.P / 2.0, 0.0], xs_all + [0.0, l1.P / 2.0]])
    pred_a = _predict_points_rk4(spec, x_anchor, st_full, q_all)
    c0_a, cx_a, cy_a = pred_a[:K], pred_a[K:2 * K], pred_a[2 * K:]
    Jloc_a = np.stack([(cx_a - c0_a) / (l1.P / 2.0), (cy_a - c0_a) / (l1.P / 2.0)], -1)

    if undeflected:
        c_init = None
        J_init = Jloc_a
        try:
            lit = l1._lit(img)
            A_lat, t_lat, d_err = l1.lattice_affine(img, px, t_known=np.zeros(2), lit=lit)
            if d_err <= 0.17:
                c_lat = t_lat + xs_all @ A_lat.T
                q1 = np.array([[0.0, 0.0], [l1.P, 0.0], [0.0, l1.P]])
                p1 = _predict_points_rk4(spec, x_anchor, st_full, q1)
                A_mod = np.c_[p1[1] - p1[0], p1[2] - p1[0]] / l1.P
                if np.linalg.norm(A_lat - A_mod) < 0.35 * np.linalg.norm(A_mod):
                    nl_corr = c0_a - (p1[0] + xs_all @ A_mod.T)
                    c_init = c_lat + nl_corr
                    J_init = np.broadcast_to(A_lat, Jloc_a.shape).copy()
        except Exception:
            pass
        if c_init is None:
            c_init = c0_a
            J_init = Jloc_a
    else:
        c_init = c0_a
        J_init = Jloc_a

    keep, per_keep = [], []
    for k in range(K):
        if u_rad[k] > u_max:
            continue
        sv = np.linalg.svd(Jloc_a[k], compute_uv=False)
        if sv[1] < 1e-6 or sv[0] / sv[1] > 1.24 or sv[1] * l1.P / px < 9.5:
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
    return xs_all[keep][good], out_c[good], per_m, shot_m


def collect_grating_rows(col, settings: list[dict], spec, x_anchor: np.ndarray, undeflected: bool) -> list[dict]:
    rows = []
    if not settings:
        return rows
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(_acquire_one, col, settings[0]["lens"], settings[0]["deflector"], True, 0.02, 2)
        for i, st in enumerate(settings):
            snap = pending.result()
            if i + 1 < len(settings):
                nxt = settings[i + 1]
                pending = pool.submit(_acquire_one, col, nxt["lens"], nxt["deflector"], True, 0.02, 2)
            if snap is None:
                continue
            frame = CameraFrame.from_snapshot(snap)
            xs, c, per_m, shot_m = frame.grating(
                measure_grating_clean, spec, x_anchor, st, undeflected=undeflected
            )
            if len(xs) >= 4:
                rows.append({
                    "kind": st["kind"],
                    "setting": {"lens": _full_lens_dict(st["lens"]), "deflector": dict(st["deflector"]), "down": []},
                    "cells": (xs, c),
                    "per_m": per_m,
                    "shot_m": shot_m,
                    "px": frame.pixel_m,
                })
    return rows


class NoiseConfig:
    """First-principles physical noise model matched to dev seeds 3, 5, 7 truth residuals."""
    def __init__(
        self,
        s1_c_floor_px: float = 0.04,
        s1_tilted_c_floor_px: float = 0.07,
        s1_r_floor: float = 0.0020,
        obj_c_floor_px: float = 0.08,
        bragg_rel_floor: float = 0.00015,
        bragg_px_floor: float = 0.04,
        grat_model_per: float = 0.0008,  # ~0.08% of period systematic floor per cell
        grat_px_floor: float = 0.02,
        grat_corr_power: float = 0.08,   # K**0.08 (~1.23x) matches observed rms/shot ~1.15x
    ):
        self.s1_c_floor_px = s1_c_floor_px
        self.s1_tilted_c_floor_px = s1_tilted_c_floor_px
        self.s1_r_floor = s1_r_floor
        self.obj_c_floor_px = obj_c_floor_px
        self.bragg_rel_floor = bragg_rel_floor
        self.bragg_px_floor = bragg_px_floor
        self.grat_model_per = grat_model_per
        self.grat_px_floor = grat_px_floor
        self.grat_corr_power = grat_corr_power


def fit_joint(
    spec,
    rows: list[dict],
    z_init: np.ndarray | None = None,
    noise: NoiseConfig | None = None,
    use_finite_spots: bool = True,
    use_illum_cells: bool = True,
    robust: bool = True,
    max_nfev: int = 45,
    p1_multistart: bool = False,
    integration_density: float = 1.0,
):
    if not np.isfinite(integration_density) or integration_density < 1:
        raise ValueError("Integration density must be finite and at least one")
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
        if r["kind"] == "obj_defl":
            c_floor = noise.obj_c_floor_px
        elif r["kind"] == "s1_tilted":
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
        cell_sigmas.append(sg[:, None])  # (K, 1)

    all_settings = blank_settings + bragg_settings + cell_settings
    energized = {dn for st in all_settings for dn, xy in st.get("deflector", {}).items() if any(xy)}
    active = [j for j, (n, *_) in enumerate(spec) if n not in fs.DEFLECTORS or n in energized]
    eye = np.eye(npar)

    def raw_residuals(Z: np.ndarray, coarse: bool = False):
        X = centre + np.atleast_2d(Z) * prior
        N = len(X)
        pieces = []

        if blank_rows:
            if use_finite_spots:
                ld_s = (32.0 if coarse else 38.0) * integration_density
                beam = gun_spot_from_spec(
                    spec, X, blank_settings, px=blank_px, half=blank_half, ld=ld_s
                )
            else:
                _, _, b_par = _predict_paraxial_batch(spec, X, blank_settings)
                beam = np.empty((N, len(blank_settings), 3))
                for i in range(len(blank_settings)):
                    p_i = ns.clipped_spot_moments(np.ascontiguousarray(b_par[:, i]), float(blank_half[i]))
                    beam[:, i] = ns.pixel_moments(p_i, float(blank_px[i]))
            for i, r in enumerate(blank_rows):
                c_sig, r_sig = blank_sigmas[i]
                diff = beam[:, i] - r["blank"]
                pieces.append(diff[:, :2] / c_sig)
                if r.get("use_radius", True):


                    pieces.append(diff[:, 2:3] / r_sig)

        if bragg_rows:
            ld_b = (34.0 if coarse else 42.0) * integration_density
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
            ld_c = (28.0 if coarse else 36.0) * integration_density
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

    from pipeline.v2.numerics import central_jacobian, soft_l1_terms, fit_diagnostics

    def jac_fn(z: np.ndarray):
        J = central_jacobian(lambda Z: res_fn(Z, coarse=False), z, active)
        J[-npar:] = eye
        return J

    z0 = np.zeros(npar) if z_init is None else np.clip(z_init.copy(), lower + 1e-4, upper - 1e-4)
    fit = least_squares(lambda z: res_fn(z, coarse=False)[0], z0, jac=jac_fn,
                        bounds=(lower, upper), ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=max_nfev)

    if p1_multistart:
        cols = [i for i, (n, k, *_) in enumerate(spec)
                if n == "projector_lens_1" and k in ("gain", "half_width_mm")]
        cands = np.tile(fit.x, (45, 1))
        cands[:, cols] = np.array([(g, w) for g in np.linspace(-2.4, 2.4, 5) for w in np.linspace(-2.4, 2.4, 9)])
        costs = np.sum(res_fn(cands, coarse=True) ** 2, axis=1)
        best_c = cands[int(np.argmin(costs))]
        if costs[int(np.argmin(costs))] < fit.cost * 2.0 + 10.0 and np.linalg.norm(best_c[cols] - fit.x[cols]) > 0.3:
            alt = least_squares(lambda z: res_fn(z, coarse=False)[0], best_c, jac=jac_fn,
                                bounds=(lower, upper), max_nfev=max_nfev)
            if alt.cost < fit.cost:
                fit = alt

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
    H = J_w.T @ J_w + eye
    cov_z = np.linalg.inv(H)
    grad_z = (J_data.T @ r_w if len(r_w) else np.zeros(npar)) + fit.x
    numerical_diagnostics = fit_diagnostics(
        lambda Z: res_fn(Z, coarse=False), fit.x, active, lower, upper)
    x_hat = centre + fit.x * prior
    chi2_red = float(np.mean(r_fine_0 ** 2)) if len(r_fine_0) else 1.0
    return {
        "z": fit.x,
        "x": x_hat,
        "cov_z": cov_z,
        "grad_z": grad_z,
        "numerical_diagnostics": numerical_diagnostics,
        "H": H,
        "chi2_red": chi2_red,
        "raw_residuals": r_fine_0,
        "fit": fit,
    }


def prune_grating_outliers(spec, x_est: np.ndarray, rows: list[dict], thr_sig: float = 4.5, integration_density: float = 1.0) -> list[dict]:
    """Drop individual grating cells whose residual exceeds thr_sig * (shot_m + 0.002 * per_m)."""
    cell_rows = [r for r in rows if r.get("cells") is not None]
    if not cell_rows:
        return rows
    settings = [r["setting"] for r in cell_rows]
    pts = [np.asarray(r["cells"][0], float) for r in cell_rows]
    preds = grating_cells_from_spec(spec, x_est[None], settings, pts, ld=40.0*integration_density)
    kept_rows = [r for r in rows if r.get("cells") is None]
    for pred_k, r in zip(preds, cell_rows):
        xs, c = np.asarray(r["cells"][0], float), np.asarray(r["cells"][1], float)
        per_m, shot_m = np.asarray(r["per_m"], float), np.asarray(r["shot_m"], float)
        err_m = np.linalg.norm(pred_k[0] - c, axis=1)
        scale_m = np.sqrt(shot_m ** 2 + (0.002 * per_m) ** 2 + (0.05 * r["px"]) ** 2)
        good = err_m <= thr_sig * scale_m
        if int(good.sum()) >= 4:
            kept_rows.append({**r, "cells": (xs[good], c[good]), "per_m": per_m[good], "shot_m": shot_m[good]})
    return kept_rows


def solve_l1(
    seed: int,
    noise: NoiseConfig | None = None,
    n_bragg: int = 8,
    n_obj_defl: int = 10,
    z_scale: float = 1.0,
    diag: bool = False,
    verbose: bool = True,
    col=None,
    team: str = "edmore_v2",
    final_integration_density: float = 4.0,
    seven_start: bool = False,
):
    _guard_holdout(seed, diag)
    if not np.isfinite(final_integration_density) or final_integration_density < 1:
        raise ValueError("Final integration density must be finite and at least one")
    t0 = time.perf_counter()
    noise = noise or NoiseConfig()
    if col is None:
        col = ColumnOracle("L1", seed)
    nom = col.nominal()
    spec = l1.param_spec(nom)
    from pipeline.v2.fit_archive import recorded_fitter
    recorded_fit = recorded_fitter(col, "l1", fit_joint)


    fit1 = None
    s1_sets = []
    fallback = None
    if seven_start:
        from experimental import seven
        from pipeline.v2.replay import record_stage
        s1_sets = seven.settings()
        rows = collect_blank_rows(col, s1_sets, exposure_s=1e-4, binning=1)
        try:
            fit1 = seven.checked_start(spec, rows)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            fallback = str(exc)
        record_stage(col, "l1_seven", rows, fallback=fallback,
                     z=None if fit1 is None else fit1["z"].tolist())
    if fit1 is None:
        standard = stage1_settings()
        s1_sets = s1_sets + standard
        rows = collect_blank_rows(col, standard, exposure_s=3e-5, binning=4)
        fit1_lin = recorded_fit(spec, rows, noise=noise, use_finite_spots=False, max_nfev=25, p1_multistart=True)
        fit1 = recorded_fit(spec, rows, z_init=fit1_lin["z"], noise=noise, use_finite_spots=True, max_nfev=30)
    t_s1_acq = time.perf_counter() - t0
    x1 = fit1["x"]
    if verbose:
        print(f"[seed {seed}] Stage 1: {col.state()['acquisitions']} imgs ({t_s1_acq:.1f}s), "
              f"chi2_red={fit1['chi2_red']:.2f}", flush=True)


    bragg_sets = select_bragg_settings(spec, x1, max_settings=n_bragg)
    bragg_rows = collect_bragg_rows(col, bragg_sets)
    rows.extend(bragg_rows)


    obj_sets = select_obj_deflected_settings(spec, x1, fit1["H"], count=n_obj_defl)
    obj_rows = collect_blank_rows(col, obj_sets, exposure_s=3e-5, binning=4)
    rows.extend(obj_rows)


    base_l, grat_und_sets = select_undeflected_grating_settings(spec, x1)
    grat_und_rows = collect_grating_rows(col, grat_und_sets, spec, x1, undeflected=True)
    rows.extend(grat_und_rows)


    fit15 = recorded_fit(spec, rows, z_init=fit1["z"], noise=noise, use_finite_spots=True,
                      use_illum_cells=True, max_nfev=25)
    rows = prune_grating_outliers(spec, fit15["x"], rows, thr_sig=5.5)
    fit15 = recorded_fit(spec, rows, z_init=fit15["z"], noise=noise, use_finite_spots=True,
                      use_illum_cells=True, max_nfev=20)
    x15 = fit15["x"]
    if verbose:
        print(f"[seed {seed}] Stage 1.5: {col.state()['acquisitions']} imgs "
              f"(bragg={len(bragg_rows)}, obj_d={len(obj_rows)}, g_und={len(grat_und_rows)}), "
              f"chi2_red={fit15['chi2_red']:.2f}", flush=True)


    grat_defl_sets = select_deflected_grating_settings(spec, x15, base_l)
    grat_defl_rows = collect_grating_rows(col, grat_defl_sets, spec, x15, undeflected=False)
    rows.extend(grat_defl_rows)


    t_fit0 = time.perf_counter()
    fit_final = recorded_fit(spec, rows, z_init=fit15["z"], noise=noise, use_finite_spots=True,
                          use_illum_cells=True, max_nfev=40, integration_density=final_integration_density)
    rows_clean = prune_grating_outliers(spec, fit_final["x"], rows, thr_sig=4.5, integration_density=final_integration_density)
    n_cells_before = sum(len(r["cells"][0]) for r in rows if r.get("cells") is not None)
    n_cells_after = sum(len(r["cells"][0]) for r in rows_clean if r.get("cells") is not None)
    if n_cells_after != n_cells_before:
        fit_final = recorded_fit(spec, rows_clean, z_init=fit_final["z"], noise=noise, use_finite_spots=True,
                              use_illum_cells=True, max_nfev=30, integration_density=final_integration_density)
    t_fit = time.perf_counter() - t_fit0
    t_tot = time.perf_counter() - t0


    chi_infl = math.sqrt(min(max(fit_final["chi2_red"], 1.00), 2.5))
    cov_diag = np.maximum(np.diag(fit_final["cov_z"]), 1e-30)
    grad_z = fit_final["grad_z"]
    est, ident = {}, {}
    sig_raw_list = []
    fallbacks = {}
    for (n, k, v0, s0, _), z_hat, c_ii, g_i in zip(spec, fit_final["z"], cov_diag, grad_z):
        v_z, s_z = honest_posterior_1d(
            float(z_hat), float(c_ii), float(g_i), -2.5, 2.5,
            chi_infl=chi_infl, z_scale=z_scale,
        )
        v_phys = float(v0 + v_z * s0)
        s_rep = float(s_z * s0)
        sig_raw_list.append(s_rep)
        est.setdefault(n, {})[k] = [v_phys, s_rep]
        fallbacks[(n, k)] = (float(v0), float(s0))
        rel = s_rep / s0
        ident[f"{n}.{k}"] = "well" if rel < 0.1 else "coarse" if rel < 0.5 else "not"

    sub = build_validated_submission(col, "L1", seed, team, est, ident, fallbacks=fallbacks)
    acq = sub["acquisitions"]
    info = {
        "seed": seed,
        "acquisitions": acq,
        "seconds": t_tot,
        "fit_seconds": t_fit,
        "seven_start": seven_start,
        "seven_fallback": fallback,
        "uncertainty": uncertainty_diagnostics(fit_final, z_scale),
        "chi2_red": fit_final["chi2_red"],
        "counts": {
            "s1": len(s1_sets),
            "bragg": len(bragg_rows),
            "obj_defl": len(obj_rows),
            "grat_und": len(grat_und_rows),
            "grat_defl": len(grat_defl_rows),
            "total_cells": n_cells_after,
        },
        "sig_raw": sig_raw_list,
    }

    if diag:
        _print_diagnostics(col, spec, rows_clean, fit_final, sub, info)

    return sub, info


def _print_diagnostics(col, spec, rows, fit_final, sub, info):
    truth = col.truth()
    nom = col.nominal()
    x_true = np.array([truth[n][k] for n, k, *_ in spec], float)
    res = score(sub, truth, nom)
    print(f"\n=== V2 L1 seed={info['seed']}: total={res['total']:.4f} acc={res['accuracy']:.4f} "
          f"itv={res['interval']:.4f} acq={info['acquisitions']} t={info['seconds']:.1f}s "
          f"(fit={info['fit_seconds']:.1f}s) chi2_red={info['chi2_red']:.2f} ===", flush=True)
    print(f"    counts={info['counts']}", flush=True)
    for row, s_raw in zip(res["rows"], info["sig_raw"]):
        el, k = row["parameter"].split(".")
        s_rep = sub["estimates"][el][k][1]
        z_rep = abs(row["error"]) / s_rep if s_rep > 0 else 999.0
        z_raw = abs(row["error"]) / s_raw if s_raw > 0 else 999.0
        print(f"  {row['parameter']:36s} err={row['error']:+9.4g}  s_rep={s_rep:8.4g} "
              f"|e|/s={z_rep:5.2f} (raw {z_raw:5.2f}) acc={row['accuracy']:.3f} itv={row['interval']:.3f}", flush=True)

    print("  --- Residuals AT TRUTH by observable family ---", flush=True)
    for kind in ("s1_axial", "s1_tilted", "s1_defl", "obj_defl"):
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
                re.append(beam[i, 2] - r["blank"][2])
        r_str = f"{np.sqrt(np.mean(np.square(re))):.5f} (mean={np.mean(re):+.5f})" if re else "n/a"
        print(f"    {kind:12s} (n={len(sub_r):2d}): c_rms={np.sqrt(np.mean(np.square(ce))):.4f} px4 "
              f"(max={np.max(ce):.4f}), log_r_rms={r_str}", flush=True)

    b_rows = [r for r in rows if r.get("bragg") is not None]
    if b_rows:
        tr = bragg_smooth_from_spec(spec, x_true[None], [r["setting"] for r in b_rows], finite_cone=True)[0]
        dl, da = [], []
        for i, r in enumerate(b_rows):
            obs = r["bragg"]
            dl.append(abs(math.log(abs(tr[i]) / obs["length_m"])))
            da.append(abs(np.angle(np.exp(4j * (np.angle(tr[i]) - obs["angle_mod_quarter"]))) / 4.0))
        print(f"    {'bragg':12s} (n={len(b_rows):2d}): dlog_rms={np.sqrt(np.mean(np.square(dl))):.5f} "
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
        print(f"    {kind:12s} (n={len(g_rows):2d}, cells={len(all_px)//2:3d}): "
              f"rms={np.sqrt(np.mean(all_px**2)):.4f} px2, rms/shot={np.sqrt(np.mean(all_z**2)):.2f}x", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[3, 5, 7])
    ap.add_argument("--z-scale", type=float, default=1.0)
    ap.add_argument("--diag", action="store_true")
    args = ap.parse_args()

    totals, accs, itvs, acqs, times = [], [], [], [], []
    fam_stats = {}
    for seed in args.seeds:
        _guard_holdout(seed, True)
        sub, info = solve_l1(seed, z_scale=args.z_scale, diag=args.diag)
        o = ColumnOracle("L1", seed)
        res = score(sub, o.truth(), o.nominal())
        totals.append(res["total"])
        accs.append(res["accuracy"])
        itvs.append(res["interval"])
        acqs.append(info["acquisitions"])
        times.append(info["seconds"])
        for row in res["rows"]:
            el, k = row["parameter"].split(".")
            s = sub["estimates"][el][k][1]
            fam = o.nominal()[el]["kind"] + "." + k
            fam_stats.setdefault(fam, []).append((abs(row["error"]), abs(row["error"]) / s, row["accuracy"], row["interval"]))
        if not args.diag:
            print(f"seed={seed:3d}: total={res['total']:.4f} acc={res['accuracy']:.4f} "
                  f"itv={res['interval']:.4f} acq={info['acquisitions']} t={info['seconds']:.1f}s "
                  f"chi2={info['chi2_red']:.2f}", flush=True)

    print(f"\n=== SUMMARY over seeds {args.seeds} ===")
    print(f"  mean total={np.mean(totals):.4f} (min={np.min(totals):.4f})  "
          f"acc={np.mean(accs):.4f}  itv={np.mean(itvs):.4f}  "
          f"acq={np.mean(acqs):.1f}  t={np.mean(times):.1f}s")
    for fam, vals in sorted(fam_stats.items()):
        arr = np.array(vals)
        print(f"  {fam:28s}: MAE={arr[:,0].mean():.5g}  med|e|/s={np.median(arr[:,1]):.2f}  "
              f"cov2s={np.mean(arr[:,1]<=2.0):.2f}  acc={arr[:,2].mean():.3f}  itv={arr[:,3].mean():.3f}")


if __name__ == "__main__":
    main()
