from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import brentq, least_squares

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "analytic"), str(REPO / "pipeline"),
           str(REPO / "EDMORE" / "vendor" / "talos-twin"),
           str(REPO / "EDMORE" / "vendor" / "emtwin")):
    if _p not in sys.path:
        sys.path.append(_p)

import bragg  # noqa: E402
import column_fit as cf  # noqa: E402
import fastsim as fs  # noqa: E402
import l1  # noqa: E402
from pipeline.v2 import exact_upstream as eu  # noqa: E402

from pipeline.v2.instrument_profile import PROFILE

PX_UNBINNED = PROFILE.pixel_m
THETA_B = bragg.ANGLE  # Au {200} at 300 kV: 9.65564e-3 rad
IMG_LENSES = list(PROFILE.lenses[-5:])


def measure_bragg_robust(image, px):
    """Extract Au {200} 5-spot Bragg arm length [m] and angle mod pi/2."""
    try:
        out = bragg.measure(image, px)
        out["method"] = "bragg.measure"
        return out
    except ValueError:
        pass

    img = np.asarray(image, dtype=float)
    tot = float(img.sum())
    if tot <= 0.0:
        raise ValueError("empty image")
    H, W = img.shape
    yy, xx = np.ogrid[:H, :W]

    for sig in (3.0, 5.0, 8.0, 12.0, 16.0):
        sm = ndimage.gaussian_filter(img, sig)
        smax = float(sm.max())
        if smax <= 0.0:
            continue
        ksize = max(7, int(2.4 * sig) | 1)
        mx = ndimage.maximum_filter(sm, size=ksize)
        pk_mask = (sm == mx) & (sm > smax * 0.015)
        ys, xs = np.nonzero(pk_mask)
        if len(xs) < 5:
            continue
        vals = sm[ys, xs]
        order = np.argsort(vals)[::-1]
        ys, xs, vals = ys[order], xs[order], vals[order]

        c0 = np.array([float(xs[0]), float(ys[0])])
        if math.hypot(c0[0] - W / 2.0, c0[1] - H / 2.0) > 0.12 * W:
            continue

        cand_idx = np.arange(1, min(len(xs), 18))
        if len(cand_idx) < 4:
            continue
        vecs = (xs[cand_idx] - c0[0]) - 1j * (ys[cand_idx] - c0[1])

        best_q = None
        for i in range(len(cand_idx)):
            v0 = vecs[i]
            r0 = abs(v0)
            if r0 < max(2.2 * sig, 7.0) or r0 > 0.44 * W:
                continue
            q = [i]
            ok_q = True
            for rot in (1j, -1.0, -1j):
                tgt = v0 * rot
                dists = np.abs(vecs - tgt)
                j = int(np.argmin(dists))
                if dists[j] > 0.16 * r0 or j in q:
                    ok_q = False
                    break
                q.append(j)
            if not ok_q:
                continue

            pts = [c0] + [np.array([float(xs[cand_idx[idx]]), float(ys[cand_idx[idx]])]) for idx in q]
            if any(p[0] < 4 or p[0] > W - 5 or p[1] < 4 or p[1] > H - 5 for p in pts):
                continue

            rwin = max(5.0, min(0.35 * r0, max(2.5 * sig, 12.0)))
            ref_c = []
            flux_sum = 0.0
            for p in pts:
                m = (xx - p[0]) ** 2 + (yy - p[1]) ** 2 <= rwin ** 2
                w = float(img[m].sum())
                if w <= 0.015 * tot:
                    ok_q = False
                    break
                flux_sum += w
                ref_c.append(np.array([float((xx * img * m).sum() / w), float((yy * img * m).sum() / w)]))
            if not ok_q or flux_sum < 0.72 * tot:
                continue

            ref_arms = np.array(
                [(ref_c[k][0] - ref_c[0][0]) - 1j * (ref_c[k][1] - ref_c[0][1]) for k in range(1, 5)]
            )
            lens = np.abs(ref_arms)
            if lens.min() <= 0.0:
                continue
            phasor = np.mean((ref_arms / lens) ** 4)
            if abs(phasor) > 0.94 and lens.std() < 0.07 * lens.mean() and abs(ref_arms.mean()) < 0.07 * lens.mean():
                if best_q is None or flux_sum > best_q[0]:
                    best_q = (
                        flux_sum,
                        float(lens.mean() * px),
                        float(np.angle(phasor) / 4.0),
                        float(lens.std()),
                        float(lens.mean()),
                    )
        if best_q is not None:
            return dict(
                length_m=best_q[1],
                angle_mod_quarter=best_q[2],
                arm_scatter_px=best_q[3],
                separation_px=best_q[4],
                method=f"multiscale(sig={sig:.0f})",
            )

    raise ValueError("no symmetric 5-spot Bragg pattern found")


def _eval_gh(params, lens_exc, z_end=fs.ZCAM):
    st = fs.Setting(params, lens_exc)
    G = np.empty((2, 2, 2))
    fs._propagate(st.L, st.c2, np.array([fs.ZSPEC, float(z_end)]), G)
    return float(G[1, 0, 0]), float(G[1, 0, 1])


def _find_focus_root_near(params, lens_exc, knob, k_ref, lo=0.25, hi=1.98, ngrid=41):
    """Find the focus root of ``knob`` in ``[lo, hi]`` closest to ``k_ref``, returning ``(k_root, |M|)`` or ``None``."""
    grid = np.linspace(lo, hi, ngrid)
    hs = [_eval_gh(params, {**lens_exc, knob: float(v)})[1] for v in grid]
    best = None
    for i in range(len(grid) - 1):
        if hs[i] * hs[i + 1] <= 0.0:
            try:
                r = float(brentq(lambda v: _eval_gh(params, {**lens_exc, knob: float(v)})[1], grid[i], grid[i + 1], xtol=1e-6))
            except ValueError:
                continue
            if best is None or abs(r - k_ref) < abs(best - k_ref):
                best = r
    if best is None:
        return None
    g_r, _ = _eval_gh(params, {**lens_exc, knob: best})
    return best, abs(g_r)


def _solve_chain(params, pairs, fixed_lens=None):
    le = {n: 0.0 for n in fs.LENSES}
    le["c1_lens"] = 1.0
    le["c2_lens"] = 1.0
    le["c3_lens"] = 1.0
    le["mini_condenser"] = 1.0
    if fixed_lens:
        le.update(fixed_lens)

    def h_at(lname, val, zt):
        le_try = dict(le)
        le_try[lname] = float(val)
        g, h = _eval_gh(params, le_try, zt)
        return h, g

    for lname, zt in pairs:
        grid = np.linspace(0.25, 1.96, 69)
        vals = [h_at(lname, v, zt) for v in grid]
        roots = []
        for i in range(len(grid) - 1):
            if vals[i][0] * vals[i + 1][0] <= 0.0:
                try:
                    r = brentq(lambda v: h_at(lname, v, zt)[0], grid[i], grid[i + 1], xtol=1e-7)
                except ValueError:
                    continue
                _, gr = h_at(lname, r, zt)
                roots.append((float(r), float(gr)))
        if not roots:
            return None
        if lname == "objective_lens":
            good = [rt for rt in roots if 0.35 <= rt[0] <= 1.94 and abs(rt[1]) >= 10.0] or roots
        else:
            good = [rt for rt in roots if 0.30 <= rt[0] <= 1.88] or roots
        best = min(good, key=lambda rt: abs(rt[0] - 1.0))
        le[lname] = best[0]

    last = pairs[-1][0]
    v0 = le[last]
    lo, hi = max(0.20, v0 - 0.15), min(1.96, v0 + 0.15)
    try:
        if h_at(last, lo, fs.ZCAM)[0] * h_at(last, hi, fs.ZCAM)[0] <= 0.0:
            le[last] = float(brentq(lambda v: h_at(last, v, fs.ZCAM)[0], lo, hi, xtol=1e-7))
    except ValueError:
        pass

    g_cam, h_cam = _eval_gh(params, le, fs.ZCAM)
    if abs(h_cam * THETA_B / PX_UNBINNED) > 2.0:
        return None
    return le, g_cam, h_cam * THETA_B / PX_UNBINNED


def _solve_general_focus(params, target_M=700.0):
    from pipeline.v2 import nonlinear_spots as ns
    cands = []

    regimes = [
        (
            155.0,
            [1.95, 1.50, 1.22, 1.22, 1.48],
            [
                [1.92, 0.55, 1.10, 1.14, 1.40],
                [1.92, 0.49, 1.04, 1.16, 1.40],
            ],
        ),
        (
            230.0,
            [1.95, 1.50, 1.35, 1.30, 1.62],
            [
                [1.92, 0.55, 1.18, 1.18, 1.50],
                [1.92, 0.49, 1.10, 1.18, 1.50],
            ],
        ),
        (
            320.0,
            [1.95, 1.50, 1.40, 1.35, 1.70],
            [
                [1.92, 0.49, 1.10, 1.22, 1.55],
                [1.92, 0.49, 1.22, 1.25, 1.55],
            ],
        ),
        (
            450.0,
            [1.95, 1.50, 1.48, 1.40, 1.68],
            [
                [1.92, 0.48, 1.30, 1.28, 1.58],
                [1.75, 0.54, 1.32, 1.22, 1.52],
                [1.55, 0.56, 1.36, 1.25, 1.55],
            ],
        ),
        (
            min(target_M, 680.0),
            [1.95, 1.50, 1.75, 1.65, 1.75],
            [
                [1.90, 0.48, 1.55, 1.40, 1.68],
                [1.75, 0.52, 1.45, 1.30, 1.60],
                [1.60, 0.56, 1.38, 1.25, 1.55],
            ],
        ),
        (
            820.0,
            [1.95, 1.50, 1.75, 1.65, 1.75],
            [
                [1.75, 0.52, 1.45, 1.30, 1.60],
                [1.60, 0.56, 1.38, 1.25, 1.55],
            ],
        ),
    ]
    lo_b = [1.50, 0.30, 0.40, 0.40, 0.40]
    for tgt, hi_b, starts in regimes:
        for x0 in starts:
            x0_c = np.clip(np.array(x0, float), np.array(lo_b) + 1e-3, np.array(hi_b) - 1e-3)

            def res(x):
                le = {n: 1.0 for n in fs.LENSES}
                for k, n in enumerate(IMG_LENSES):
                    le[n] = float(x[k])
                g, h = _eval_gh(params, le)
                return np.array([h * THETA_B / PX_UNBINNED, (abs(g) - tgt) / 20.0])

            sol = least_squares(res, x0_c, bounds=(lo_b, hi_b), max_nfev=100)
            le = {n: 1.0 for n in fs.LENSES}
            for k, n in enumerate(IMG_LENSES):
                le[n] = float(sol.x[k])
            g, h = _eval_gh(params, le)
            if abs(h * THETA_B / PX_UNBINNED) < 2.0 and 150.0 <= abs(g) <= 1450.0:
                L, D, apz = eu.build_LD(params, le)
                L_cs = float(abs(ns.bragg_batch(L, D, apz, finite_cone=False)[0]) / PX_UNBINNED)
                cands.append(("3-xover-lsq", le, g, L_cs))

    for z1 in (1.125, 1.135):
        for z3 in (1.250, 1.265):
            sol = _solve_chain(
                params,
                [
                    ("diffraction_lens", z1),
                    ("intermediate_lens", 1.195),
                    ("projector_lens_1", z3),
                    ("projector_lens_2", fs.ZCAM),
                ],
                fixed_lens={"objective_lens": 1.92},
            )
            if sol is not None and 150.0 <= abs(sol[1]) <= 1200.0:
                le, g, _ = sol
                L, D, apz = eu.build_LD(params, le)
                L_cs = float(abs(ns.bragg_batch(L, D, apz, finite_cone=False)[0]) / PX_UNBINNED)
                cands.append(("3-xover-lsq", le, g, L_cs))

    cands.sort(key=lambda c: c[3])
    return cands[:10]


def _spec_beam_ra(params, lens_exc):
    st = fs.Setting(params, lens_exc)
    ap_z = params.get("c2_aperture", {}).get("z_mm", fs.D["apertures"]["c2_aperture"]["z"] * 1e3) * 1e-3
    zs = np.array([fs.Z0, ap_z, fs.ZSPEC])
    G = np.empty((3, 2, 2))
    fs._propagate(st.L, st.c2, zs, G)
    M0a = fs._lab_nb(st.L, st.cm, G, zs, fs.Z0, ap_z) @ st.M0
    M0s = fs._lab_nb(st.L, st.cm, G, zs, fs.Z0, fs.ZSPEC) @ st.M0
    det_a = abs(np.linalg.det(M0a[:2, 2:]))
    if det_a < 1e-30:
        return 1e9, 1e9
    T = M0s[:, 2:] @ np.linalg.inv(M0a[:2, 2:])
    R_sp = math.sqrt(abs(np.linalg.det(T[:2, :]))) * eu.RAP_NOM
    A_sp = math.sqrt(abs(np.linalg.det(T[2:, :]))) * eu.RAP_NOM
    return float(R_sp), float(A_sp)


def choose_illumination(theta_hat, lens_exc, pred_M=None,
                        defocus_ref_px=600.0,
                        target_wide_px=None,
                        allow_mini_search=True,
                        dz_robust_mm=1.0):
    """Select fixed ``mini_condenser`` and minimax-robust narrow/wide ``(c2_lens, c3_lens)``."""
    if pred_M is None:
        g_cam, _ = _eval_gh(theta_hat, lens_exc, fs.ZCAM)
        pred_M = max(abs(g_cam), 100.0)


    if target_wide_px is None:
        target_wide_px = float(np.clip(0.32 * pred_M, 105.0, 275.0))
    min_r_wide = float(np.clip(0.20 * pred_M, 62.0, 145.0))

    p_variants = [theta_hat]
    if dz_robust_mm > 0.0 and "objective_lens" in theta_hat:
        for dz in (-dz_robust_mm, dz_robust_mm):
            pv = {k: dict(v) for k, v in theta_hat.items()}
            pv["objective_lens"]["z_mm"] = pv["objective_lens"].get("z_mm", 900.0) + dz
            p_variants.append(pv)

    c3_grid = np.linspace(0.0, 2.0, 51)
    c2_vals = (1.0, 0.5, 1.5, 0.0)
    mini_candidates = [float(lens_exc.get("mini_condenser", 1.0))]
    if allow_mini_search:
        for mv in (1.5, 1.0, 0.5, 0.0):
            if all(abs(mv - m0) > 1e-6 for m0 in mini_candidates):
                mini_candidates.append(mv)

    best_overall = None
    for mini_val in mini_candidates:
        best_nar = None
        best_wid = None
        for c2 in c2_vals:
            for c3 in c3_grid:
                le = dict(lens_exc)
                le["mini_condenser"] = mini_val
                le["c2_lens"] = float(c2)
                le["c3_lens"] = float(c3)

                worst_eff = 0.0
                r_foc0 = r_def0 = a0_mr = 0.0
                for idx_v, pv in enumerate(p_variants):
                    R_sp, A_sp = _spec_beam_ra(pv, le)
                    rf = pred_M * R_sp / PX_UNBINNED
                    rd = (defocus_ref_px / THETA_B) * A_sp
                    re = math.hypot(rf, rd)
                    if re > worst_eff:
                        worst_eff = re
                    if idx_v == 0:
                        r_foc0, r_def0, a0_mr = rf, rd, A_sp * 1e3

                sc_n = worst_eff + (0.0 if abs(c2 - 1.0) < 1e-6 else 8.0)
                if best_nar is None or sc_n < best_nar[0]:
                    best_nar = (sc_n, float(c2), float(c3), r_foc0, r_def0, a0_mr)


                if abs(c2) < 1e-6:
                    continue
                min_rf_v = min(
                    pred_M * _spec_beam_ra(pv, le)[0] / PX_UNBINNED for pv in p_variants
                ) if len(p_variants) > 1 else r_foc0
                if min_r_wide <= r_foc0 <= 440.0:
                    alpha_pen = 120.0 * max(a0_mr - 2.6, 0.0) ** 2 + a0_mr * 10.0
                    size_pen = abs(r_foc0 - target_wide_px) * 0.12 + (0.0 if min_rf_v >= 0.55 * min_r_wide else 45.0)
                    sc_w = alpha_pen + size_pen + (0.0 if abs(c2 - 1.0) < 1e-6 else 3.0)
                    if best_wid is None or sc_w < best_wid[0]:
                        best_wid = (sc_w, float(c2), float(c3), r_foc0, a0_mr)

        if best_wid is None:
            for c2 in (1.0, 0.5, 1.5):
                for c3 in c3_grid:
                    le = dict(lens_exc)
                    le["mini_condenser"] = mini_val
                    le["c2_lens"] = float(c2)
                    le["c3_lens"] = float(c3)
                    R_sp, A_sp = _spec_beam_ra(theta_hat, le)
                    rf = pred_M * R_sp / PX_UNBINNED
                    sc_w = 1000.0 + abs(math.log(max(rf, 1.0) / target_wide_px)) * 100.0 + (A_sp * 1e3) * 5.0
                    if best_wid is None or sc_w < best_wid[0]:
                        best_wid = (sc_w, float(c2), float(c3), rf, A_sp * 1e3)

        total_sc = best_nar[0] + best_wid[0]
        if best_overall is None or total_sc < best_overall[0]:
            best_overall = (total_sc, mini_val, best_nar, best_wid)

    _, mini_val, bn, bw = best_overall
    return dict(
        mini_condenser=float(mini_val),
        c2_narrow=bn[1],
        c3_narrow=bn[2],
        pred_R_narrow_px=bn[3],
        pred_R_def600_px=bn[4],
        pred_alpha_narrow_mrad=bn[5],
        c2_wide=bw[1],
        c3_wide=bw[2],
        pred_R_wide_px=bw[3],
        pred_alpha_wide_mrad=bw[4],
    )


def design_imaging_config(theta_hat, target_M=1050.0, prefer_knob="diffraction_lens", dz_robust_mm=0.95):
    cands = []
    for z1 in (1.028, 1.035):
        for z4 in np.linspace(1.215, 1.265, 11):
            sol = _solve_chain(
                theta_hat,
                [
                    ("objective_lens", z1),
                    ("diffraction_lens", 1.108),
                    ("intermediate_lens", 1.177),
                    ("projector_lens_1", float(z4)),
                    ("projector_lens_2", fs.ZCAM),
                ],
            )
            if sol is not None and sol[0]["objective_lens"] <= 1.92:
                cands.append(("4-xover", *sol))


    cands.extend(_solve_general_focus(theta_hat, target_M=target_M))

    if not cands:
        raise RuntimeError("Could not find any focused imaging configuration from theta_hat")


    p_lo = copy.deepcopy(theta_hat)
    p_hi = copy.deepcopy(theta_hat)
    if "objective_lens" in theta_hat and dz_robust_mm > 0.0:
        p_lo["objective_lens"]["z_mm"] -= dz_robust_mm
        p_hi["objective_lens"]["z_mm"] += dz_robust_mm

    scored = []
    for branch, le, g_e, aux in cands:
        M_est = abs(g_e)
        min_M = 150.0 if branch != "4-xover" else 650.0
        if not (min_M <= M_est <= 1500.0):
            continue
        slopes = {}
        for kb in ("diffraction_lens", "objective_lens"):
            step = 0.002 if branch != "4-xover" and kb == "diffraction_lens" else 0.01
            _, hp = _eval_gh(theta_hat, {**le, kb: le[kb] + step})
            _, hm = _eval_gh(theta_hat, {**le, kb: le[kb] - step})
            slopes[kb] = (hp - hm) / (2.0 * step) * THETA_B / PX_UNBINNED

        if branch == "4-xover":
            knob = prefer_knob
            if not (600.0 <= abs(slopes[knob]) <= 15000.0):
                alt = "objective_lens" if knob == "diffraction_lens" else "diffraction_lens"
                if 400.0 <= abs(slopes[alt]) <= 20000.0:
                    knob = alt
        else:
            knob = "diffraction_lens"

        sl = slopes[knob]
        if abs(sl) < 300.0:
            continue


        reach_both = True
        M_min_rob = M_est
        M_max_rob = M_est
        if dz_robust_mm > 0.0 and "objective_lens" in theta_hat:
            if knob == "objective_lens":
                r_lo = _find_focus_root_near(p_lo, le, knob, le[knob], 0.30, 1.99, 35)
                r_hi = _find_focus_root_near(p_hi, le, knob, le[knob], 0.30, 1.99, 35)
            else:
                lo_k = max(0.20, le[knob] - 0.15)
                hi_k = min(1.98, le[knob] + 0.15)
                r_lo = _find_focus_root_near(p_lo, le, knob, le[knob], lo_k, hi_k, 41)
                r_hi = _find_focus_root_near(p_hi, le, knob, le[knob], lo_k, hi_k, 41)
            reach_both = (r_lo is not None) and (r_hi is not None)
            if reach_both:
                M_min_rob = min(M_est, r_lo[1], r_hi[1])
                M_max_rob = max(M_est, r_lo[1], r_hi[1])


        m_rob_pen = 0.0
        if M_min_rob < 135.0:
            m_rob_pen += 12.0 * abs(math.log(max(M_min_rob, 20.0) / 135.0))
        if branch != "4-xover" and M_max_rob > 440.0:
            m_rob_pen += 18.0 * abs(math.log(M_max_rob / 440.0))
        if branch == "4-xover" and M_max_rob > 1600.0:
            m_rob_pen += 6.0 * abs(math.log(M_max_rob / 1600.0))


        stem_pen = 0.0
        if branch != "4-xover" and reach_both:
            worst_rmax_um = 1e9
            for pv in (p_lo, theta_hat, p_hi):
                rmax_v = 0.0
                for c2_p, c3_p in ((0.5, 1.0), (1.0, 0.8), (1.5, 0.6), (1.5, 1.0), (0.5, 0.6)):
                    Rp, Ap = _spec_beam_ra(pv, {**le, "c2_lens": c2_p, "c3_lens": c3_p})
                    if Ap * 1e3 <= 6.5 and Rp * 1e6 > rmax_v:
                        rmax_v = Rp * 1e6
                if rmax_v < worst_rmax_um:
                    worst_rmax_um = rmax_v
            if worst_rmax_um < 1.10:
                stem_pen = 35.0 * (1.10 - worst_rmax_um)

        cs_pen = (aux / 90.0) if branch != "4-xover" else 0.0
        m_tgt = target_M if branch == "4-xover" else 420.0
        score = (
            (0.0 if reach_both else 100.0)
            + m_rob_pen
            + stem_pen
            + (3.0 if branch == "4-xover" else 1.5) * abs(math.log(M_est / m_tgt))
            + (0.0 if branch == "4-xover" else 2.0 + cs_pen)
            + (0.0 if knob == "diffraction_lens" else 0.4)
            + 0.25 * abs(math.log(min(abs(sl), 20000.0) / 2200.0))
            + (2.5 * max(abs(sl) / 100000.0 - 1.0, 0.0) if branch != "4-xover" else 0.0)
            + 0.12 * sum((le[n] - 1.0) ** 2 for n in IMG_LENSES)
        )
        scored.append((score, branch, le, knob, sl, M_est, reach_both))

    scored.sort(key=lambda s: s[0])
    _, branch, le, knob, sl, M_est, _ = scored[0]


    illum = choose_illumination(theta_hat, le, pred_M=M_est, allow_mini_search=True, dz_robust_mm=dz_robust_mm)
    le_cand = dict(le)
    le_cand["mini_condenser"] = illum["mini_condenser"]
    le_cand["c2_lens"] = illum["c2_narrow"]
    le_cand["c3_lens"] = illum["c3_narrow"]
    if abs(illum["mini_condenser"] - 1.0) > 1e-6:
        v0 = le_cand["projector_lens_2"]
        lo, hi = max(0.2, v0 - 0.12), min(1.96, v0 + 0.12)
        try:
            if _eval_gh(theta_hat, {**le_cand, "projector_lens_2": lo})[1] * _eval_gh(theta_hat, {**le_cand, "projector_lens_2": hi})[1] <= 0.0:
                le_cand["projector_lens_2"] = float(
                    brentq(lambda v: _eval_gh(theta_hat, {**le_cand, "projector_lens_2": v})[1], lo, hi, xtol=1e-7)
                )
        except ValueError:
            pass
        g_new, _ = _eval_gh(theta_hat, le_cand)
        min_M_ok = 150.0 if branch != "4-xover" else 700.0
        if min_M_ok <= abs(g_new) <= 1450.0:
            le = le_cand
            M_est = abs(g_new)
        else:

            illum = choose_illumination(theta_hat, le, pred_M=M_est, allow_mini_search=False, dz_robust_mm=dz_robust_mm)
            le["c2_lens"] = illum["c2_narrow"]
            le["c3_lens"] = illum["c3_narrow"]
    else:
        le = le_cand

    step = 0.002 if branch != "4-xover" and knob == "diffraction_lens" else 0.01
    _, hp = _eval_gh(theta_hat, {**le, knob: le[knob] + step})
    _, hm = _eval_gh(theta_hat, {**le, knob: le[knob] - step})
    sl = (hp - hm) / (2.0 * step) * THETA_B / PX_UNBINNED

    return dict(
        lens=le,
        knob=knob,
        slope_pred_px_per_unit=float(sl),
        pred_M=float(M_est),
        branch=branch,
        **illum,
    )


def solve_local_zero_crossing(bragg_samples, abs_slope_pred, bounds=PROFILE.focus_bounds):
    if len(bragg_samples) < 2:
        raise ValueError("Need at least 2 Bragg samples")


    by_k = sorted(bragg_samples, key=lambda p: p[0])
    if len(by_k) >= 3:
        i_min = int(np.argmin([p[1] for p in by_k]))
        if 0 < i_min < len(by_k) - 1:
            (kl, Ll), (km, Lm), (kr, Lr) = by_k[i_min - 1], by_k[i_min], by_k[i_min + 1]


            s_same_l = abs(Ll - Lm) / max(km - kl, 1e-9)
            s_opp_r = (Lm + Lr) / max(kr - km, 1e-9)
            s_same_r = abs(Lr - Lm) / max(kr - km, 1e-9)
            s_opp_l = (Ll + Lm) / max(km - kl, 1e-9)
            err_r = abs(math.log(max(s_opp_r, 1.0) / max(s_same_l, 1.0))) + 0.3 * abs(math.log(max(s_opp_r, 1.0) / max(abs_slope_pred, 1.0)))
            err_l = abs(math.log(max(s_opp_l, 1.0) / max(s_same_r, 1.0))) + 0.3 * abs(math.log(max(s_opp_l, 1.0) / max(abs_slope_pred, 1.0)))
            if err_r <= err_l:
                kf = (Lr * km + Lm * kr) / max(Lm + Lr, 1e-12)
                return float(np.clip(kf, *bounds)), True, float(s_opp_r)
            else:
                kf = (Lm * kl + Ll * km) / max(Ll + Lm, 1e-12)
                return float(np.clip(kf, *bounds)), True, float(s_opp_l)


    by_L = sorted(bragg_samples, key=lambda p: p[1])
    p0, p1 = sorted(by_L[:2], key=lambda p: p[0])
    (k0, L0), (k1, L1) = p0, p1
    dk = k1 - k0
    if dk < 1e-9:
        return float(k0), False, abs_slope_pred


    s_opp = (L0 + L1) / dk
    k_opp = (L1 * k0 + L0 * k1) / max(L0 + L1, 1e-12)
    err_opp = abs(math.log(max(s_opp, 1.0) / max(abs_slope_pred, 1.0)))


    if abs(L1 - L0) > 1e-6:
        s_same = abs(L1 - L0) / dk
        k_same = k0 - L0 * dk / (L1 - L0)
        in_b = bounds[0] <= k_same <= bounds[1]
        err_same = abs(math.log(max(s_same, 1.0) / max(abs_slope_pred, 1.0))) + (0.0 if in_b else 10.0)

        if s_same < 0.25 * abs_slope_pred and err_opp < 1.2:
            err_same += 5.0
    else:
        s_same = 0.0
        k_same = 0.5 * (k0 + k1)
        err_same = 1e9

    if err_opp < err_same:
        return float(np.clip(k_opp, *bounds)), True, float(s_opp)
    return float(np.clip(k_same, *bounds)), False, float(s_same)


def _acquire_direct(col, level, lens_exc, specimen_in, exposure_s, binning, acquire_fn=None):
    cf.set_optics(col, level, lens_exc, [])
    for n in fs.DEFLECTORS:
        col.set_deflector(n, 0.0, 0.0)
    col.set_specimen(specimen_in)
    if acquire_fn is not None:
        return acquire_fn(col, exposure_s=exposure_s, binning=binning)
    return col.acquire(exposure_s=exposure_s, binning=binning)


def _image_spot_stats(img, px):
    w = np.asarray(img, dtype=float)
    tot = float(w.sum())
    if tot <= 0.0:
        return np.inf, 0.0
    rows = w.sum(1) / tot
    cols = w.sum(0) / tot
    axis = (np.arange(len(rows)) + 0.5 - len(rows) / 2.0) * px
    cx = float(cols @ axis)
    cy = float(rows @ (-axis))
    r2 = 2.0 * float(cols @ (axis - cx) ** 2 + rows @ (-axis - cy) ** 2)
    return math.sqrt(max(r2, 0.0)) / PX_UNBINNED, tot


def autofocus_and_acquire_grating(
    col,
    level,
    theta_hat,
    target_M=1050.0,
    max_autofocus_shots=4,
    grating_exposure_s=0.05,
    grating_binning=2,
    bragg_exposure_s=2e-3,
    bragg_binning=4,
    acquire_fn=None,
    verbose=False,
):
    """Run complete 3-step Bragg-zero-crossing autofocus + wide-disc cross-grating acquisition."""
    cfg = design_imaging_config(theta_hat, target_M=target_M, dz_robust_mm=0.95)
    le = dict(cfg["lens"])
    knob = cfg["knob"]
    k0 = float(le[knob])
    abs_slope = abs(cfg["slope_pred_px_per_unit"])
    dk_nom = float(np.clip(280.0 / max(abs_slope, 300.0), 0.0004, 0.20))

    if verbose:
        print(f"  [DESIGN] {cfg['branch']} knob={knob} (k0={k0:.4f}, |dL/dk|={abs_slope:.0f} px/u, dk={dk_nom:.4f}, M_est={cfg['pred_M']:.0f}x) | "
              f"mini={cfg['mini_condenser']:.1f} nar(c2={cfg['c2_narrow']:.1f},c3={cfg['c3_narrow']:.2f},Rdef={cfg['pred_R_def600_px']:.0f}px) "
              f"wid(c2={cfg['c2_wide']:.1f},c3={cfg['c3_wide']:.2f},R={cfg['pred_R_wide_px']:.0f}px,a={cfg['pred_alpha_wide_mrad']:.1f}mr)")

    af_shots = 0
    all_shots = []
    bragg_samples = []
    merged_candidates = []

    def shoot_bragg(k_val):
        nonlocal af_shots
        k_val = float(np.clip(k_val, *PROFILE.focus_bounds))
        le_try = dict(le)
        le_try[knob] = k_val
        if knob == "objective_lens":
            ill_k = choose_illumination(theta_hat, le_try, pred_M=cfg["pred_M"], allow_mini_search=False, dz_robust_mm=0.6)
            le_try["c2_lens"] = ill_k["c2_narrow"]
            le_try["c3_lens"] = ill_k["c3_narrow"]
        else:
            le_try["c2_lens"] = cfg["c2_narrow"]
            le_try["c3_lens"] = cfg["c3_narrow"]
        snap = _acquire_direct(col, level, le_try, True, bragg_exposure_s, bragg_binning, acquire_fn=acquire_fn)
        af_shots += 1
        if snap is None:
            rec = dict(k=k_val, ok=False, L_px=None, merged=False, cap=0.0, R_px=np.inf, err="no rays", snap=None)
            all_shots.append(rec)
            return rec
        img = np.asarray(snap["image"])
        px = float(snap["pixel_size_m"])
        cap = float(img.sum()) / max(float(snap["electrons"]), 1.0)
        R_px, _ = _image_spot_stats(img, px)
        max_cap_seen = max([cap] + [s["cap"] for s in all_shots])

        if merged_candidates and max_cap_seen > 0.20:
            merged_candidates[:] = [
                (km, Rm) for (km, Rm) in merged_candidates
                if any(abs(s["k"] - km) < 1e-9 and s["cap"] >= 0.88 * max_cap_seen for s in all_shots)
            ]
        try:
            bm = measure_bragg_robust(img, px)
            L_px = float(bm["length_m"] / PX_UNBINNED)
            if verbose:
                print(f"  [AF #{af_shots}] {knob}={k_val:.5f} -> Bragg L={L_px:.1f} px ({bm['method']}, cap={cap:.2f}, R={R_px:.1f} px)")
            rec = dict(k=k_val, ok=True, L_px=L_px, merged=False, cap=cap, R_px=R_px, obs=bm, snap=snap)
            bragg_samples.append((k_val, L_px))
        except ValueError as exc:


            is_merged = (cap > 0.15 and R_px < 95.0 and (max_cap_seen <= 0.20 or cap >= 0.88 * max_cap_seen))
            tag = "MERGED-AT-FOCUS" if is_merged else f"no 5-spot ({exc})"
            if verbose:
                print(f"  [AF #{af_shots}] {knob}={k_val:.5f} -> {tag}; cap={cap:.2f}, R={R_px:.1f} px")
            rec = dict(k=k_val, ok=False, L_px=None, merged=is_merged, cap=cap, R_px=R_px, err=str(exc), snap=snap)
            if is_merged:
                merged_candidates.append((k_val, R_px))
        all_shots.append(rec)
        return rec


    r0 = shoot_bragg(k0)


    step_dir = 1.0 if (k0 + dk_nom <= 1.92) else -1.0
    r1 = shoot_bragg(k0 + step_dir * dk_nom)


    if r0["merged"] and r1["ok"] and r1["L_px"] > 600.0 and r0["cap"] < 0.34:
        r0["merged"] = False
        merged_candidates[:] = [m for m in merged_candidates if abs(m[0] - r0["k"]) > 1e-9]
        if verbose:
            print(f"    -> Shot #1 (cap={r0['cap']:.2f}, R={r0['R_px']:.1f}) rejected as off-camera Bragg (Shot #2 L={r1['L_px']:.0f} px)")


    k_foc = k0
    bounce_bracket = None
    while af_shots < max_autofocus_shots:

        if merged_candidates:
            km, Rm = min(merged_candidates, key=lambda p: p[1])
            k_foc = km
            if Rm < 90.0:
                break

        if len(bragg_samples) >= 2:
            k_foc, bracketed, s_meas = solve_local_zero_crossing(bragg_samples, abs_slope)
            L_min = min(p[1] for p in bragg_samples)

            if bracketed and (L_min < 140.0 or (len(bragg_samples) >= 3 and L_min < 220.0)):
                break
            near_prev = [s for s in all_shots if abs(s["k"] - k_foc) < 0.03 * dk_nom]
            if near_prev:
                s_p = near_prev[0]
                if not s_p["ok"] and s_p["R_px"] < 260.0 and s_meas > 100.0:
                    kb_near = min(bragg_samples, key=lambda p: p[1])[0]
                    d_app = math.copysign(1.0, s_p["k"] - kb_near)
                    dk_ext = float(np.clip(0.95 * (s_p["R_px"] / 0.71) / s_meas, 0.15 * dk_nom, 2.5 * dk_nom))
                    k_try = float(np.clip(s_p["k"] + d_app * dk_ext, *PROFILE.focus_bounds))
                    if all(abs(s["k"] - k_try) > 0.02 * dk_nom for s in all_shots):
                        r_new = shoot_bragg(k_try)
                        if r_new["merged"] and r_new["R_px"] < 95.0:
                            k_foc = r_new["k"]
                            break

                        if not r_new["ok"] and r_new["R_px"] > s_p["R_px"] * 0.9:
                            bounce_bracket = (s_p["k"], s_p["R_px"], r_new["k"], r_new["R_px"])
                            break
                        continue
                break
            r_new = shoot_bragg(k_foc)
            if r_new["merged"] and r_new["R_px"] < 95.0:
                k_foc = r_new["k"]
                break
            continue

        if len(bragg_samples) == 1:
            kb, Lb = bragg_samples[0]
            s_kb = [s for s in all_shots if s["ok"]][-1]
            r_kb = s_kb["R_px"]
            max_cap = max(s["cap"] for s in all_shots)
            others = [s for s in all_shots if not s["ok"]]

            s_eff = abs_slope
            non_clip = [s for s in all_shots if not (not s["ok"] and s["R_px"] < 140.0 and s["cap"] < 0.85 * max_cap)]
            for i_a in range(len(non_clip)):
                for i_b in range(i_a + 1, len(non_clip)):
                    dk_ab = abs(non_clip[i_a]["k"] - non_clip[i_b]["k"])
                    dR_ab = abs(non_clip[i_a]["R_px"] - non_clip[i_b]["R_px"])
                    if dk_ab > 0.15 * dk_nom and dR_ab > 80.0:
                        s_est_ab = 0.85 * (dR_ab / 0.71) / dk_ab
                        if s_est_ab > s_eff:
                            s_eff = s_est_ab


            off_cam = [s for s in others if s["R_px"] < 140.0 and s["cap"] < 0.85 * max_cap]
            if off_cam and len(others) >= 2:

                s_oc = min(off_cam, key=lambda s: abs(s["k"] - kb))
                k_next = kb + 0.35 * (s_oc["k"] - kb)
                if all(abs(s["k"] - k_next) > 0.04 * dk_nom for s in all_shots):
                    r_new = shoot_bragg(k_next)
                    if r_new["merged"] and r_new["R_px"] < 95.0:
                        k_foc = r_new["k"]
                        break
                    continue

            if others:

                non_oc_others = [s for s in others if s not in off_cam]
                s_oth = min(non_oc_others or others, key=lambda s: abs(s["k"] - kb))
                if s_oth in off_cam and Lb > 400.0:
                    d_sign = math.copysign(1.0, kb - s_oth["k"])
                elif s_oth["R_px"] < 0.65 * r_kb:
                    d_sign = math.copysign(1.0, s_oth["k"] - kb)
                else:
                    d_sign = math.copysign(1.0, kb - s_oth["k"])
            else:
                d_sign = step_dir
            step = float(np.clip(0.85 * Lb / max(s_eff, 300.0), 0.25 * dk_nom, 2.5 * dk_nom))
            k_next = kb + d_sign * step
            if any(abs(s["k"] - k_next) < 0.05 * dk_nom for s in all_shots):
                k_next = kb - d_sign * step
            r_new = shoot_bragg(k_next)
            if r_new["merged"] and r_new["R_px"] < 95.0:
                k_foc = r_new["k"]
                break
            continue


        by_r = sorted(all_shots, key=lambda s: s["R_px"])
        s_best, s_worse = by_r[0], by_r[1]
        d_sign = math.copysign(1.0, s_best["k"] - s_worse["k"])
        dR = s_worse["R_px"] - s_best["R_px"]
        dk_pair = abs(s_best["k"] - s_worse["k"])
        if dR > 30.0 and dk_pair > 1e-6:
            step = float(np.clip(0.90 * s_best["R_px"] * dk_pair / dR, 0.35 * dk_nom, 2.8 * dk_nom))
        else:
            step = 1.4 * dk_nom
        k_next = s_best["k"] + d_sign * step
        if any(abs(s["k"] - k_next) < 0.05 * dk_nom for s in all_shots):
            k_next = s_best["k"] - d_sign * 1.4 * dk_nom
        r_new = shoot_bragg(k_next)
        if r_new["merged"] and r_new["R_px"] < 95.0:
            k_foc = r_new["k"]
            break


    if merged_candidates and min(p[1] for p in merged_candidates) < 95.0:
        km, Rm = min(merged_candidates, key=lambda p: p[1])
        k_foc = km
        if len(bragg_samples) >= 2:
            kf_b, brk, _ = solve_local_zero_crossing(bragg_samples, abs_slope)
            if brk and min(p[1] for p in bragg_samples) < 350.0 and abs(kf_b - km) < 0.35 * dk_nom:
                k_foc = kf_b
    elif bounce_bracket is not None:
        ka, Ra, kb, Rb = bounce_bracket
        k_foc = (Rb * ka + Ra * kb) / max(Ra + Rb, 1e-12)
    elif len(bragg_samples) >= 2:
        k_foc, brk, _ = solve_local_zero_crossing(bragg_samples, abs_slope)
        s_tight = min(all_shots, key=lambda s: s["R_px"])
        if not s_tight["ok"] and s_tight["R_px"] < 180.0 and s_tight["R_px"] < 0.5 * min(p[1] for p in bragg_samples):
            k_foc = s_tight["k"]
    else:
        k_foc = min(all_shots, key=lambda s: s["R_px"])["k"]


    le_foc = dict(le)
    le_foc[knob] = float(np.clip(k_foc, *PROFILE.focus_bounds))


    theta_illum = copy.deepcopy(theta_hat)
    if abs(k_foc - k0) > 0.001 and "objective_lens" in theta_illum:
        dz_g = np.linspace(-1.35, 1.35, 55)
        hs = []
        for dz in dz_g:
            pt = copy.deepcopy(theta_hat)
            pt["objective_lens"]["z_mm"] += float(dz)
            hs.append(_eval_gh(pt, le_foc)[1])

        best_dz = None
        for i_dz in range(len(dz_g) - 1):
            if hs[i_dz] * hs[i_dz + 1] <= 0.0:
                def _h_dz(dz_v):
                    pt = copy.deepcopy(theta_hat)
                    pt["objective_lens"]["z_mm"] += float(dz_v)
                    return _eval_gh(pt, le_foc)[1]
                try:
                    r_dz = float(brentq(_h_dz, dz_g[i_dz], dz_g[i_dz + 1], xtol=1e-4))
                    if best_dz is None or abs(r_dz) < abs(best_dz):
                        best_dz = r_dz
                except ValueError:
                    pass
        if best_dz is None:
            best_dz = float(dz_g[int(np.argmin(np.abs(hs)))])
        theta_illum["objective_lens"]["z_mm"] += best_dz

    g_foc_est, _ = _eval_gh(theta_illum, le_foc)
    M_est_foc = max(abs(g_foc_est), 200.0)
    illum_foc = choose_illumination(theta_illum, le_foc, pred_M=M_est_foc, allow_mini_search=False, dz_robust_mm=0.35)
    le_foc["c2_lens"] = illum_foc["c2_wide"]
    le_foc["c3_lens"] = illum_foc["c3_wide"]

    use_bin = 1 if (cfg["branch"] != "4-xover" or M_est_foc < 700.0) else grating_binning
    grating_shots = 0
    best_grating = None
    illum_trials = [(illum_foc["c2_wide"], illum_foc["c3_wide"])]

    for attempt in range(2):
        le_try = dict(le_foc)
        le_try["c2_lens"] = float(np.clip(illum_trials[attempt][0], 0.0, 2.0))
        le_try["c3_lens"] = float(np.clip(illum_trials[attempt][1], 0.0, 2.0))
        snap = _acquire_direct(
            col, level, le_try, True, grating_exposure_s, use_bin, acquire_fn=acquire_fn
        )
        grating_shots += 1
        if snap is None:
            if attempt == 0:
                illum_trials.append((cfg["c2_narrow"], cfg["c3_narrow"]))
            continue
        img = np.asarray(snap["image"])
        px = float(snap["pixel_size_m"])
        cells = None
        err = None
        try:
            cells = l1.measure(img, px)
        except Exception as exc:
            err = str(exc)

        n_cells = len(cells[0]) if cells is not None else 0
        R_disc_px, _ = _image_spot_stats(img, px)
        if verbose:
            print(f"  [GRATING #{grating_shots}] {knob}={le_try[knob]:.5f}, c2={le_try['c2_lens']:.1f}, c3={le_try['c3_lens']:.2f} "
                  f"(bin={use_bin}) -> cells={n_cells}, R_disc={R_disc_px:.1f} px" + (f" ({err})" if err else ""))


        def _gr_rank(g):
            ok_n = g["n_cells"] >= 15
            ok_r = g["R_disc_px"] <= 480.0
            return (int(ok_n and ok_r), int(ok_n), g["n_cells"] if ok_r else -g["R_disc_px"])

        cand_gr = dict(
            cells=cells,
            n_cells=n_cells,
            setting=dict(lens=dict(le_try), deflector={}, down=[]),
            snap=snap,
            R_disc_px=R_disc_px,
            error=err,
        )
        if best_grating is None or _gr_rank(cand_gr) > _gr_rank(best_grating):
            best_grating = cand_gr
        if n_cells >= 20 and R_disc_px <= 450.0:
            break

        if attempt == 0:
            if R_disc_px > 380.0:

                c2_new = cfg["c2_narrow"]
                frac = float(np.clip(240.0 / R_disc_px, 0.20, 0.65))
                c3_new = cfg["c3_narrow"] + frac * (le_try["c3_lens"] - cfg["c3_narrow"])
                if abs(c3_new - le_try["c3_lens"]) < 0.05:
                    c3_new = 0.5 * (cfg["c3_narrow"] + le_try["c3_lens"])
            elif R_disc_px < 120.0:
                if R_disc_px < 35.0:


                    c2_new = cfg["c2_narrow"]
                    best_c3 = None
                    for dc3 in (-0.18, -0.14, 0.14, 0.18, -0.24, 0.24):
                        c3_c = float(np.clip(cfg["c3_narrow"] + dc3, 0.0, 2.0))
                        if abs(c2_new - le_try["c2_lens"]) < 0.05 and abs(c3_c - le_try["c3_lens"]) < 0.10:
                            continue
                        R_sp, A_sp = _spec_beam_ra(theta_illum, {**le_foc, "c2_lens": c2_new, "c3_lens": c3_c})
                        rf = M_est_foc * R_sp / PX_UNBINNED
                        sc_c = abs(math.log(max(rf, 10.0) / 150.0)) * 40.0 + max(A_sp * 1e3 - 3.0, 0.0) ** 2 * 50.0
                        if best_c3 is None or sc_c < best_c3[0]:
                            best_c3 = (sc_c, c3_c)
                    c3_new = best_c3[1] if best_c3 is not None else float(np.clip(cfg["c3_narrow"] + 0.16, 0.0, 2.0))
                else:

                    c2_new = le_try["c2_lens"]
                    d_c3 = le_try["c3_lens"] - cfg["c3_narrow"]
                    if abs(d_c3) < 0.03:
                        step_c3 = 0.08 if le_try["c3_lens"] < 1.0 else -0.08
                    else:
                        step_c3 = math.copysign(float(np.clip(0.45 * abs(d_c3), 0.05, 0.12)), d_c3)
                    c3_new = float(np.clip(le_try["c3_lens"] + step_c3, 0.0, 2.0))
            else:
                scale = R_disc_px / max(illum_foc["pred_R_wide_px"], 1.0)
                target_scaled = 280.0 / np.clip(scale, 0.25, 4.0)
                illum_adj = choose_illumination(
                    theta_illum, le_foc, pred_M=M_est_foc, target_wide_px=target_scaled, allow_mini_search=False, dz_robust_mm=0.2
                )
                c2_new, c3_new = illum_adj["c2_wide"], illum_adj["c3_wide"]
                if abs(c3_new - le_try["c3_lens"]) < 0.05 and abs(c2_new - le_try["c2_lens"]) < 0.1:
                    c3_new = float(np.clip(le_try["c3_lens"] + (0.20 if le_try["c3_lens"] < 1.0 else -0.20), 0.0, 2.0))
            illum_trials.append((c2_new, c3_new))

    return dict(
        success=bool(best_grating is not None and best_grating["n_cells"] >= 15),
        cells=best_grating["cells"] if best_grating else None,
        n_cells=best_grating["n_cells"] if best_grating else 0,
        grating_setting=best_grating["setting"] if best_grating else None,
        grating_snap=best_grating["snap"] if best_grating else None,
        autofocus_shots=af_shots,
        grating_shots=grating_shots,
        total_shots=af_shots + grating_shots,
        bragg_samples=bragg_samples,
        design=cfg,
        exc_focus=float(le_foc[knob]),
    )


def verify_grating_at_truth(cells, truth, setting):
    """Dev validation helper: compute RMS and max cell residual [unbinned px] vs exact nonlinear truth."""
    import aberr
    xs, centres, _ = cells
    col_tr = aberr.Column(truth, setting["lens"], setting.get("deflector", {}))
    S0S = col_tr.lin["source_to_spec"]
    t = np.linalg.solve(S0S[:2, 2:], xs.T).T
    th = t @ S0S[2:, 2:].T
    pred = col_tr.trace(np.hstack([xs, th]), iters=4)[:, :2]
    diff_px = np.hypot(*(pred - centres).T) / PX_UNBINNED
    return float(np.sqrt(np.mean(diff_px ** 2))), float(np.max(diff_px))
