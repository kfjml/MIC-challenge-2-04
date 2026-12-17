from __future__ import annotations

import hashlib
import json
import math
from tempfile import NamedTemporaryFile
import sys
from pathlib import Path

import numba as nb
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO / "analytic"), str(REPO / "pipeline"),
           str(REPO / "EDMORE" / "vendor" / "talos-twin"),
           str(REPO / "EDMORE" / "vendor" / "emtwin")):
    if _p not in sys.path:
        sys.path.append(_p)

import design  # noqa: E402
import fastsim as fs  # noqa: E402

Q_E = 1.602176634e-19
M_E = 9.1093837015e-31
C_L = 299792458.0
EPS = Q_E / (2.0 * M_E * C_L ** 2)
ETA = math.sqrt(Q_E / (2.0 * M_E))

Z_CUT = 0.250       # Below gun_deflector & C1 tails; purely public electrostatic gun/accel
Z_CONST = 0.480     # Exact end of last accelerator step: 0.40 + 10 * 0.008 m
Z_SPEC = float(fs.ZSPEC)
Z_CAM = float(fs.ZCAM)
PHI_FINAL = float(fs.D["phi"])
CM_NOM = ETA / math.sqrt(PHI_FINAL * (1.0 + EPS * PHI_FINAL))
C2_NOM = 0.25 * CM_NOM * CM_NOM
RAP_NOM = float(fs.D["apertures"]["c2_aperture"]["diameter"]) / 2.0
SIG_S_NOM = float(fs.D["source_size_fwhm"]) / 2.3548
SIG_E_NOM = max(float(fs.D["energy_spread_fwhm"]) / 2.3548, 1e-3)
DE_SPAN_ORACLE = 3.0 * SIG_E_NOM + 20.0
DE_GL_ORACLE = DE_SPAN_ORACLE / math.sqrt(3.0)


_CACHE_FILE = design.CACHE.with_suffix(".electrostatic.json")


def _electrostatic_provenance():
    vendor = REPO / "EDMORE" / "vendor"
    sources = {Path(design.DESIGN_YAML), Path(design.__file__), design.PROFILE_PATH}
    sources.update((vendor / "emtwin").rglob("*.py"))
    sources.update((vendor / "talos-twin" / "tem_twin3").glob("edmore_emtwin*.py"))
    digest = hashlib.sha256()
    for path in sorted(sources):

        try:
            name = str(path.relative_to(REPO))
        except ValueError:
            name = str(path)
        digest.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    return {"schema": 1, "public_inputs_sha256": digest.hexdigest(), "rtol": 1e-8}


def _load_electrostatic():
    provenance = _electrostatic_provenance()
    if _CACHE_FILE.exists():
        try:
            d = json.loads(_CACHE_FILE.read_text())
            if isinstance(d, dict) and d.get("provenance") == provenance:
                phi0 = float(d["phi0"])
                steps = np.ascontiguousarray(d["steps"], dtype=np.float64)
                if (np.isfinite(phi0) and steps.ndim == 2 and steps.shape[1] == 4
                        and np.all(np.isfinite(steps))):
                    return phi0, steps
        except (OSError, ValueError, KeyError, TypeError):
            pass
    build, load_tree, RaySim = design._emtwin()
    scope = build(load_tree(str(design.DESIGN_YAML)))
    rs = RaySim(scope, rtol=1e-8)
    phi0 = float(rs.phi0)
    steps = np.ascontiguousarray(rs.steps, dtype=np.float64)
    try:
        _CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", dir=_CACHE_FILE.parent, delete=False) as tmp:
            json.dump({"provenance": provenance, "phi0": phi0, "steps": steps.tolist()}, tmp)
        Path(tmp.name).replace(_CACHE_FILE)
    except OSError:
        pass  # Persistence is optional, including in read-only environments.
    return phi0, steps


PHI0, STEPS = _load_electrostatic()


# Both potential kernels adapt _axial_U from EDMORE/vendor/emtwin/emtwin/RaySim.py (Apache-2.0).
@nb.njit(cache=True, fastmath=True, inline="always")
def _axial_U_par(z, phi0, steps):
    U0 = phi0
    U1 = 0.0
    U2 = 0.0
    for k in range(steps.shape[0]):
        d = steps[k, 1]
        u = (z - steps[k, 0]) / d
        dU = steps[k, 2]
        if u >= steps[k, 3]:
            U0 += dU
        elif u > -steps[k, 3]:
            T = math.tanh(u)
            s2 = 1.0 - T * T
            U0 += dU * 0.5 * (1.0 + T)
            U1 += dU * 0.5 * s2 / d
            U2 += dU * (-T * s2) / (d * d)
    return U0, U1, U2


@nb.njit(cache=True, fastmath=True, inline="always")
def _axial_U_full(z, phi0, steps):
    if z >= Z_CONST:
        return PHI_FINAL, 0.0, 0.0, 0.0, 0.0
    U0 = phi0
    U1 = 0.0
    U2 = 0.0
    U3 = 0.0
    U4 = 0.0
    for k in range(steps.shape[0]):
        d = steps[k, 1]
        u = (z - steps[k, 0]) / d
        dU = steps[k, 2]
        if u >= steps[k, 3]:
            U0 += dU
        elif u > -steps[k, 3]:
            T = math.tanh(u)
            s2 = 1.0 - T * T
            U0 += dU * 0.5 * (1.0 + T)
            U1 += dU * 0.5 * s2 / d
            U2 += dU * (-T * s2) / (d * d)
            U3 += dU * s2 * (3.0 * T * T - 1.0) / (d * d * d)
            U4 += dU * 4.0 * T * s2 * (2.0 - 3.0 * T * T) / (d * d * d * d)
    return U0, U1, U2, U3, U4


@nb.njit(cache=True, fastmath=True, inline="always")
def _axial_B(z, L):
    s = 0.0
    for i in range(L.shape[0]):
        Bn = L[i, 2]
        if Bn == 0.0:
            continue
        zeta = (z - L[i, 0]) / L[i, 1]
        if abs(zeta) < L[i, 4]:
            s += Bn * (1.0 / (1.0 + zeta * zeta) - L[i, 3])
    return s


@nb.njit(cache=True, fastmath=True, inline="always")
def _axial_B_full(z, L):
    """Returns (B, B1, B2, B3) on axis matching RaySim._glaser_local."""
    B0 = 0.0
    B1 = 0.0
    B2 = 0.0
    B3 = 0.0
    for i in range(L.shape[0]):
        Bn = L[i, 2]
        if Bn == 0.0:
            continue
        a = L[i, 1]
        s = z - L[i, 0]
        if abs(s) >= L[i, 4] * a:
            continue
        a2 = a * a
        Dn = a2 + s * s
        iD = 1.0 / Dn
        iD2 = iD * iD
        B0 += Bn * (a2 * iD - L[i, 3])
        B1 += Bn * (-2.0 * a2 * s * iD2)
        B2 += Bn * (a2 * (6.0 * s * s - 2.0 * a2) * iD2 * iD)
        B3 += Bn * (24.0 * a2 * s * (a2 - s * s) * iD2 * iD2)
    return B0, B1, B2, B3


@nb.njit(cache=True, fastmath=True, inline="always")
def _dipole_B(z, D):
    """Returns (By_dip, Bx_dip) where D rows are [z1, z2, d, K, bx, by] and By+=bx*g, Bx+=-by*g."""
    by_add = 0.0
    bx_add = 0.0
    for i in range(D.shape[0]):
        bx = D[i, 4]
        by = D[i, 5]
        if bx == 0.0 and by == 0.0:
            continue
        z1 = D[i, 0]
        z2 = D[i, 1]
        d = D[i, 2]
        K = D[i, 3]
        if z < z1 - K * d or z > z2 + K * d:
            continue
        g = 0.5 * (math.tanh((z - z1) / d) - math.tanh((z - z2) / d))
        by_add += bx * g
        bx_add += -by * g
    return by_add, bx_add


# Paraxial equation and RK4 steps adapted from emtwin RaySim.py (_par_rhs, paraxial_kernel).
@nb.njit(cache=True, fastmath=True)
def _par_rhs(z, r, rp, L, phi0, steps):
    U0, U1, U2 = _axial_U_par(z, phi0, steps)
    B = _axial_B(z, L)
    ph = U0 * (1.0 + EPS * U0)
    gs = 1.0 + 2.0 * EPS * U0
    return -gs * U1 / (2.0 * ph) * rp - (gs * U2 / (4.0 * ph) + ETA * ETA * B * B / (4.0 * ph)) * r


@nb.njit(cache=True, fastmath=True)
def _rk4_par_seg(L, phi0, steps, z_start, r0, rp0, z_end, ef, ld, hmax):
    r = r0
    rp = rp0
    z = z_start
    while z < z_end - 1e-15:
        h = hmax
        for k in range(steps.shape[0]):
            d = steps[k, 1]
            u = (z - steps[k, 0]) / d
            if abs(u) < steps[k, 3] + 0.5:
                hi = ef * d * (1.0 + 0.05 * u * u)
                if hi < h:
                    h = hi
        for i in range(L.shape[0]):
            if L[i, 2] == 0.0:
                continue
            zeta = (z - L[i, 0]) / L[i, 1]
            if abs(zeta) < L[i, 4] + 0.5:
                hi = L[i, 1] * (1.0 + zeta * zeta) / ld
                if hi < h:
                    h = hi
        if h < 1e-6:
            h = 1e-6
        if z + h > z_end:
            h = z_end - z
        k1r = rp
        k1v = _par_rhs(z, r, rp, L, phi0, steps)
        k2r = rp + 0.5 * h * k1v
        k2v = _par_rhs(z + 0.5 * h, r + 0.5 * h * k1r, k2r, L, phi0, steps)
        k3r = rp + 0.5 * h * k2v
        k3v = _par_rhs(z + 0.5 * h, r + 0.5 * h * k2r, k3r, L, phi0, steps)
        k4r = rp + h * k3v
        k4v = _par_rhs(z + h, r + h * k3r, k4r, L, phi0, steps)
        r += (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        rp += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        z += h
    return r, rp


@nb.njit(cache=True, fastmath=True)
def _hybrid_480_one(L, phi0, steps, z_cut, r_cut, rp_cut, z_ap, c2, ef, ld_rk, kfrac):
    r, rp = _rk4_par_seg(L, phi0, steps, z_cut, r_cut, rp_cut, Z_CONST, ef, ld_rk, 4e-3)
    c1 = 0.5 - math.sqrt(3.0) / 6.0
    cc2 = 0.5 + math.sqrt(3.0) / 6.0
    s3 = math.sqrt(3.0) / 12.0
    z = Z_CONST
    while z < z_ap - 1e-15:
        h = fs._step_len(z, L, c2, 1e-6, 2e-3, kfrac)
        if z + h > z_ap:
            h = z_ap - z
        b1 = _axial_B(z + c1 * h, L)
        b2 = _axial_B(z + cc2 * h, L)
        q1 = c2 * b1 * b1
        q2 = c2 * b2 * b2
        e11, e12, e21, e22 = fs._expm2(s3 * h * h * (q2 - q1), h, -0.5 * h * (q1 + q2))
        nr = e11 * r + e12 * rp
        nrp = e21 * r + e22 * rp
        r, rp = nr, nrp
        z += h
    return r


@nb.njit(cache=True, parallel=True, fastmath=True)
def _log_current_batch_nb(Ls, z_aps, c2s, phi0, steps, z_cut, r_cut, rp_cut, ef, ld_rk, kfrac):
    n = Ls.shape[0]
    out = np.empty(n)
    for i in nb.prange(n):
        r = _hybrid_480_one(Ls[i], phi0, steps, z_cut, r_cut, rp_cut, z_aps[i], c2s[i], ef, ld_rk, kfrac)
        out[i] = -2.0 * math.log(max(abs(r), 1e-30))
    return out


def _precompute_zcut_paraxial():
    L_zero = np.zeros((fs.NL, 5), dtype=np.float64)
    rb, rbp = _rk4_par_seg(L_zero, PHI0, STEPS, 0.0, 0.0, 1.0, Z_CUT, 0.02, 40.0, 1e-3)
    ra, rap = _rk4_par_seg(L_zero, PHI0, STEPS, 0.0, 1.0, 0.0, Z_CUT, 0.02, 40.0, 1e-3)
    return float(ra), float(rap), float(rb), float(rbp)


_RA_CUT, _RAP_CUT, _RB_CUT, _RBP_CUT = _precompute_zcut_paraxial()


def log_current_batch(L, ap_z, c2=None, ef=0.12, ld_rk=32.0, kfrac=0.018):
    Ls = np.ascontiguousarray(L, dtype=np.float64)
    if Ls.ndim == 2:
        Ls = Ls[None]
    n = Ls.shape[0]
    if np.ndim(ap_z) == 0:
        z_aps = np.full(n, float(ap_z), dtype=np.float64)
    else:
        z_aps = np.ascontiguousarray(ap_z, dtype=np.float64)
    if c2 is None:
        c2s = np.full(n, C2_NOM, dtype=np.float64)
    elif np.ndim(c2) == 0:
        c2s = np.full(n, float(c2), dtype=np.float64)
    else:
        c2s = np.ascontiguousarray(c2, dtype=np.float64)
    return _log_current_batch_nb(Ls, z_aps, c2s, PHI0, STEPS, Z_CUT, _RB_CUT, _RBP_CUT, ef, ld_rk, kfrac)


@nb.njit(cache=True, fastmath=True, inline="always")
def _next_active_or_step(z, z_end, L, steps, D, ef, ld, df, hmax):
    """Return (is_drift, h): jump field-free gaps in one exact drift step; otherwise RK4 step h."""
    h = hmax
    active = False
    z_next = z_end

    if z < Z_CONST:
        for k in range(steps.shape[0]):
            d = steps[k, 1]
            z_lo = steps[k, 0] - steps[k, 3] * d
            z_hi = steps[k, 0] + steps[k, 3] * d
            if z < z_lo:
                if z_lo < z_next:
                    z_next = z_lo
            elif z < z_hi:
                active = True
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
        if z < z_lo:
            if z_lo < z_next:
                z_next = z_lo
        elif z < z_hi:
            active = True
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
        if z < z_lo:
            if z_lo < z_next:
                z_next = z_lo
        elif z < z_hi:
            active = True
            hi = df * d
            if hi < h:
                h = hi

    if not active:
        return True, z_next - z

    if h < 1e-6:
        h = 1e-6
    if z + h > z_end:
        h = z_end - z
    return False, h


@nb.njit(cache=True, fastmath=True, inline="always")
def _eval_accels_bundle_dE(K, x, y, xp, yp, dE_arr,
                           U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, ax, ay):
    """Exact relativistic off-axis (x'', y'') for K rays with per-ray dE sharing axial fields."""
    has_E = (U1 != 0.0 or U2 != 0.0 or U3 != 0.0 or U4 != 0.0)
    for k in range(K):
        xk = x[k]
        yk = y[k]
        vx = xp[k]
        vy = yp[k]
        r2 = xk * xk + yk * yk

        Bz = B0 - 0.25 * r2 * B2
        Br = -0.5 * B1 + 0.0625 * r2 * B3
        Bx = xk * Br + bx_d
        By = yk * Br + by_d

        if has_E:
            phi = U0 - 0.25 * r2 * U2 + (r2 * r2) * U4 * 0.015625 + dE_arr[k]
            gr = -0.5 * U2 + 0.0625 * r2 * U4
            px = xk * gr
            py = yk * gr
            pz = U1 - 0.25 * r2 * U3
        else:
            phi = U0 + dE_arr[k]
            px = 0.0
            py = 0.0
            pz = 0.0

        if phi <= 0.0:
            phi = 1e-6
        ph = phi * (1.0 + EPS * phi)
        rho2 = 1.0 + vx * vx + vy * vy
        rho = math.sqrt(rho2)
        cm = ETA * rho / math.sqrt(ph)
        amx = cm * ((1.0 + vx * vx) * By - vy * Bz - vx * vy * Bx)
        amy = cm * (-(1.0 + vy * vy) * Bx + vx * Bz + vx * vy * By)

        if has_E:
            gs = 1.0 + 2.0 * EPS * phi
            ce = rho2 * gs / (2.0 * ph)
            ax[k] = ce * (px - vx * pz) + amx
            ay[k] = ce * (py - vy * pz) + amy
        else:
            ax[k] = amx
            ay[k] = amy


@nb.njit(cache=True, fastmath=True)
def _trace_bundle_rk4_dE(L, phi0, steps, D, x, y, xp, yp, dE_arr, z_start, z_end, ef, ld, df, hmax):
    """Integrate K rays (with per-ray energy offsets dE_arr) in-place from z_start to z_end."""
    K = x.shape[0]
    x2 = np.empty(K); y2 = np.empty(K); xp2 = np.empty(K); yp2 = np.empty(K)
    x3 = np.empty(K); y3 = np.empty(K); xp3 = np.empty(K); yp3 = np.empty(K)
    x4 = np.empty(K); y4 = np.empty(K); xp4 = np.empty(K); yp4 = np.empty(K)
    a1x = np.empty(K); a1y = np.empty(K)
    a2x = np.empty(K); a2y = np.empty(K)
    a3x = np.empty(K); a3y = np.empty(K)
    a4x = np.empty(K); a4y = np.empty(K)

    z = z_start
    while z < z_end - 1e-15:
        is_drift, h = _next_active_or_step(z, z_end, L, steps, D, ef, ld, df, hmax)
        if is_drift:
            for k in range(K):
                x[k] += xp[k] * h
                y[k] += yp[k] * h
            z += h
            continue

        hh = 0.5 * h
        U0, U1, U2, U3, U4 = _axial_U_full(z, phi0, steps)
        B0, B1, B2, B3 = _axial_B_full(z, L)
        by_d, bx_d = _dipole_B(z, D)
        _eval_accels_bundle_dE(K, x, y, xp, yp, dE_arr,
                               U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a1x, a1y)

        zh = z + hh
        U0, U1, U2, U3, U4 = _axial_U_full(zh, phi0, steps)
        B0, B1, B2, B3 = _axial_B_full(zh, L)
        by_d, bx_d = _dipole_B(zh, D)
        for k in range(K):
            x2[k] = x[k] + hh * xp[k]
            y2[k] = y[k] + hh * yp[k]
            xp2[k] = xp[k] + hh * a1x[k]
            yp2[k] = yp[k] + hh * a1y[k]
        _eval_accels_bundle_dE(K, x2, y2, xp2, yp2, dE_arr,
                               U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a2x, a2y)

        for k in range(K):
            x3[k] = x[k] + hh * xp2[k]
            y3[k] = y[k] + hh * yp2[k]
            xp3[k] = xp[k] + hh * a2x[k]
            yp3[k] = yp[k] + hh * a2y[k]
        _eval_accels_bundle_dE(K, x3, y3, xp3, yp3, dE_arr,
                               U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a3x, a3y)

        ze = z + h
        U0, U1, U2, U3, U4 = _axial_U_full(ze, phi0, steps)
        B0, B1, B2, B3 = _axial_B_full(ze, L)
        by_d, bx_d = _dipole_B(ze, D)
        for k in range(K):
            x4[k] = x[k] + h * xp3[k]
            y4[k] = y[k] + h * yp3[k]
            xp4[k] = xp[k] + h * a3x[k]
            yp4[k] = yp[k] + h * a3y[k]
        _eval_accels_bundle_dE(K, x4, y4, xp4, yp4, dE_arr,
                               U0, U1, U2, U3, U4, B0, B1, B2, B3, by_d, bx_d, a4x, a4y)

        h6 = h / 6.0
        for k in range(K):
            x[k] += h6 * (xp[k] + 2.0 * xp2[k] + 2.0 * xp3[k] + xp4[k])
            y[k] += h6 * (yp[k] + 2.0 * yp2[k] + 2.0 * yp3[k] + yp4[k])
            xp[k] += h6 * (a1x[k] + 2.0 * a2x[k] + 2.0 * a3x[k] + a4x[k])
            yp[k] += h6 * (a1y[k] + 2.0 * a2y[k] + 2.0 * a3y[k] + a4y[k])
        z = ze


_RHO9 = math.sqrt(2.0 / 3.0)
_DISC9_U = np.array([
    [0.0, 0.0],
    [_RHO9, 0.0],
    [_RHO9 * math.sqrt(0.5), _RHO9 * math.sqrt(0.5)],
    [0.0, _RHO9],
    [-_RHO9 * math.sqrt(0.5), _RHO9 * math.sqrt(0.5)],
    [-_RHO9, 0.0],
    [-_RHO9 * math.sqrt(0.5), -_RHO9 * math.sqrt(0.5)],
    [0.0, -_RHO9],
    [_RHO9 * math.sqrt(0.5), -_RHO9 * math.sqrt(0.5)],
], dtype=np.float64)
_DISC9_W = np.array([0.25, 0.09375, 0.09375, 0.09375, 0.09375, 0.09375, 0.09375, 0.09375, 0.09375], dtype=np.float64)


@nb.njit(cache=True, fastmath=True)
def _gun_spot_one(L, D, z_ap, dE, rap, sig_s, sig_E, de_proj, phi0, steps,
                  ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax,
                  out_mom):
    """Exact oracle-matched blank spot moments (cx, cy, log_r) [m] for one column & setting."""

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

    _trace_bundle_rk4_dE(L, phi0, steps, D, px, py, pxp, pyp, dE0, Z_CUT, z_ap, ef, ld, df, hmax)

    refx = px[0]
    refy = py[0]
    m00 = (px[1] - px[2]) / (2.0 * ex)
    m10 = (py[1] - py[2]) / (2.0 * ex)
    m01 = (px[3] - px[4]) / (2.0 * ex)
    m11 = (py[3] - py[4]) / (2.0 * ex)
    m02 = (px[5] - px[6]) / (2.0 * et)
    m12 = (py[5] - py[6]) / (2.0 * et)
    m03 = (px[7] - px[8]) / (2.0 * et)
    m13 = (py[7] - py[8]) / (2.0 * et)

    idet = 1.0 / (m02 * m13 - m03 * m12)
    i00 = m13 * idet
    i01 = -m03 * idet
    i10 = -m12 * idet
    i11 = m02 * idet


    rx0 = np.zeros(13); ry0 = np.zeros(13); rxp0 = np.zeros(13); ryp0 = np.zeros(13)
    for k in range(9):
        bx = _DISC9_U[k, 0] * rap - refx
        by = _DISC9_U[k, 1] * rap - refy
        rxp0[k] = i00 * bx + i01 * by
        ryp0[k] = i10 * bx + i11 * by

    s_pts_x = np.array([sig_s, -sig_s, 0.0, 0.0])
    s_pts_y = np.array([0.0, 0.0, sig_s, -sig_s])
    for m in range(4):
        sx = s_pts_x[m]
        sy = s_pts_y[m]
        bx = -refx - (m00 * sx + m01 * sy)
        by = -refy - (m10 * sx + m11 * sy)
        rx0[9 + m] = sx
        ry0[9 + m] = sy
        rxp0[9 + m] = i00 * bx + i01 * by
        ryp0[9 + m] = i10 * bx + i11 * by

    if de_proj > 0.0:


        bx2 = np.empty(26); by2 = np.empty(26); bxp2 = np.empty(26); byp2 = np.empty(26)
        bdE2 = np.empty(26)
        for k in range(13):
            bx2[k] = rx0[k]; by2[k] = ry0[k]; bxp2[k] = rxp0[k]; byp2[k] = ryp0[k]; bdE2[k] = +de_proj
            bx2[13 + k] = rx0[k]; by2[13 + k] = ry0[k]; bxp2[13 + k] = rxp0[k]; byp2[13 + k] = ryp0[k]; bdE2[13 + k] = -de_proj
        _trace_bundle_rk4_dE(L, phi0, steps, D, bx2, by2, bxp2, byp2, bdE2, 0.0, Z_SPEC, ef, ld, df, hmax)


        rx = np.empty(15); ry = np.empty(15); rxp = np.empty(15); ryp = np.empty(15); rdE = np.empty(15)
        fac_dE = dE / (2.0 * de_proj)
        for k in range(13):
            rx[k] = 0.5 * (bx2[k] + bx2[13 + k]) + fac_dE * (bx2[k] - bx2[13 + k])
            ry[k] = 0.5 * (by2[k] + by2[13 + k]) + fac_dE * (by2[k] - by2[13 + k])
            rxp[k] = 0.5 * (bxp2[k] + bxp2[13 + k]) + fac_dE * (bxp2[k] - bxp2[13 + k])
            ryp[k] = 0.5 * (byp2[k] + byp2[13 + k]) + fac_dE * (byp2[k] - byp2[13 + k])
            rdE[k] = dE


        fac_s = sig_E / (2.0 * de_proj)
        rx[13] = rx[0] + fac_s * (bx2[0] - bx2[13])
        ry[13] = ry[0] + fac_s * (by2[0] - by2[13])
        rxp[13] = rxp[0] + fac_s * (bxp2[0] - bxp2[13])
        ryp[13] = ryp[0] + fac_s * (byp2[0] - byp2[13])
        rdE[13] = dE + sig_E

        rx[14] = rx[0] - fac_s * (bx2[0] - bx2[13])
        ry[14] = ry[0] - fac_s * (by2[0] - by2[13])
        rxp[14] = rxp[0] - fac_s * (bxp2[0] - bxp2[13])
        ryp[14] = ryp[0] - fac_s * (byp2[0] - byp2[13])
        rdE[14] = dE - sig_E

        _trace_bundle_rk4_dE(L, phi0, steps, D, rx, ry, rxp, ryp, rdE, Z_SPEC, Z_CAM, ef, ld, df, hmax)
    else:

        rx = np.empty(15); ry = np.empty(15); rxp = np.empty(15); ryp = np.empty(15); rdE = np.empty(15)
        for k in range(13):
            rx[k] = rx0[k]; ry[k] = ry0[k]; rxp[k] = rxp0[k]; ryp[k] = ryp0[k]; rdE[k] = dE
        rx[13] = rx0[0]; ry[13] = ry0[0]; rxp[13] = rxp0[0]; ryp[13] = ryp0[0]; rdE[13] = dE + sig_E
        rx[14] = rx0[0]; ry[14] = ry0[0]; rxp[14] = rxp0[0]; ryp[14] = ryp0[0]; rdE[14] = dE - sig_E
        _trace_bundle_rk4_dE(L, phi0, steps, D, rx, ry, rxp, ryp, rdE, 0.0, Z_CAM, ef, ld, df, hmax)


    mux = 0.0
    muy = 0.0
    for k in range(9):
        w = _DISC9_W[k]
        mux += w * rx[k]
        muy += w * ry[k]
    var_u = 0.0
    for k in range(9):
        w = _DISC9_W[k]
        dx = rx[k] - mux
        dy = ry[k] - muy
        var_u += w * (dx * dx + dy * dy)


    dmu_sx = 0.5 * (rx[9] + rx[10] + rx[11] + rx[12] - 4.0 * rx[0])
    dmu_sy = 0.5 * (ry[9] + ry[10] + ry[11] + ry[12] - 4.0 * ry[0])
    ds1x = 0.5 * (rx[9] - rx[10])
    ds1y = 0.5 * (ry[9] - ry[10])
    ds2x = 0.5 * (rx[11] - rx[12])
    ds2y = 0.5 * (ry[11] - ry[12])
    var_s = ds1x * ds1x + ds1y * ds1y + ds2x * ds2x + ds2y * ds2y


    dex = 0.5 * (rx[13] - rx[14])
    dey = 0.5 * (ry[13] - ry[14])
    var_e = dex * dex + dey * dey

    out_mom[0] = mux + dmu_sx
    out_mom[1] = muy + dmu_sy
    out_mom[2] = 0.5 * math.log(max(2.0 * (var_u + var_s + var_e), 1e-40))


@nb.njit(cache=True, parallel=True, fastmath=True)
def _gun_spot_batch_nb(Ls, Ds, z_aps, dEs, rap, sig_s, sig_E, de_proj, phi0, steps,
                       ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax):
    n = Ls.shape[0]
    out = np.empty((n, 3))
    for i in nb.prange(n):
        _gun_spot_one(Ls[i], Ds[i], z_aps[i], dEs[i], rap, sig_s, sig_E, de_proj, phi0, steps,
                      ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out[i])
    return out


def gun_spot_batch(L, D, ap_z, dE=0.0, rap=RAP_NOM, sig_s=SIG_S_NOM, sig_E=SIG_E_NOM,
                   oracle_map_dE=True, ef=0.12, ld=40.0, df=0.2, hmax=4e-3):
    Ls = np.ascontiguousarray(L, dtype=np.float64)
    Ds = np.ascontiguousarray(D, dtype=np.float64)
    if Ls.ndim == 2:
        Ls = Ls[None]
    if Ds.ndim == 2:
        Ds = Ds[None]
    n = Ls.shape[0]
    if np.ndim(ap_z) == 0:
        z_aps = np.full(n, float(ap_z), dtype=np.float64)
    else:
        z_aps = np.ascontiguousarray(ap_z, dtype=np.float64)
    if np.ndim(dE) == 0:
        dEs = np.full(n, float(dE), dtype=np.float64)
    else:
        dEs = np.ascontiguousarray(dE, dtype=np.float64)
    de_proj = DE_GL_ORACLE if oracle_map_dE else 0.0
    return _gun_spot_batch_nb(Ls, Ds, z_aps, dEs, float(rap), float(sig_s), float(sig_E),
                              float(de_proj), PHI0, STEPS,
                              _RA_CUT, _RAP_CUT, _RB_CUT, _RBP_CUT,
                              float(ef), float(ld), float(df), float(hmax))


def build_LD(params, lens_exc=None, lens_dir=None, defl_cmd=None):
    """Build single (L, D, ap_z) from parameter dict and commands."""
    params = params or {}
    lens_exc = lens_exc or {}
    lens_dir = lens_dir or {}
    defl_cmd = defl_cmd or {}
    L = np.zeros((fs.NL, 5), dtype=np.float64)
    for i, n in enumerate(fs.LENSES):
        d = fs.D["lenses"][n]
        p = params.get(n, {})
        g = 1.0 / (1.0 + d["K"] ** 2)
        hyst = p.get("hysteresis", 0.0)
        B0 = d["B0"] * lens_exc.get(n, 1.0) * p.get("gain", 1.0) * (1.0 + hyst * lens_dir.get(n, 1))
        L[i, 0] = p["z_mm"] * 1e-3 if "z_mm" in p else d["z"]
        L[i, 1] = p["half_width_mm"] * 1e-3 if "half_width_mm" in p else d["a"]
        L[i, 2] = B0 / (1.0 - g)
        L[i, 3] = g
        L[i, 4] = d["K"]
    D = np.zeros((fs.ND, 6), dtype=np.float64)
    for j, n in enumerate(fs.DEFLECTORS):
        d = fs.D["deflectors"][n]
        p = params.get(n, {})
        zc = p["z_mm"] * 1e-3 if "z_mm" in p else d["z"]
        length = d["length"]
        gain = p.get("gain_mT_per_unit", 0.1) * 1e-3
        rot = math.radians(p.get("rotation_deg", 0.0))
        xc, yc = defl_cmd.get(n, (0.0, 0.0))
        bx = gain * (xc * math.cos(rot) - yc * math.sin(rot))
        by = gain * (xc * math.sin(rot) + yc * math.cos(rot))
        D[j, 0] = zc - 0.5 * length
        D[j, 1] = zc + 0.5 * length
        D[j, 2] = 0.002
        D[j, 3] = 8.0
        D[j, 4] = bx
        D[j, 5] = by
    ap_p = params.get("c2_aperture", {})
    ap_z = ap_p["z_mm"] * 1e-3 if "z_mm" in ap_p else float(fs.D["apertures"]["c2_aperture"]["z"])
    return L, D, ap_z


def encode_LD_batch(spec, X, settings, default_lens=1.0):
    """Vectorized encoder from (spec, X, settings) -> (Ls, Ds, ap_zs, dEs) for N*S jobs (param-major)."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N, S = X.shape[0], len(settings)
    D_des = fs.D

    Ls = np.zeros((N, S, fs.NL, 5), dtype=np.float64)
    Ds = np.zeros((N, S, fs.ND, 6), dtype=np.float64)
    ap_zs = np.full((N, S), float(D_des["apertures"]["c2_aperture"]["z"]), dtype=np.float64)
    dEs = np.zeros((N, S), dtype=np.float64)

    cols = {}
    for j, (name, key, *_) in enumerate(spec):
        cols.setdefault(name, {})[key] = j

    for i, n in enumerate(fs.LENSES):
        d = D_des["lenses"][n]
        g = 1.0 / (1.0 + d["K"] ** 2)
        c = cols.get(n, {})
        Ls[:, :, i, 0] = X[:, c["z_mm"], None] * 1e-3 if "z_mm" in c else d["z"]
        Ls[:, :, i, 1] = X[:, c["half_width_mm"], None] * 1e-3 if "half_width_mm" in c else d["a"]
        gain = X[:, c["gain"], None] if "gain" in c else 1.0
        exc = np.array([st.get("lens", {}).get(n, default_lens) for st in settings], dtype=np.float64)[None, :]
        if "hysteresis" in c:
            dirs = np.array([-1.0 if n in st.get("down", ()) else 1.0 for st in settings], dtype=np.float64)[None, :]
            hyst_fac = 1.0 + X[:, c["hysteresis"], None] * dirs
        else:
            hyst_fac = 1.0
        Ls[:, :, i, 2] = d["B0"] * exc * gain * hyst_fac / (1.0 - g)
        Ls[:, :, i, 3] = g
        Ls[:, :, i, 4] = d["K"]

    for j, n in enumerate(fs.DEFLECTORS):
        d = D_des["deflectors"][n]
        c = cols.get(n, {})
        zc = X[:, c["z_mm"], None] * 1e-3 if "z_mm" in c else d["z"]
        length = d["length"]
        gain = (X[:, c["gain_mT_per_unit"], None] if "gain_mT_per_unit" in c else 0.1) * 1e-3
        rot = np.radians(X[:, c["rotation_deg"], None]) if "rotation_deg" in c else 0.0
        cr = np.cos(rot)
        sr = np.sin(rot)
        xc = np.array([st.get("deflector", {}).get(n, (0.0, 0.0))[0] for st in settings], dtype=np.float64)[None, :]
        yc = np.array([st.get("deflector", {}).get(n, (0.0, 0.0))[1] for st in settings], dtype=np.float64)[None, :]
        Ds[:, :, j, 0] = zc - 0.5 * length
        Ds[:, :, j, 1] = zc + 0.5 * length
        Ds[:, :, j, 2] = 0.002
        Ds[:, :, j, 3] = 8.0
        Ds[:, :, j, 4] = gain * (xc * cr - yc * sr)
        Ds[:, :, j, 5] = gain * (xc * sr + yc * cr)

    if "c2_aperture" in cols and "z_mm" in cols["c2_aperture"]:
        ap_zs[:, :] = X[:, cols["c2_aperture"]["z_mm"], None] * 1e-3

    for si, st in enumerate(settings):
        if "dE" in st:
            dEs[:, si] = float(st["dE"])

    return (
        np.ascontiguousarray(Ls.reshape(N * S, fs.NL, 5)),
        np.ascontiguousarray(Ds.reshape(N * S, fs.ND, 6)),
        np.ascontiguousarray(ap_zs.reshape(N * S)),
        np.ascontiguousarray(dEs.reshape(N * S)),
    )
