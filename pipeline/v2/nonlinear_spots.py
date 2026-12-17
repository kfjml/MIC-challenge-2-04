from __future__ import annotations

import math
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

import fastsim as fs  # noqa: E402
from pipeline.v2 import exact_upstream as eu  # noqa: E402

from pipeline.v2.instrument_profile import PROFILE

H_PL = 6.62607015e-34
CRYSTAL_D_M = PROFILE.crystal_d_m


_RHO5 = math.sqrt(2.0 / 3.0)
_DISC5_U = np.array([
    [0.0, 0.0],
    [_RHO5, 0.0],
    [0.0, _RHO5],
    [-_RHO5, 0.0],
    [0.0, -_RHO5],
], dtype=np.float64)
_DISC5_W = np.array([0.25, 0.1875, 0.1875, 0.1875, 0.1875], dtype=np.float64)

_DISC_NODES, _DISC_WEIGHTS = np.polynomial.legendre.leggauss(12)


@nb.njit(cache=True, fastmath=True, inline="always")
def bragg_angle(dE=0.0):
    """Exact relativistic Au {200} Bragg angle theta_B = lambda(300 kV + dE) / d_{200} [rad]."""
    phi = eu.PHI_FINAL + dE
    ph = phi * (1.0 + eu.EPS * phi)
    lam = H_PL / math.sqrt(2.0 * eu.M_E * eu.Q_E * ph)
    return lam / CRYSTAL_D_M


@nb.njit(cache=True, fastmath=True, inline="always")
def _next_mag_step(z, z_end, L, D, ld, df, hmax):
    """Step size or 1-step drift jump for pure-magnetic region z >= Z_CONST."""
    h = hmax
    active = False
    z_next = z_end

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
def _eval_mag_accels(K, x, y, xp, yp, cm0, B0, B1, B2, B3, by_d, bx_d, ax, ay):
    """Pure magnetic relativistic off-axis (x'', y'') for K rays at constant potential."""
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
        rho = math.sqrt(1.0 + vx * vx + vy * vy)
        cm = cm0 * rho
        ax[k] = cm * ((1.0 + vx * vx) * By - vy * Bz - vx * vy * Bx)
        ay[k] = cm * (-(1.0 + vy * vy) * Bx + vx * Bz + vx * vy * By)


@nb.njit(cache=True, fastmath=True)
def _trace_mag_bundle(L, D, x, y, xp, yp, z_start, z_end, cm0, ld, df, hmax):
    """Integrate K rays in-place through pure magnetic lenses & tanh dipoles (z >= Z_CONST)."""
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
        is_drift, h = _next_mag_step(z, z_end, L, D, ld, df, hmax)
        if is_drift:
            for k in range(K):
                x[k] += xp[k] * h
                y[k] += yp[k] * h
            z += h
            continue

        hh = 0.5 * h
        B0, B1, B2, B3 = eu._axial_B_full(z, L)
        by_d, bx_d = eu._dipole_B(z, D)
        _eval_mag_accels(K, x, y, xp, yp, cm0, B0, B1, B2, B3, by_d, bx_d, a1x, a1y)

        zh = z + hh
        B0, B1, B2, B3 = eu._axial_B_full(zh, L)
        by_d, bx_d = eu._dipole_B(zh, D)
        for k in range(K):
            x2[k] = x[k] + hh * xp[k]
            y2[k] = y[k] + hh * yp[k]
            xp2[k] = xp[k] + hh * a1x[k]
            yp2[k] = yp[k] + hh * a1y[k]
        _eval_mag_accels(K, x2, y2, xp2, yp2, cm0, B0, B1, B2, B3, by_d, bx_d, a2x, a2y)

        for k in range(K):
            x3[k] = x[k] + hh * xp2[k]
            y3[k] = y[k] + hh * yp2[k]
            xp3[k] = xp[k] + hh * a2x[k]
            yp3[k] = yp[k] + hh * a2y[k]
        _eval_mag_accels(K, x3, y3, xp3, yp3, cm0, B0, B1, B2, B3, by_d, bx_d, a3x, a3y)

        ze = z + h
        B0, B1, B2, B3 = eu._axial_B_full(ze, L)
        by_d, bx_d = eu._dipole_B(ze, D)
        for k in range(K):
            x4[k] = x[k] + h * xp3[k]
            y4[k] = y[k] + h * yp3[k]
            xp4[k] = xp[k] + h * a3x[k]
            yp4[k] = yp[k] + h * a3y[k]
        _eval_mag_accels(K, x4, y4, xp4, yp4, cm0, B0, B1, B2, B3, by_d, bx_d, a4x, a4y)

        h6 = h / 6.0
        for k in range(K):
            x[k] += h6 * (xp[k] + 2.0 * xp2[k] + 2.0 * xp3[k] + xp4[k])
            y[k] += h6 * (yp[k] + 2.0 * yp2[k] + 2.0 * yp3[k] + yp4[k])
            xp[k] += h6 * (a1x[k] + 2.0 * a2x[k] + 2.0 * a3x[k] + a4x[k])
            yp[k] += h6 * (a1y[k] + 2.0 * a2y[k] + 2.0 * a3y[k] + a4y[k])
        z = ze


# Electrostatic step parameters follow _axial_U in EDMORE/vendor/emtwin/emtwin/RaySim.py (Apache-2.0).
@nb.njit(cache=True, fastmath=True)
def _paraxial_source_to_zconst_and_ap(L, z_ap, cm0, phi0, steps,
                                      ra_cut, rap_cut, rb_cut, rbp_cut):


    ra = ra_cut; rap = rap_cut
    rb = rb_cut; rbp = rbp_cut
    chi = 0.0
    z = eu.Z_CUT
    while z < eu.Z_CONST - 1e-15:
        h = 4e-3
        for k in range(steps.shape[0]):
            d = steps[k, 1]
            u = (z - steps[k, 0]) / d
            if abs(u) < steps[k, 3] + 0.5:
                hi = 0.12 * d * (1.0 + 0.05 * u * u)
                if hi < h:
                    h = hi
        for i in range(L.shape[0]):
            if L[i, 2] == 0.0:
                continue
            zeta = (z - L[i, 0]) / L[i, 1]
            if abs(zeta) < L[i, 4] + 0.5:
                hi = L[i, 1] * (1.0 + zeta * zeta) / 32.0
                if hi < h:
                    h = hi
        if h < 1e-6:
            h = 1e-6
        if z + h > eu.Z_CONST:
            h = eu.Z_CONST - z


        U0, U1, U2 = eu._axial_U_par(z, phi0, steps)
        B = eu._axial_B(z, L)
        ph = U0 * (1.0 + eu.EPS * U0); gs = 1.0 + 2.0 * eu.EPS * U0
        cd1 = -gs * U1 / (2.0 * ph); cf1 = -(gs * U2 / (4.0 * ph) + eu.ETA * eu.ETA * B * B / (4.0 * ph))
        cp1 = 0.5 * eu.ETA * B / math.sqrt(ph)
        k1a = rap; k1ap = cd1 * rap + cf1 * ra
        k1b = rbp; k1bp = cd1 * rbp + cf1 * rb


        zh = z + 0.5 * h
        U0, U1, U2 = eu._axial_U_par(zh, phi0, steps)
        B = eu._axial_B(zh, L)
        ph = U0 * (1.0 + eu.EPS * U0); gs = 1.0 + 2.0 * eu.EPS * U0
        cd2 = -gs * U1 / (2.0 * ph); cf2 = -(gs * U2 / (4.0 * ph) + eu.ETA * eu.ETA * B * B / (4.0 * ph))
        cp2 = 0.5 * eu.ETA * B / math.sqrt(ph)
        ra2 = ra + 0.5 * h * k1a; rap2 = rap + 0.5 * h * k1ap
        rb2 = rb + 0.5 * h * k1b; rbp2 = rbp + 0.5 * h * k1bp
        k2a = rap2; k2ap = cd2 * rap2 + cf2 * ra2
        k2b = rbp2; k2bp = cd2 * rbp2 + cf2 * rb2

        ra3 = ra + 0.5 * h * k2a; rap3 = rap + 0.5 * h * k2ap
        rb3 = rb + 0.5 * h * k2b; rbp3 = rbp + 0.5 * h * k2bp
        k3a = rap3; k3ap = cd2 * rap3 + cf2 * ra3
        k3b = rbp3; k3bp = cd2 * rbp3 + cf2 * rb3


        ze = z + h
        U0, U1, U2 = eu._axial_U_par(ze, phi0, steps)
        B = eu._axial_B(ze, L)
        ph = U0 * (1.0 + eu.EPS * U0); gs = 1.0 + 2.0 * eu.EPS * U0
        cd4 = -gs * U1 / (2.0 * ph); cf4 = -(gs * U2 / (4.0 * ph) + eu.ETA * eu.ETA * B * B / (4.0 * ph))
        cp4 = 0.5 * eu.ETA * B / math.sqrt(ph)
        ra4 = ra + h * k3a; rap4 = rap + h * k3ap
        rb4 = rb + h * k3b; rbp4 = rbp + h * k3bp
        k4a = rap4; k4ap = cd4 * rap4 + cf4 * ra4
        k4b = rbp4; k4bp = cd4 * rbp4 + cf4 * rb4

        h6 = h / 6.0
        ra += h6 * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)
        rap += h6 * (k1ap + 2.0 * k2ap + 2.0 * k3ap + k4ap)
        rb += h6 * (k1b + 2.0 * k2b + 2.0 * k3b + k4b)
        rbp += h6 * (k1bp + 2.0 * k2bp + 2.0 * k3bp + k4bp)
        chi += h6 * (cp1 + 4.0 * cp2 + cp4)
        z = ze


    k_c = 0.5 * cm0 * eu._axial_B(eu.Z_CONST, L)
    cs_c = math.cos(chi); sn_c = math.sin(chi)
    M0c = np.zeros((4, 4))


    M0c[0, 0] = cs_c * ra;  M0c[1, 0] = sn_c * ra
    M0c[2, 0] = cs_c * rap - sn_c * (k_c * ra); M0c[3, 0] = sn_c * rap + cs_c * (k_c * ra)

    M0c[0, 1] = -sn_c * ra; M0c[1, 1] = cs_c * ra
    M0c[2, 1] = cs_c * (-k_c * ra) - sn_c * rap; M0c[3, 1] = sn_c * (-k_c * ra) + cs_c * rap

    M0c[0, 2] = cs_c * rb;  M0c[1, 2] = sn_c * rb
    M0c[2, 2] = cs_c * rbp - sn_c * (k_c * rb); M0c[3, 2] = sn_c * rbp + cs_c * (k_c * rb)

    M0c[0, 3] = -sn_c * rb; M0c[1, 3] = cs_c * rb
    M0c[2, 3] = cs_c * (-k_c * rb) - sn_c * rbp; M0c[3, 3] = sn_c * (-k_c * rb) + cs_c * rbp


    c2 = 0.25 * cm0 * cm0
    c1 = 0.5 - math.sqrt(3.0) / 6.0
    cc2 = 0.5 + math.sqrt(3.0) / 6.0
    s3 = math.sqrt(3.0) / 12.0
    ra_a = ra; rap_a = rap
    rb_a = rb; rbp_a = rbp
    z = eu.Z_CONST
    while z < z_ap - 1e-15:
        h = fs._step_len(z, L, c2, 1e-6, 2e-3, 0.04)
        if z + h > z_ap:
            h = z_ap - z
        b1 = eu._axial_B(z + c1 * h, L)
        b2 = eu._axial_B(z + cc2 * h, L)
        q1 = c2 * b1 * b1
        q2 = c2 * b2 * b2
        e11, e12, e21, e22 = fs._expm2(s3 * h * h * (q2 - q1), h, -0.5 * h * (q1 + q2))
        nra = e11 * ra_a + e12 * rap_a; nrap = e21 * ra_a + e22 * rap_a
        nrb = e11 * rb_a + e12 * rbp_a; nrbp = e21 * rb_a + e22 * rbp_a
        ra_a, rap_a, rb_a, rbp_a = nra, nrap, nrb, nrbp
        z += h
    chi_ap = chi + fs._chi_nb(L, cm0, eu.Z_CONST, z_ap)
    cs_a = math.cos(chi_ap); sn_a = math.sin(chi_ap)


    return M0c, ra_a, rb_a, cs_a, sn_a


@nb.njit(cache=True, fastmath=True)
def _spot_moments_one(L, D, z_ap, dE, rap, sig_s, sig_E, de_proj, phi0, steps,
                      ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax,
                      out_mom):

    if D[0, 4] != 0.0 or D[0, 5] != 0.0:
        eu._gun_spot_one(L, D, z_ap, dE, rap, sig_s, sig_E, de_proj, phi0, steps,
                         ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out_mom)
        return

    phi = eu.PHI_FINAL + dE
    cm0 = eu.ETA / math.sqrt(phi * (1.0 + eu.EPS * phi))


    M0c, ra_a, rb_a, cs_a, sn_a = _paraxial_source_to_zconst_and_ap(
        L, z_ap, eu.CM_NOM, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
    )


    if abs(dE) > 1e-6:
        eu._gun_spot_one(L, D, z_ap, dE, rap, sig_s, sig_E, de_proj, phi0, steps,
                         ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out_mom)
        return


    inv_rb = 1.0 / rb_a
    rat = ra_a * inv_rb

    rx = np.empty(13); ry = np.empty(13); rxp = np.empty(13); ryp = np.empty(13)
    for k in range(9):
        ux = eu._DISC9_U[k, 0] * rap
        uy = eu._DISC9_U[k, 1] * rap
        tx = inv_rb * (cs_a * ux + sn_a * uy)
        ty = inv_rb * (-sn_a * ux + cs_a * uy)
        rx[k] = M0c[0, 2] * tx + M0c[0, 3] * ty
        ry[k] = M0c[1, 2] * tx + M0c[1, 3] * ty
        rxp[k] = M0c[2, 2] * tx + M0c[2, 3] * ty
        ryp[k] = M0c[3, 2] * tx + M0c[3, 3] * ty

    s_pts_x = np.array([sig_s, -sig_s, 0.0, 0.0])
    s_pts_y = np.array([0.0, 0.0, sig_s, -sig_s])
    for m in range(4):
        sx = s_pts_x[m]
        sy = s_pts_y[m]
        tx = -rat * sx
        ty = -rat * sy
        rx[9 + m] = M0c[0, 0] * sx + M0c[0, 1] * sy + M0c[0, 2] * tx + M0c[0, 3] * ty
        ry[9 + m] = M0c[1, 0] * sx + M0c[1, 1] * sy + M0c[1, 2] * tx + M0c[1, 3] * ty
        rxp[9 + m] = M0c[2, 0] * sx + M0c[2, 1] * sy + M0c[2, 2] * tx + M0c[2, 3] * ty
        ryp[9 + m] = M0c[3, 0] * sx + M0c[3, 1] * sy + M0c[3, 2] * tx + M0c[3, 3] * ty

    _trace_mag_bundle(L, D, rx, ry, rxp, ryp, eu.Z_CONST, eu.Z_CAM, cm0, ld, df, hmax)

    mux = 0.0
    muy = 0.0
    for k in range(9):
        w = eu._DISC9_W[k]
        mux += w * rx[k]
        muy += w * ry[k]
    var_u = 0.0
    for k in range(9):
        w = eu._DISC9_W[k]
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

    out_mom[0] = mux + dmu_sx
    out_mom[1] = muy + dmu_sy
    out_mom[2] = 0.5 * math.log(max(2.0 * (var_u + var_s), 1e-40))


@nb.njit(cache=True, parallel=True, fastmath=True)
def _spot_moments_batch_nb(Ls, Ds, z_aps, dEs, rap, sig_s, sig_E, de_proj, phi0, steps,
                           ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax):
    n = Ls.shape[0]
    out = np.empty((n, 3))
    for i in nb.prange(n):
        _spot_moments_one(Ls[i], Ds[i], z_aps[i], dEs[i], rap, sig_s, sig_E, de_proj, phi0, steps,
                          ra_cut, rap_cut, rb_cut, rbp_cut, ef, ld, df, hmax, out[i])
    return out


@nb.njit(cache=True)
def clipped_spot_moments(beam, half):
    """First and second moments of a uniform circular spot inside a square detector [-half, half]^2."""
    out = beam.copy()
    for i in range(len(beam)):
        x, y, log_r = beam[i]
        radius = math.exp(log_r)
        if max(abs(x), abs(y)) + radius <= half:
            continue
        left = max(-1.0, (-half - x) / radius)
        right = min(1.0, (half - x) / radius)
        if left >= right:
            continue
        bottom = (-half - y) / radius
        top = (half - y) / radius
        breaks = [math.asin(left), math.asin(right)]
        for edge in (bottom, top):
            if abs(edge) < 1.0:
                cross = math.sqrt(1.0 - edge * edge)
                for u in (-cross, cross):
                    if left < u < right:
                        breaks.append(math.asin(u))
        breaks.sort()
        mass = mx = my = second = 0.0
        for j in range(len(breaks) - 1):
            mid = 0.5 * (breaks[j + 1] + breaks[j])
            span = 0.5 * (breaks[j + 1] - breaks[j])
            for k in range(len(_DISC_NODES)):
                angle = mid + span * _DISC_NODES[k]
                u = math.sin(angle)
                chord = math.cos(angle)
                lo = max(-chord, bottom)
                hi = min(chord, top)
                if hi <= lo:
                    continue
                w = span * _DISC_WEIGHTS[k] * chord * (hi - lo)
                mass += w
                mx += w * u
                my += w * 0.5 * (lo + hi)
                second += w * (u * u + (hi * hi + hi * lo + lo * lo) / 3.0)
        if mass > 1e-12:
            mx /= mass
            my /= mass
            out[i, 0] += radius * mx
            out[i, 1] += radius * my
            out[i, 2] += 0.5 * math.log(max(1e-15, 2.0 * (second / mass - mx * mx - my * my)))
    return out


@nb.njit(cache=True)
def pixel_moments(beam, px):
    """Centroid and moment radius after binning a circular spot onto square pixels of width px."""
    out = beam.copy()
    for i in range(len(beam)):
        radius = math.exp(beam[i, 2]) / px
        if radius > 8.0:
            out[i, 2] += 0.5 * math.log1p(1.0 / (3.0 * radius * radius))
            continue
        variance = 0.0
        for axis in range(2):
            centre = beam[i, axis] / px
            previous = 0.0
            mean = 0.0
            second = 0.0
            lo_k = int(math.floor(centre - radius))
            hi_k = int(math.ceil(centre + radius))
            for k in range(lo_k, hi_k):
                u = max(-1.0, min(1.0, (k + 1.0 - centre) / radius))
                cdf = 0.5 + (math.asin(u) + u * math.sqrt(max(0.0, 1.0 - u * u))) / math.pi
                mass = cdf - previous
                delta = k + 0.5 - centre
                mean += mass * delta
                second += mass * delta * delta
                previous = cdf
            variance += max(second - mean * mean, 0.0)
            out[i, axis] = (centre + mean) * px
        out[i, 2] = math.log(px * math.sqrt(max(2.0 * variance, 1e-20)))
    return out


def spot_moments_batch(L, D, ap_z, dE=0.0, px=None, half=None,
                       rap=eu.RAP_NOM, sig_s=eu.SIG_S_NOM, sig_E=eu.SIG_E_NOM,
                       oracle_map_dE=True, ef=0.12, ld=48.0, df=0.2, hmax=4e-3):
    Ls = np.ascontiguousarray(L, dtype=np.float64)
    Ds = np.ascontiguousarray(D, dtype=np.float64)
    if Ls.ndim == 2:
        Ls = Ls[None]
    if Ds.ndim == 2:
        Ds = Ds[None]
    n = Ls.shape[0]
    z_aps = np.full(n, float(ap_z), dtype=np.float64) if np.ndim(ap_z) == 0 else np.ascontiguousarray(ap_z, dtype=np.float64)
    dEs = np.full(n, float(dE), dtype=np.float64) if np.ndim(dE) == 0 else np.ascontiguousarray(dE, dtype=np.float64)
    de_proj = eu.DE_GL_ORACLE if oracle_map_dE else 0.0

    out = _spot_moments_batch_nb(
        Ls, Ds, z_aps, dEs, float(rap), float(sig_s), float(sig_E), float(de_proj),
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ef), float(ld), float(df), float(hmax),
    )

    if half is not None:
        if np.ndim(half) == 0:
            out = clipped_spot_moments(out, float(half))
        else:
            halfs = np.asarray(half, dtype=np.float64)
            for i in range(n):
                out[i:i + 1] = clipped_spot_moments(out[i:i + 1], float(halfs[i]))
    if px is not None:
        if np.ndim(px) == 0:
            out = pixel_moments(out, float(px))
        else:
            pxs = np.asarray(px, dtype=np.float64)
            for i in range(n):
                out[i:i + 1] = pixel_moments(out[i:i + 1], float(pxs[i]))
    return out


@nb.njit(cache=True, fastmath=True)
def _bragg_one(L, D, z_ap, dE, rap, finite_cone, phi0, steps,
               ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax,
               out_lobes, out_arm):
    phi = eu.PHI_FINAL + dE
    cm0 = eu.ETA / math.sqrt(phi * (1.0 + eu.EPS * phi))
    th = bragg_angle(dE)


    has_up_defl = False
    for j in range(D.shape[0]):
        if (D[j, 4] != 0.0 or D[j, 5] != 0.0) and D[j, 0] < eu.Z_SPEC:
            has_up_defl = True
            break

    if not finite_cone and not has_up_defl:


        has_dn_defl = False
        for j in range(D.shape[0]):
            if (D[j, 4] != 0.0 or D[j, 5] != 0.0) and D[j, 1] > eu.Z_SPEC - 0.05:
                has_dn_defl = True
                break
        if not has_dn_defl:
            rx = np.zeros(1); ry = np.zeros(1)
            rxp = np.array([th]); ryp = np.zeros(1)
            _trace_mag_bundle(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
            ax0 = rx[0]; ay0 = ry[0]
            out_lobes[0, 0] = 0.0; out_lobes[0, 1] = 0.0
            out_lobes[1, 0] = ax0; out_lobes[1, 1] = ay0
            out_lobes[2, 0] = -ax0; out_lobes[2, 1] = -ay0
            out_lobes[3, 0] = -ay0; out_lobes[3, 1] = ax0
            out_lobes[4, 0] = ay0; out_lobes[4, 1] = -ax0
            ang = math.atan2(ay0, ax0)

            ang4 = math.atan2(math.sin(4.0 * ang), math.cos(4.0 * ang)) * 0.25
            Lmag = math.hypot(ax0, ay0)
            out_arm[0] = Lmag * math.cos(ang4)
            out_arm[1] = Lmag * math.sin(ang4)
            return


        rx = np.zeros(5); ry = np.zeros(5)
        rxp = np.array([0.0, th, -th, 0.0, 0.0])
        ryp = np.array([0.0, 0.0, 0.0, th, -th])
        _trace_mag_bundle(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)
        for k in range(5):
            out_lobes[k, 0] = rx[k]
            out_lobes[k, 1] = ry[k]
    else:


        Ku = 5 if finite_cone else 1
        M0c, ra_a, rb_a, cs_a, sn_a = _paraxial_source_to_zconst_and_ap(
            L, z_ap, eu.CM_NOM, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut
        )
        inv_rb = 1.0 / rb_a
        sx = np.empty(Ku); sy = np.empty(Ku); sxp = np.empty(Ku); syp = np.empty(Ku)
        for u in range(Ku):
            ux = _DISC5_U[u, 0] * rap if finite_cone else 0.0
            uy = _DISC5_U[u, 1] * rap if finite_cone else 0.0
            tx = inv_rb * (cs_a * ux + sn_a * uy)
            ty = inv_rb * (-sn_a * ux + cs_a * uy)
            sx[u] = M0c[0, 2] * tx + M0c[0, 3] * ty
            sy[u] = M0c[1, 2] * tx + M0c[1, 3] * ty
            sxp[u] = M0c[2, 2] * tx + M0c[2, 3] * ty
            syp[u] = M0c[3, 2] * tx + M0c[3, 3] * ty

        _trace_mag_bundle(L, D, sx, sy, sxp, syp, eu.Z_CONST, eu.Z_SPEC, cm0, ld, df, hmax)


        Ktot = 5 * Ku
        bx = np.empty(Ktot); by = np.empty(Ktot); bxp = np.empty(Ktot); byp = np.empty(Ktot)
        kdx = np.array([0.0, th, -th, 0.0, 0.0])
        kdy = np.array([0.0, 0.0, 0.0, th, -th])
        for o in range(5):
            for u in range(Ku):
                idx = o * Ku + u
                bx[idx] = sx[u]
                by[idx] = sy[u]
                bxp[idx] = sxp[u] + kdx[o]
                byp[idx] = syp[u] + kdy[o]

        _trace_mag_bundle(L, D, bx, by, bxp, byp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)

        for o in range(5):
            cx = 0.0
            cy = 0.0
            for u in range(Ku):
                w = _DISC5_W[u] if finite_cone else 1.0
                idx = o * Ku + u
                cx += w * bx[idx]
                cy += w * by[idx]
            out_lobes[o, 0] = cx
            out_lobes[o, 1] = cy


    Lsum = 0.0
    pr = 0.0
    pi = 0.0
    for o in range(1, 5):
        ax = out_lobes[o, 0] - out_lobes[0, 0]
        ay = out_lobes[o, 1] - out_lobes[0, 1]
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
def _bragg_batch_nb(Ls, Ds, z_aps, dEs, rap, finite_cone, phi0, steps,
                    ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax):
    n = Ls.shape[0]
    lobes = np.empty((n, 5, 2))
    arms = np.empty((n, 2))
    for i in nb.prange(n):
        _bragg_one(Ls[i], Ds[i], z_aps[i], dEs[i], rap, finite_cone, phi0, steps,
                   ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, lobes[i], arms[i])
    return lobes, arms


def bragg_batch(L, D=None, ap_z=None, dE=0.0, finite_cone=True, return_lobes=False,
                rap=eu.RAP_NOM, ld=48.0, df=0.2, hmax=4e-3):
    Ls = np.ascontiguousarray(L, dtype=np.float64)
    if Ls.ndim == 2:
        Ls = Ls[None]
    n = Ls.shape[0]
    if D is None:
        Ds = np.zeros((n, fs.ND, 6), dtype=np.float64)
    else:
        Ds = np.ascontiguousarray(D, dtype=np.float64)
        if Ds.ndim == 2:
            Ds = Ds[None]
    if ap_z is None:
        ap_z = float(fs.D["apertures"]["c2_aperture"]["z"])
    z_aps = np.full(n, float(ap_z), dtype=np.float64) if np.ndim(ap_z) == 0 else np.ascontiguousarray(ap_z, dtype=np.float64)
    dEs = np.full(n, float(dE), dtype=np.float64) if np.ndim(dE) == 0 else np.ascontiguousarray(dE, dtype=np.float64)

    lobes, arms = _bragg_batch_nb(
        Ls, Ds, z_aps, dEs, float(rap), bool(finite_cone), eu.PHI0, eu.STEPS,
        eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT, float(ld), float(df), float(hmax),
    )
    arm_c = arms[:, 0] + 1j * arms[:, 1]
    if return_lobes:
        return arm_c, lobes
    return arm_c


def _live_cols(spec, setting, default_lens=1.0):
    lens = setting.get("lens", {})
    defl = setting.get("deflector", {})
    return [
        j for j, (n, k, *_) in enumerate(spec)
        if n == "c2_aperture"
        or (n in fs.LENSES and lens.get(n, default_lens) != 0.0)
        or (n in fs.DEFLECTORS and any(defl.get(n, (0.0, 0.0))))
    ]


def spot_moments_from_spec(spec, X, settings, default_lens=1.0, px=None, half=None, **kw):
    """Deduplicated batch prediction of ``(cx, cy, log_r)`` [m] for ``(len(X), len(settings), 3)``."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N, S = X.shape[0], len(settings)
    L_list, D_list, ap_list, dE_list, inv_list = [], [], [], [], []
    offset = 0
    for st in settings:
        live = _live_cols(spec, st, default_lens=default_lens)
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64)
            inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, dEs = eu.encode_LD_batch(spec, X[ix], [st], default_lens=default_lens)
        L_list.append(Ls); D_list.append(Ds); ap_list.append(aps); dE_list.append(dEs)
        inv_list.append(offset + inv)
        offset += len(ix)
    raw = spot_moments_batch(
        np.concatenate(L_list, axis=0),
        np.concatenate(D_list, axis=0),
        np.concatenate(ap_list, axis=0),
        np.concatenate(dE_list, axis=0),
        **kw,
    )
    out = raw[np.stack(inv_list, axis=1)]  # (N, S, 3)
    if half is not None:
        half_arr = np.broadcast_to(np.asarray(half, dtype=np.float64), (S,))
        for si in range(S):
            if half_arr[si] > 0.0:
                out[:, si, :] = clipped_spot_moments(np.ascontiguousarray(out[:, si, :]), float(half_arr[si]))
    if px is not None:
        px_arr = np.broadcast_to(np.asarray(px, dtype=np.float64), (S,))
        for si in range(S):
            if px_arr[si] > 0.0:
                out[:, si, :] = pixel_moments(np.ascontiguousarray(out[:, si, :]), float(px_arr[si]))
    return out


def bragg_from_spec(spec, X, settings, default_lens=1.0, finite_cone=True, **kw):
    """Deduplicated batch prediction of complex Bragg arm vector [m] for ``(len(X), len(settings))``."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    N = X.shape[0]
    L_list, D_list, ap_list, dE_list, inv_list = [], [], [], [], []
    offset = 0
    for st in settings:
        live = _live_cols(spec, st, default_lens=default_lens)
        if not finite_cone:


            pass
        if live:
            _, ix, inv = np.unique(X[:, live], axis=0, return_index=True, return_inverse=True)
        else:
            ix = np.array([0], dtype=np.int64)
            inv = np.zeros(N, dtype=np.int64)
        Ls, Ds, aps, dEs = eu.encode_LD_batch(spec, X[ix], [st], default_lens=default_lens)
        L_list.append(Ls); D_list.append(Ds); ap_list.append(aps); dE_list.append(dEs)
        inv_list.append(offset + inv)
        offset += len(ix)
    raw = bragg_batch(
        np.concatenate(L_list, axis=0),
        np.concatenate(D_list, axis=0),
        np.concatenate(ap_list, axis=0),
        np.concatenate(dE_list, axis=0),
        finite_cone=finite_cone,
        **kw,
    )
    return raw[np.stack(inv_list, axis=1)]
