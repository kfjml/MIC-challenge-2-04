import math
import copy
import json
from functools import lru_cache
import sys
from pathlib import Path

import numpy as np
import numba as nb

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "analytic")]
import aberr                                     # noqa: E402
import fastpred                                  # noqa: E402
import fastsim as fs                             # noqa: E402

from pipeline.v2.instrument_profile import PROFILE

P = PROFILE.grating_period_m
BAR = PROFILE.grating_bar_fraction
D_CRYSTAL = PROFILE.crystal_d_m
SCATTER = PROFILE.crystal_scatter_fraction
MAX_ELECTRONS = PROFILE.max_electrons
H_PLANCK, M_E, Q_E, C_L = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0


def wavelength(V):
    return H_PLANCK / math.sqrt(2 * M_E * Q_E * V * (1 + Q_E * V / (2 * M_E * C_L ** 2)))


@lru_cache(maxsize=1)
def _gun_map():
    from analytic.gun_map import load
    return load()


def illumination(params, lens, deflector, ht=0.0, gun_terms=False):
    st = fs.Setting(params, lens, deflector, ht)
    out = np.empty(42); fs._run_nb(*fs.encode(st), out)
    lin = fs.decode(out)
    ap = fs.D["apertures"]["c2_aperture"]
    p = params.get("c2_aperture", {})
    z_ap = p["z_mm"] * 1e-3 if "z_mm" in p else ap["z"]
    Rap = ap["diameter"] / 2
    M_ap = aberr.Segment(st, fs.Z0, z_ap).Mab @ st.M0                   # source -> aperture
    S0S = lin["source_to_spec"]
    Ti = np.linalg.inv(M_ap[:2, 2:])                                     # source angle for an aperture point
    PU = S0S[:, 2:] @ Ti * Rap                                           # (4, 2)
    Qs = S0S[:, :2] - S0S[:, 2:] @ Ti @ M_ap[:2, :2]                     # (4, 2)
    sig_s = fs.D["source_size_fwhm"] / 2.3548
    off = lin["spec_offset"]
    C = PU @ PU.T / 4 + sig_s ** 2 * Qs @ Qs.T                           # covariance of the specimen state
    Cxx, Ctx, Ctt = C[:2, :2], C[2:, :2], C[2:, 2:]
    G = Ctx @ np.linalg.inv(Cxx)                                         # E[theta | x] = off_t + G (x - off_x)
    Ct_x = Ctt - G @ Ctx.T                                               # Cov[theta | x] (Gaussian approx.)


    seg = aberr.Segment(st, fs.Z0, fs.ZSPEC)
    kicks = [k for k in st.kicks if fs.Z0 <= k[0] < fs.ZSPEC]
    gU = np.linspace(-1.05, 1.05, 13)
    U = np.array(np.meshgrid(gU, gU)).reshape(2, -1).T
    t0 = (U * Rap) @ Ti.T                                              # source angles (s = 0)
    s_z0 = np.hstack([np.zeros((len(U), 2)), t0]) @ st.M0.T + st.s0    # states at Z0
    if gun_terms:
        calibration = _gun_map()
        u = t0 / calibration["angle_scale"]
        r2 = np.sum(u**2, axis=1)
        for power, key in ((1,"cubic"),(2,"quintic")):
            radial = np.asarray(calibration[key]).reshape(2,2)
            for pair,(a,b) in enumerate(radial):
                s_z0[:,2*pair:2*pair+2] += (r2**power)[:,None] * (u @ np.array([[a,b],[-b,a]]))
    Xs = s_z0 @ seg.Mab.T + seg.trace(s_z0, kicks, 3)
    for zk, kv in kicks:                                               # linear part of the kicks
        d = np.zeros(4); d[2:] = kv
        Xs = Xs + seg.Mab @ np.linalg.solve(seg._M_at(zk), d)
    monoU = _poly2(5)
    cfU, *_ = np.linalg.lstsq(_V(U, monoU, 1.0), Xs, rcond=None)      # U -> (x, y, x', y')
    return dict(st=st, PU=PU, Qs=Qs, sig_s=sig_s, off=off, G=G, cov_theta_x=Ct_x, lin=lin, cfU=cfU, monoU=monoU)


@nb.njit(cache=True, parallel=True)
def _invert_map(X, U, coef, mono, iters):
    J = np.empty((len(U), 2, 2))
    for k in nb.prange(len(U)):
        u, v = U[k]
        for it in range(iters + 1):
            xp = np.ones(6)
            yp = np.ones(6)
            for i in range(1, 6):
                xp[i] = xp[i-1] * u
                yp[i] = yp[i-1] * v
            x = y = a = b = c = d = 0.
            for j in range(len(coef)):
                m, n = mono[j]
                base = xp[m] * yp[n]
                du = m * xp[max(0,m-1)] * yp[n]
                dv = n * xp[m] * yp[max(0,n-1)]
                x += coef[j,0]*base
                y += coef[j,1]*base
                a += coef[j,0]*du
                b += coef[j,0]*dv
                c += coef[j,1]*du
                d += coef[j,1]*dv
            if it < iters:
                ex, ey = x-X[k,0], y-X[k,1]
                det = a*d-b*c
                u -= (d*ex-b*ey)/det
                v -= (a*ey-c*ex)/det
        U[k,0], U[k,1] = u,v
        J[k,0,0], J[k,0,1], J[k,1,0], J[k,1,1] = a,b,c,d
    return U,J


def _U_of_x(ill, X, iters=6):
    """Invert the fifth-order aperture map and evaluate its Jacobian at the solution."""
    U = (X - ill["off"][:2]) @ np.linalg.inv(ill["PU"][:2]).T
    return _invert_map(X, U, ill["cfU"], np.asarray(ill["monoU"]), iters)


def spec_density(ill, X):
    from scipy.special import erfc
    U, J = _U_of_x(ill, X)
    det = np.abs(J[:,0,0]*J[:,1,1] - J[:,0,1]*J[:,1,0])
    rho = np.hypot(*U.T)
    Qsx = ill["Qs"][:2]
    sb = ill["sig_s"] * math.sqrt(abs(np.linalg.det(Qsx)))               # source blur [m]
    sbU = sb / np.sqrt(det)                                              # in aperture units
    edge = 0.5 * erfc((rho - 1.0) / (math.sqrt(2) * np.maximum(sbU, 1e-12)))
    return edge / (math.pi * det)


def open_fraction(X, h):
    """Exact open fraction of the grating in the square cell of side h centred at X (per axis, product)."""
    def f1(x):
        a, b = x / P - 0.5 * h / P, x / P + 0.5 * h / P              # cell in units of the period
        def F(t):                                                     # integral of the open indicator up to t
            n = np.floor(t); r = t - n
            return n * (1 - BAR) + np.clip(r - BAR, 0, None)
        return (F(b) - F(a)) / (b - a)
    return f1(X[:, 0]) * f1(X[:, 1])


def _poly2(deg):
    return [(i, j) for i in range(deg + 1) for j in range(deg + 1 - i)]


def _V(X, mono, s):
    q = X / s
    return np.stack([q[:, 0] ** i * q[:, 1] ** j for i, j in mono], 1)


def camera_maps(params, lens, deflector, ill, R, n=15, deg=7):
    th = wavelength(PROFILE.ht_kv * 1e3 + ill["st"].dE) / D_CRYSTAL
    g = np.linspace(-1, 1, n)
    Xg = np.array(np.meshgrid(g, g)).reshape(2, -1).T * R + ill["off"][:2]
    Ug, _ = _U_of_x(ill, Xg)
    tb = _V(Ug, ill["monoU"], 1.0) @ ill["cfU"][:, 2:]
    kicks = [np.zeros(2), np.array([th, 0]), np.array([-th, 0]), np.array([0, th]), np.array([0, -th])]
    mono = _poly2(deg)
    basis = _V(Xg - ill["off"][:2], mono, R)
    eps = 1e-5
    mid = np.argmin(np.linalg.norm(Xg-ill["off"][:2], axis=1))
    centre_rays = np.column_stack((np.repeat(Xg[mid:mid+1],3,axis=0),
                                   tb[mid] + np.array([[0,0],[eps,0],[0,eps]])))

    rays = np.vstack([np.column_stack((Xg,tb+k)) for k in kicks]+[centre_rays])
    groups = [rays[i:i+32] for i in range(0,len(rays),32)]
    projected = np.concatenate(fastpred.predict_jobs(
        [(params,lens,deflector,ill["st"].dE,group) for group in groups]))
    beams = projected[:-3].reshape(5,len(Xg),2).transpose(1,0,2)
    fits = np.linalg.lstsq(basis,beams.reshape(len(Xg),10),rcond=None)[0]
    maps = list(fits.reshape(len(mono),5,2).transpose(1,0,2))
    traced = projected[-3:]
    dth = ((traced[1:]-traced[0])/eps).T
    return dict(maps=maps, mono=mono, R=R, centre=ill["off"][:2], dc_dtheta=dth)


def expected_image(params, setting, shape, px, electrons, base_lens=None, h=None, ht=0.0, gun_terms=False):
    """lambda (expected counts per pixel) on the full camera array (shape), plus helper info."""
    encoded = json.dumps([params, setting, base_lens or {}], sort_keys=True,
                         default=lambda value: np.asarray(value).tolist())
    lam, info = _unit_image(encoded, tuple(shape), float(px), h, float(ht), gun_terms)
    return lam * electrons, copy.deepcopy(info)


@lru_cache(maxsize=2)
def _unit_image(encoded, shape, px, h, ht, gun_terms):
    """Reuse an identical optical state and detector grid across exposures."""
    params, setting, base_lens = json.loads(encoded)
    from scipy.ndimage import gaussian_filter
    base_lens = base_lens or {}
    lens = {**base_lens, **setting.get("lens", {})}
    defl = setting.get("deflector", {})
    ill = illumination(params, lens, defl, ht, gun_terms)
    PUx = ill["PU"][:2]
    R = math.sqrt(np.max(np.linalg.eigvalsh(PUx @ PUx.T))) * 1.08 + 3 * ill["sig_s"] * np.abs(ill["Qs"][:2]).max()
    cm = camera_maps(params, lens, defl, ill, R)

    h = h or P / 100
    g = np.arange(-R, R + h / 2, h)
    X = np.array(np.meshgrid(g, g)).reshape(2, -1).T + ill["off"][:2]
    w = spec_density(ill, X) * open_fraction(X, h) * h * h
    keep = w > 1e-6 * w.max()
    X, w = X[keep], w[keep]
    V = _V(X - cm["centre"], cm["mono"], cm["R"])
    npx = shape[0]; half = npx * px / 2
    lam = np.zeros(shape)
    for b, cf in enumerate(cm["maps"]):
        c = V @ cf
        ii = np.floor((c[:, 0] + half) / px)
        jj = np.floor((half - c[:, 1]) / px)
        wb = w * ((1 - SCATTER) if b == 0 else SCATTER / 4)
        ok = (ii >= 0) & (ii < npx) & (jj >= 0) & (jj < npx)
        np.add.at(lam, (jj[ok].astype(np.intp), ii[ok].astype(np.intp)), wb[ok])

    Cb = cm["dc_dtheta"] @ ill["cov_theta_x"] @ cm["dc_dtheta"].T / px ** 2
    sb = math.sqrt(max(np.trace(Cb) / 2, 0.0))
    rows = np.flatnonzero(lam.any(1)); cols = np.flatnonzero(lam.any(0))
    if sb > 0.05 and len(rows):
        m = int(4 * sb + 3)
        r0, r1 = max(rows[0] - m, 0), min(rows[-1] + m + 1, npx); c0, c1 = max(cols[0] - m, 0), min(cols[-1] + m + 1, npx)
        lam[r0:r1, c0:c1] = gaussian_filter(lam[r0:r1, c0:c1], sb)
    return lam, dict(blur_px=sb, ill=ill, maps=cm)


def loglik(img, lam, electrons, floor=1e-3):
    """Log-likelihood of the counts (w x Poisson approximation of the oracle's noise)."""
    w = max(electrons / MAX_ELECTRONS, 1.0)
    k = img / w; l = np.maximum(lam, floor) / w
    return float(np.sum(k * np.log(l) - l))


def robust_loglik(img, lam, electrons, fractional_error, dof=5):
    """Student-t pixel likelihood with shot noise and fractional forward-model error."""
    if fractional_error < 0 or dof <= 2:
        raise ValueError("need nonnegative fractional error and more than two degrees of freedom")
    w = max(electrons / MAX_ELECTRONS, 1.0)
    var = np.maximum(1., (1+w)*lam + (fractional_error*lam)**2)
    scale2 = var * ((dof-2)/dof)
    return float(-0.5*np.sum(np.log(scale2) + (dof+1)*np.log1p((img-lam)**2/(dof*scale2))))
