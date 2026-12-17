import json
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import math
import sys
import time
from pathlib import Path

import image_budget
from measurement_diagnostics import record_recovery
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"                     # untracked default output folder
sys.path[:0] = [str(HERE.parent / "analytic"), str(HERE.parent / "EDMORE" / "vendor" / "talos-twin")]
import aberr                                    # noqa: E402
import fastsim as fs                            # noqa: E402
import fastpred                                 # noqa: E402

from pipeline.v2.instrument_profile import PROFILE

P = PROFILE.grating_period_m
BAR = PROFILE.grating_bar_fraction
L1_LENSES = list(PROFILE.lenses[-4:])
L1_DEFL = list(PROFILE.deflectors[-2:])
BASE_LENS = {"c3_lens": 0.5}                    # wider, nearly parallel illumination: more grating cells


def param_spec(nominal):
    """List of (element, key, nominal value, prior sigma, finite-difference step)."""
    out = []
    for n in L1_LENSES:
        e = nominal[n]
        out += [(n, "z_mm", e["z_mm"], PROFILE.prior_sigma("z_mm", e), 0.01), (n, "half_width_mm", e["half_width_mm"],
                                                     PROFILE.prior_sigma("half_width_mm", e), 0.002),
                (n, "gain", 1.0, PROFILE.prior_sigma("gain", e), 1e-5)]
    for n in L1_DEFL:
        e = nominal[n]
        out += [(n, "z_mm", e["z_mm"], PROFILE.prior_sigma("z_mm", e), 0.01), (n, "gain_mT_per_unit", e["gain_mT_per_unit"],
                                                     PROFILE.prior_sigma("gain_mT_per_unit", e), 1e-4),
                (n, "rotation_deg", e.get("rotation_deg", 0.0), PROFILE.prior_sigma("rotation_deg", e), 0.01)]
    return out


def to_params(spec, x):
    p = {}
    for (n, k, *_), v in zip(spec, x):
        p.setdefault(n, {})[k] = float(v)
    return p


@lru_cache(maxsize=256)
def _nominal_encoding(lens_items):

    return fs.encode(fs.Setting({}, dict(lens_items), {}, 0.0))


def encode_batch(spec, X, settings):
    X = np.atleast_2d(X); N, S = len(X), len(settings)
    D = fs.D

    base = [_nominal_encoding(tuple(sorted({**BASE_LENS, **st.get("lens", {})}.items()))) for st in settings]
    L = np.repeat(np.stack([b[0] for b in base])[None], N, 0)            # (N, S, NL, 5)
    cm = base[0][2]; c2 = base[0][1]
    exc = np.array([[{**BASE_LENS, **st.get("lens", {})}.get(n, 1.0) for n in fs.LENSES] for st in settings])
    kz = np.full((N, S, fs.ND), fs.ZCAM); kv = np.zeros((N, S, fs.ND, 2)); nk = np.zeros((N, S), np.int64)
    sg = np.zeros((N, S, 4))
    lens_cols = {}
    for j, (n, k, *_) in enumerate(spec):
        lens_cols.setdefault(n, {})[k] = j
    for n, cols in lens_cols.items():
        if n in fs.LENSES:
            i = fs.LENSES.index(n); d = D["lenses"][n]
            g = 1.0 / (1.0 + d["K"] ** 2)
            if "z_mm" in cols:
                L[:, :, i, 0] = X[:, cols["z_mm"], None] * 1e-3
            if "half_width_mm" in cols:
                L[:, :, i, 1] = X[:, cols["half_width_mm"], None] * 1e-3
            if "gain" in cols:
                L[:, :, i, 2] = d["B0"] * exc[None, :, i] * X[:, cols["gain"], None] / (1 - g)
    for j, n in enumerate(fs.DEFLECTORS):
        cols = lens_cols.get(n, {})
        d = D["deflectors"][n]
        z = X[:, cols["z_mm"]] * 1e-3 if "z_mm" in cols else np.full(N, d["z"])
        gain = (X[:, cols["gain_mT_per_unit"]] if "gain_mT_per_unit" in cols else np.full(N, 0.1)) * 1e-3
        rot = np.radians(X[:, cols["rotation_deg"]]) if "rotation_deg" in cols else np.zeros(N)
        for si, st in enumerate(settings):
            x, y = st.get("deflector", {}).get(n, (0.0, 0.0))
            if not (x or y):
                continue
            b = gain[:, None] * np.c_[np.cos(rot) * x - np.sin(rot) * y, np.sin(rot) * x + np.cos(rot) * y]
            if n == "gun_deflector":
                sg[:, si] = b @ fs.GUN_RESP.T
                continue
            m = nk[:, si]
            kz[np.arange(N), si, m] = z
            kv[np.arange(N), si, m] = cm * fs.LEN_DEFL[j] * b
            nk[:, si] += 1
    f = lambda a: np.ascontiguousarray(a.reshape(N * S, *a.shape[2:]))
    return (f(L), np.full(N * S, c2), np.full(N * S, cm), np.zeros(N * S), f(kz), f(kv), f(nk), f(sg))


def predict_batch(spec, X, settings, pts_list, iters=3, adiv=40.0, kfrac=0.08):
    """Camera positions for all (parameter vector, setting) pairs: returns (N, S) list-of-arrays, flattened."""
    enc = encode_batch(spec, X, settings)
    N, S = len(np.atleast_2d(X)), len(settings)
    K = max(len(p) for p in pts_list)
    pts = np.zeros((N * S, K, pts_list[0].shape[1])); npts = np.zeros(N * S, np.int64)
    for si, pp in enumerate(pts_list):
        pts[si::S, :len(pp)] = pp; npts[si::S] = len(pp)
    outs = np.zeros((N * S, K, 2))
    fastpred.predict_batch(*enc, pts, npts, iters, adiv, kfrac, outs)
    return outs, npts


@lru_cache(maxsize=256)
def _illuminated_nodes(lens_items, parameter_items, points):
    import render
    params = {}
    for name,key,value in parameter_items:
        params.setdefault(name,{})[key] = value
    ill = render.illumination(params,dict(lens_items),{})
    xy = np.frombuffer(points, dtype=np.float64).reshape(-1,2)
    offsets = np.array([[-1,-1],[-1,1],[1,-1],[1,1]]) * P*(1-BAR)/(2*np.sqrt(3))
    nodes = (xy[:,None]+offsets).reshape(-1,2)
    from scipy.special import log_ndtr
    pupil,jac = render._U_of_x(ill,nodes)
    angles = (render._V(pupil,ill["monoU"],1.) @ ill["cfU"])[:,2:]


    det = np.abs(np.linalg.det(jac))
    blur = ill["sig_s"] * np.sqrt(abs(np.linalg.det(ill["Qs"][:2])))
    edge = (1 - np.linalg.norm(pupil,axis=1)) / np.maximum(blur/np.sqrt(det),1e-12)
    log_weight = (log_ndtr(edge) - np.log(det)).reshape(-1,4)
    weights = np.exp(log_weight-log_weight.max(axis=1,keepdims=True))
    return np.column_stack([nodes,angles]), weights/weights.sum(axis=1)[:,None]


def illuminated_cells(spec,X,settings,points,**kw):
    """L1 nonlinear specimen illumination and density-weighted bright-cell centroid."""
    X = np.atleast_2d(X)

    overlap = set()
    for n in L1_LENSES:
        cols = {k:j for j,(name,k,*_) in enumerate(spec) if name==n}
        if np.any(X[:,cols["z_mm"]] - fs.D["lenses"][n]["K"]*X[:,cols["half_width_mm"]] <= fs.ZSPEC*1000):
            overlap.add(n)
    if overlap and len(X)>1:
        return np.concatenate([illuminated_cells(spec,row,settings,points,**kw) for row in X])
    parameters = tuple((n,k,X[0,j]) for j,(n,k,*_) in enumerate(spec) if n in overlap)
    rays, weights = [], []
    for st,pts in zip(settings,points):
        lenses = {**BASE_LENS, **st.get("lens",{})}
        key = tuple(sorted((n,v) for n,v in lenses.items() if n not in L1_LENSES or n in overlap))
        r,w = _illuminated_nodes(key,parameters,np.asarray(pts,dtype=np.float64).tobytes())
        rays.append(r)
        weights.append(w)
    out,_ = predict_batch(spec,X,settings,rays,**kw)
    out = out.reshape(len(X),len(settings),-1,4,2)
    centres = np.zeros(out.shape[:3]+(2,))
    for i,w in enumerate(weights):
        centres[:,i,:len(w)] = (out[:,i,:len(w)]*w[None,:,:,None]).sum(axis=2)
    return centres.reshape(-1,centres.shape[2],2)


def illum_angle(lin, xs):
    """Mean illumination angle at specimen points xs (K, 2): the ray from the source centre (convergent beam)."""
    S0S = lin["source_to_spec"]
    t = np.linalg.solve(S0S[:2, 2:], xs.T).T
    return t @ S0S[2:, 2:].T


def predict(params, setting, xs):
    """Camera positions (K, 2) [m] of specimen points xs (K, 2) under a setting {lens, deflector}."""
    col = aberr.Column(params, {**BASE_LENS, **setting.get("lens", {})}, setting.get("deflector", {}))
    th = illum_angle(col.lin, xs)
    return col.trace(np.hstack([xs, th]))[:, :2]


def cam_to_pix(c, px, npx):
    half = npx * px / 2
    return np.c_[(c[:, 0] + half) / px - 0.5, (half - c[:, 1]) / px - 0.5]      # (col, row), pixel centres


def pix_to_cam(cr, px, npx):
    half = npx * px / 2
    return np.c_[(cr[:, 0] + 0.5) * px - half, half - (cr[:, 1] + 0.5) * px]


def _gauss(img, sigma, margin=None):
    """Gaussian filter on the bounding box of the counts only (the lit disc is small): full-size result."""
    from scipy.ndimage import gaussian_filter
    m = int(4 * sigma + 3) if margin is None else margin
    rows = np.flatnonzero(img.any(1)); cols = np.flatnonzero(img.any(0))
    out = np.zeros(img.shape)
    if len(rows) == 0:
        return out
    r0, r1 = max(rows[0] - m, 0), min(rows[-1] + m + 1, img.shape[0])
    c0, c1 = max(cols[0] - m, 0), min(cols[-1] + m + 1, img.shape[1])
    crop = img[r0:r1, c0:c1].astype(float)
    if sigma >= 32:

        from scipy.signal import fftconvolve
        radius = int(4*sigma+0.5)
        offsets = np.arange(-radius,radius+1)
        kernel = np.exp(-0.5*(offsets/sigma)**2)
        kernel /= kernel.sum()
        for axis in (0,1):
            pads = [(0,0),(0,0)]
            pads[axis] = (radius,radius)
            weights = kernel[:,None] if axis==0 else kernel[None,:]
            crop = fftconvolve(np.pad(crop,pads,mode="symmetric"),weights,
                               mode="valid",axes=axis)
        out[r0:r1,c0:c1] = crop
    else:
        out[r0:r1,c0:c1] = gaussian_filter(crop,sigma)
    return out


def measure_cells(img, px, params, setting, iters=3, nmax=3, pred_fn=None):
    npx = img.shape[0]
    idx = np.array([(i, j) for i in range(-nmax, nmax + 1) for j in range(-nmax, nmax + 1)], float)
    xs = (idx + (1 + BAR) / 2) * P

    from scipy.ndimage import gaussian_filter, map_coordinates
    pf = pred_fn or (lambda q: predict(params, setting, q))
    pred = pf(np.vstack([xs, xs + [P / 2, 0], xs + [0, P / 2]]))
    K = len(xs)
    c0, cx, cy = pred[:K], pred[K:2 * K], pred[2 * K:]
    Jloc = np.stack([(cx - c0) / (P / 2), (cy - c0) / (P / 2)], -1)                 # d cam / d spec (K, 2, 2)
    per_px = np.linalg.norm(Jloc[:, :, 0], axis=1) * P / px                          # period in pixels
    sm = _gauss(img, max(1.0, float(np.median(per_px))))
    lit = np.median(sm[sm > 0.2 * sm.max()]) if sm.max() > 0 else 0
    keep = []
    for k in range(K):
        corners = np.array([c0[k] + Jloc[k] @ (np.array(s) * 0.55 * P) for s in
                            [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]])
        pc = cam_to_pix(corners, px, npx)
        if np.any(pc < 2) or np.any(pc > npx - 3):
            continue
        v = map_coordinates(sm, [pc[:, 1], pc[:, 0]], order=1)
        if np.all(v > 0.5 * lit):
            keep.append(k)
    keep = np.array(keep, int)
    out_c, out_n = [], []
    for k in keep:
        c = c0[k].copy()
        Ji = np.linalg.inv(Jloc[k])
        for _ in range(iters):
            r = 0.75 * np.abs(Jloc[k]).sum(1).max() * P / px + 2
            pc = cam_to_pix(c[None], px, npx)[0]
            c_lo = np.maximum(np.floor(pc - r).astype(int), 0); c_hi = np.minimum(np.ceil(pc + r).astype(int), npx - 1)
            cols, rows = np.meshgrid(np.arange(c_lo[0], c_hi[0] + 1), np.arange(c_lo[1], c_hi[1] + 1))
            cam = pix_to_cam(np.c_[cols.ravel(), rows.ravel()], px, npx)
            u = (cam - c) @ Ji.T                                                     # specimen offset of each pixel
            w = img[rows.ravel(), cols.ravel()].astype(float) * np.all(np.abs(u) <= 0.5 * P, 1)
            if w.sum() <= 0:
                break
            c = (w[:, None] * cam).sum(0) / w.sum()
        out_c.append(c); out_n.append(w.sum())
    out_c, out_n = np.array(out_c).reshape(-1, 2), np.array(out_n)
    positive = out_n > 0
    full = positive.copy()
    if positive.any():
        full[positive] = out_n[positive] >= 0.93 * np.percentile(out_n[positive], 75)
    return xs[keep][full], out_c[full], out_n[full]


ROT = [np.array(m, float) for m in ([[1, 0], [0, 1]], [[0, -1], [1, 0]], [[-1, 0], [0, -1]], [[0, 1], [-1, 0]])]


def _lit(img):
    sm = _gauss(img, 8)
    bright = sm[sm > 0.2 * sm.max()]
    if not len(bright):
        raise ValueError("no illuminated pixels")
    return sm > 0.5 * np.median(bright)


def _fft_lattice(img, px, lit, pad=4):
    """Two strongest Fourier peaks of the lit area (no prior on the period): camera vectors per metre of specimen."""
    im = img.astype(float)
    rows, cols = np.nonzero(lit)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    L = lit[r0:r1, c0:c1]
    crop = im[r0:r1, c0:c1]
    crop = (crop - crop[L].mean()) * L
    crop = crop * np.hanning(crop.shape[0])[:, None] * np.hanning(crop.shape[1])[None, :]
    size = max(crop.shape)


    n = 1 << (int(min(size * pad, max(size, 2048))) - 1).bit_length()
    F = np.abs(np.fft.fftshift(np.fft.fft2(crop, s=(n, n)))) ** 2
    freq = np.arange(n) - n // 2
    kx = freq[None, :]
    for start in range(0,n,128):
        ky = freq[start:start+128,None]
        radius2 = kx**2 + ky**2
        F[start:start+128][(radius2 < (2.5*n/size)**2) | (radius2 > (0.4*n)**2)] = 0
    peaks = []
    for _ in range(2):
        j, i = np.unravel_index(np.argmax(F), F.shape)
        a, b, d = F[j - 1, i], F[j, i], F[j + 1, i]; dj = 0.5 * (a - d) / (a - 2 * b + d)
        a, d = F[j, i - 1], F[j, i + 1]; di = 0.5 * (a - d) / (a - 2 * b + d)
        k = np.array([(i + di - n // 2), -(j + dj - n // 2)]) / (n * px)
        peaks.append(k)

        slope = math.tan(math.radians(25))
        for start in range(0,n,128):
            ky = -freq[start:start+128,None]
            cross = kx*k[1] - ky*k[0]
            dot = kx*k[0] + ky*k[1]
            F[start:start+128][np.abs(cross) < slope*np.abs(dot)] = 0
    A = np.linalg.inv(np.array(peaks)) / P
    return A if np.linalg.det(A) > 0 else A @ np.diag([1.0, -1.0])


def _placement(img, px, lit, A, ng=16):
    """Sum bright-square counts by rectangle lookup on the periodic phase plane."""
    rr, cc = np.nonzero(lit)
    cam = pix_to_cam(np.c_[cc, rr], px, img.shape[0])
    q = (cam @ np.linalg.inv(A).T / P) % 1


    n = 4 * ng
    grid = np.arange(n) / n
    edges = np.unique(np.r_[0., grid, (grid + BAR) % 1, 1.])
    ij = np.searchsorted(edges, q, side="right") - 1
    m = len(edges) - 1
    ij = np.minimum(ij, m - 1)
    counts = np.bincount(ij[:, 0] * m + ij[:, 1], weights=img[rr, cc],
                         minlength=m*m).reshape(m, m)
    sums = np.pad(np.tile(counts, (2, 2)).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    lo = np.searchsorted(edges, (grid + BAR) % 1)
    hi = np.searchsorted(edges, grid) + (grid + BAR < 1) * m

    def best_of(U):
        i, j = (np.rint(U * n).astype(int) % n).T
        score = sums[hi[i], hi[j]] - sums[lo[i], hi[j]] - sums[hi[i], lo[j]] + sums[lo[i], lo[j]]
        return U[np.argmax(score)]
    g = (np.arange(ng) + 0.5) / ng
    u = best_of(np.array(np.meshgrid(g, g)).reshape(2, -1).T)
    f = (np.arange(9) - 4) / (4 * ng)
    u = best_of(u + np.array(np.meshgrid(f, f)).reshape(2, -1).T)
    return A @ (u * P)


def _blob_lattice(img, px, lit):
    from scipy.ndimage import label, center_of_mass
    sm = _gauss(img, 1.0)
    bright = sm[lit & (sm > 0.3 * sm.max())]
    if not len(bright):
        raise ValueError("no resolved bright squares")
    lv = np.median(bright)
    rr0, cc0 = np.nonzero(lit)
    r0, r1, c0, c1 = rr0.min(), rr0.max() + 1, cc0.min(), cc0.max() + 1
    sm, lit = sm[r0:r1, c0:c1], lit[r0:r1, c0:c1]
    lab, n = label((sm > 0.5 * lv) & lit)
    if n < 4:
        raise ValueError("too few bright squares")
    idx = np.arange(1, n + 1)
    area = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    good = idx[(area > 0.5 * np.median(area[area > 0.3 * area.max()])) & (area < 1.6 * area.max())]
    if len(good) < 4:
        raise ValueError("too few full bright squares")
    cm = np.array(center_of_mass(sm, lab, good)) + [r0, c0]          # (row, col) in the full image
    cam = pix_to_cam(np.c_[cm[:, 1], cm[:, 0]], px, img.shape[0])
    centre = pix_to_cam(np.array([[cc0.mean(), rr0.mean()]]), px, img.shape[0])[0]
    order = np.argsort(np.hypot(*(cam - centre).T))
    core = cam[order[:min(len(cam), 9)]]
    V = []
    for i in range(len(core)):
        d = cam - core[i]; r = np.hypot(*d.T); r[r == 0] = np.inf
        V += [d[j] for j in np.argsort(r)[:4] if np.isfinite(r[j])]
    V = np.array(V)
    L = np.hypot(*V.T); a = V[np.argmin(L)]
    L0 = np.linalg.norm(a)

    par = [v * np.sign(v @ a) for v in V if abs(np.linalg.norm(v) - L0) < 0.25 * L0 and abs(v @ a) > 0.9 * np.linalg.norm(v) * L0]
    a1 = np.mean(par, 0)
    perp = [v for v in V if abs(v @ a1) < 0.4 * np.linalg.norm(v) * np.linalg.norm(a1) and
            abs(np.linalg.norm(v) - L0) < 0.35 * L0]
    if not perp:
        raise ValueError("no second lattice vector")
    b = perp[0]
    a2 = np.mean([v * np.sign(v @ b) for v in perp], 0)
    A = np.c_[a1, a2] / P
    return A if np.linalg.det(A) > 0 else np.c_[a1, -a2] / P


def lattice_affine(img, px, t_known=None, A_guess=None, t_guess=None, use_fft=False, fft_fallback=True, lit=None):
    if lit is None:
        lit = _lit(img)
    if use_fft:
        A0 = _fft_lattice(img, px, lit)
    else:
        try:
            A0 = _blob_lattice(img, px, lit)
        except (ValueError, IndexError, np.linalg.LinAlgError) as error:
            if not fft_fallback:
                raise
            record_recovery('lattice_blob', error, fallback='fft_lattice')
            A0 = _fft_lattice(img, px, lit)
    best = None
    for R in ROT:
        A = A0 @ R
        if t_known is None and np.linalg.norm(A - A_guess) > min(np.linalg.norm(A0 @ Q - A_guess) for Q in ROT) + 1e-12:
            continue
        t = _placement(img, px, lit, A)
        target = t_known if t_known is not None else t_guess
        m = np.round(np.linalg.solve(A, target - t) / P)
        t = t + A @ (m * P)
        d = np.linalg.norm(np.linalg.solve(A, target - t)) / P
        if best is None or d < best[0]:
            best = (d, A, t)
    return best[1], best[2], best[0]


def disc_centre(img):
    rows, cols = np.nonzero(_lit(img))
    return np.array([cols.mean(), rows.mean()])


def measure(img, px, params=None, setting=None, undeflected=True, A_guess=None, t_guess=None):
    if undeflected:
        failures = []
        lit = _lit(img)
        for use_fft in (False,True):
            method = "FFT" if use_fft else "blob"
            try:
                A,t,_ = lattice_affine(img,px,t_known=np.zeros(2),use_fft=use_fft,fft_fallback=False,lit=lit)
                cells = _measure_from_lattice(img,px,A,t)
            except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
                failures.append(f"{method}: {exc}")
                continue
            error = _origin_error(cells)
            if error <= 0.17:
                return cells
            failures.append(f"{method}: {len(cells[0])} cells, origin error {error:.3g} periods")
        raise ValueError("unreliable cell indices at the known optical axis (" + ", ".join(failures) + ")")
    elif A_guess is not None:
        A, t, d = lattice_affine(img, px, A_guess=A_guess, t_guess=t_guess)
    else:
        q = np.array([[0.0, 0.0], [P, 0.0], [0.0, P]])
        pr = predict(params, setting, q)
        A, t, d = lattice_affine(img, px, A_guess=np.c_[pr[1] - pr[0], pr[2] - pr[0]] / P, t_guess=pr[0])
    return _measure_from_lattice(img, px, A, t)


def _origin_error(cells):
    """75th percentile of the centred affine residual, in periods."""
    xs, c, _ = cells
    if len(xs) < 4:
        return np.inf
    q = xs / P
    mapping, _, rank, _ = np.linalg.lstsq(q, c, rcond=None)
    if rank < 2 or np.linalg.matrix_rank(mapping) < 2:
        return np.inf
    return np.quantile(np.linalg.norm(np.linalg.solve(mapping.T, c.T).T - q, axis=1), 0.75)


def _measure_from_lattice(img, px, A, t):
    xs, c, n = measure_cells(img, px, None, None, pred_fn=lambda x: t + x @ A.T)

    if len(xs) > 8:
        X = np.c_[np.ones(len(xs)), xs / P, (xs / P) ** 2, (xs / P) ** 3, (xs[:, :1] * xs[:, 1:]) / P ** 2]
        cf, _, rank, _ = np.linalg.lstsq(X, c, rcond=None)
        if rank < X.shape[1]:
            return xs, c, n

        def pf(x):
            return np.c_[np.ones(len(x)), x / P, (x / P) ** 2, (x / P) ** 3, (x[:, :1] * x[:, 1:]) / P ** 2] @ cf
        xs, c, n = measure_cells(img, px, None, None, pred_fn=pf)
    return xs, c, n


def plan(repeats=2):
    und = [{}]
    for n in L1_LENSES:
        for f in (0.9, 0.95, 0.97, 1.03):
            und.append({"lens": {n: f}})
    dfl = []
    for n, nxt in (("image_deflector_upper", "diffraction_lens"), ("image_deflector_lower", "diffraction_lens")):
        for v in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            dfl.append({"deflector": {n: v}})
        for v in ((1, 0), (0, 1)):
            dfl.append({"deflector": {n: v}, "lens": {nxt: 0.95}})
            dfl.append({"deflector": {n: v}, "lens": {"intermediate_lens": 0.95}})
    return und * repeats, dfl * repeats


def acquire(col, setting, exposure_s=0.05, binning=2):
    col.reset()
    for n, v in {**BASE_LENS, **setting.get("lens", {})}.items():
        col.set_lens(n, v)
    for n, v in setting.get("deflector", {}).items():
        col.set_deflector(n, *v)
    col.set_specimen(True)
    s = image_budget.acquire(col, exposure_s=exposure_s, binning=binning)
    return np.asarray(s["image"]), float(s["pixel_size_m"])


def acquire_series(col, settings):
    it = iter(settings)
    current = next(it, None)
    if current is None:
        return
    with ThreadPoolExecutor(max_workers=1) as camera:
        pending = camera.submit(acquire, col, current)
        for following in it:
            image, px = pending.result()
            pending = camera.submit(acquire, col, following)
            yield current, image, px
            current = following
        image, px = pending.result()
        yield current, image, px


class Problem:
    def __init__(self, spec, cell_area=False, illumination=False):
        self.illumination = illumination
        self.cell_area = cell_area
        self.spec = spec
        self.x0 = np.array([s[2] for s in spec]); self.sig0 = np.array([s[3] for s in spec])
        self.step = np.array([s[4] for s in spec])
        self.data = []                                       # (setting, xs, cam, sigma per coordinate [m])

    def predict_cells(self, X, settings, points, **kw):
        if self.illumination:
            return illuminated_cells(self.spec,X,settings,points,**kw)
        if not self.cell_area:
            return predict_batch(self.spec, X, settings, points, **kw)[0]

        offsets = np.array([[-1,-1], [-1,1], [1,-1], [1,1]]) * (P*(1-BAR)/(2*np.sqrt(3)))
        nodes = [(row[:, None, :] + offsets).reshape(-1, 2) for row in points]
        out, _ = predict_batch(self.spec, X, settings, nodes, **kw)
        return out.reshape(len(out), -1, 4, 2).mean(axis=2)

    def _pred(self, X, **kw):
        sets = [d[0] for d in self.data]
        return self.predict_cells(X, sets, [d[1] for d in self.data], **kw)

    def _res(self, outs, k):
        S = len(self.data)
        return np.concatenate([((outs[k * S + i, :len(xs)] - c) / sg).ravel()
                               for i, (st, xs, c, sg) in enumerate(self.data)])

    def residuals(self, x, free=None):
        return self._res(self._pred(x[None]), 0)

    def jac(self, x, free, fine=False):
        """Fine residual; coarse optimizer derivative or explicit fine central derivative."""
        r0 = self.residuals(x)
        if fine:
            from local_covariance import central_residual_jacobian
            def batch(X):
                predictions = self._pred(X)
                return np.array([self._res(predictions, k) for k in range(len(X))])
            return r0, central_residual_jacobian(batch, x, self.step, free)


        coarse = dict(iters=2, adiv=10.0, kfrac=0.3)
        mask_all = tuple(range(len(self.data)))
        groups = {}
        for j in free:
            name = self.spec[j][0]
            rows = mask_all if name not in fs.DEFLECTORS else tuple(
                i for i,(st,*_) in enumerate(self.data)
                if any(st.get("deflector",{}).get(name,(0,0))))
            if rows:
                groups.setdefault(rows, []).append(j)
        base = self._pred(x[None], **coarse)
        J = np.zeros((len(r0), len(x)))
        offsets = np.cumsum([0]+[2*len(d[1]) for d in self.data])
        for rows, columns in groups.items():
            trials = x + np.eye(len(x))[columns]*self.step
            settings = [self.data[i][0] for i in rows]
            points = [self.data[i][1] for i in rows]
            pred = self.predict_cells(trials, settings, points, **coarse)
            for k, i in enumerate(rows):
                n = len(points[k])
                diff = pred[k::len(rows),:n] - base[i,:n]
                J[offsets[i]:offsets[i+1],columns] = (
                    diff.reshape(len(columns),-1).T / self.data[i][3] / self.step[columns])
        return r0, J

    def fit(self, x, free, iters=15, verbose=True):
        if not self.data:
            raise RuntimeError('no data left')
        """MAP by Levenberg-Marquardt: data residuals + Gaussian prior (public design, prior sigmas)."""
        free = np.array(free)
        lam = 1e-3
        for it in range(iters):
            r, J = self.jac(x, free)
            rp = (x - self.x0) / self.sig0
            Jf = J[:, free]
            H = Jf.T @ Jf + np.diag(1 / self.sig0[free] ** 2)
            g = Jf.T @ r + rp[free] / self.sig0[free]
            cost = r @ r + rp[free] @ rp[free]
            while True:
                dx = -np.linalg.solve(H + lam * np.diag(np.diag(H)), g)
                xn = x.copy(); xn[free] += dx
                rn = self.residuals(xn, free); rpn = (xn - self.x0) / self.sig0
                cn = rn @ rn + rpn[free] @ rpn[free]
                if cn < cost:
                    x, lam = xn, max(lam / 5, 1e-7)
                    break
                lam *= 10
                if lam > 1e8:
                    break
            if verbose:
                print("   it %2d  chi2 %.4g -> %.4g  (n %d)  lam %.0e  max step/sigma %.2e"
                      % (it, cost, cn, len(r), lam, np.abs(dx / self.sig0[free]).max()))
            if lam > 1e8 or abs(cost - cn) < 1e-6 * cost:
                break
        r, J = self.jac(x, free, fine=True)
        Jf = J[:, free]
        chi2 = (r @ r) / max(len(r) - len(free), 1)
        from local_covariance import local_gaussian_covariance
        augmented = np.vstack((Jf, np.diag(1 / self.sig0[free])))
        cov = local_gaussian_covariance(augmented, scatter=chi2)
        self.uncertainty_diagnostics = dict(method="fine_model_central_GN", scatter_inflation=max(chi2, 1.),
            bounded_joint_posterior=False, coverage_calibrated=False,
            limitation="Unconstrained optimizer; physical prior bounds are not integrated")
        return x, cov, chi2


def run(level="L1", seed=3, server=False, repeats=1, out=None, log=print, extra_settings=0, design_objective="information", fast_start=False, quick=False, adaptive_threshold=None, cell_area=False, quick_deflections=None, projector_pair=False):
    from tem_twin3.column_oracle import ColumnOracle
    if server:
        from tem_twin3.column_oracle.client import ColumnClient
        col = ColumnClient()
        state = col.state()
        if (state["level"], state["seed"]) != (level, seed):
            raise ValueError("server level/seed mismatch")
    else:
        col = ColumnOracle(level, seed)
    spec = param_spec(col.nominal())
    pb = Problem(spec, cell_area=cell_area or adaptive_threshold is not None)
    lens_idx = [i for i, s in enumerate(spec) if s[0] in L1_LENSES]
    all_idx = list(range(len(spec)))
    und, dfl = plan(repeats)
    if quick:
        und = [{}] + [{"lens": {name: v}} for name in L1_LENSES for v in (0.95,1.03)]
        dfl = [{"deflector": {name: v}} for name in L1_DEFL for v in ((1,0),(0,1))]
    if projector_pair:
        if quick:
            raise ValueError("projector_pair requires the full plan")
        dfl = [{**st, "lens": {"projector_lens_1": 0.95}}
               if st.get("lens") == {"intermediate_lens": 0.95} and
               (0, 1) in st["deflector"].values() else st for st in dfl]
    if quick_deflections is not None:
        if not quick or len(quick_deflections) != 4:
            raise ValueError("quick_deflections requires four commands and the quick plan")
        dfl = quick_deflections
    t0 = time.time()
    log("1. undeflected images (%d): lens parameters" % len(und))
    ref = {}
    for st,img,px in acquire_series(col, und):
        try:
            xs, c, n = measure(img, px)
            key = json.dumps(st.get("lens", {}), sort_keys=True)
            if key not in ref and len(xs) >= 4:
                A_loc, _ = local_A(xs, c)
                ref[key] = (A_loc, disc_centre(img))
        except (ValueError, IndexError, np.linalg.LinAlgError) as e:
            record_recovery('l1_undeflected_cells', e, setting=st, column=col,
                            fallback='skip_unresolved_cells')
            log("   skip %s (%s)" % (st, e)); continue
        if len(xs) >= 4:
            pb.data.append((st, xs, c, 0.1 * px))
    search = dict(n_starts=16, iters=(4,8), keep=4) if quick else {}
    if not pb.data:
        raise ValueError("no resolved cells in the lens series")
    x, candidates = global_start(pb, lens_idx, log=log, paraxial_screen=fast_start or quick, **search)
    x, cov, chi2 = pb.fit(x, lens_idx, verbose=False)
    initial = pb.data.copy()
    kept = drop_outliers(pb, x, log=log)
    if kept < 0.7:
        best = (kept, -chi2, x, cov, pb.data)
        for z in candidates[1][1:5]:
            pb.data = initial
            trial = pb.x0.copy()
            trial[lens_idx] += z * pb.sig0[lens_idx]
            trial, trial_cov, trial_chi = pb.fit(trial, lens_idx, verbose=False)
            kept = drop_outliers(pb, trial, log=log)
            if (kept, -trial_chi) > best[:2]:
                best = (kept, -trial_chi, trial, trial_cov, pb.data)
            if kept >= 0.7:
                break
        _, _, x, cov, pb.data = best
    if not pb.data:
        raise ValueError("no coherent lens solution across the candidate starts")
    if len(initial) != len(pb.data) or any(len(a[1]) != len(b[1]) for a,b in zip(initial,pb.data)):
        x, cov, chi2 = pb.fit(x, lens_idx, verbose=False)
    log("   reduced chi2 %.2f  (%.0f s)" % (chi2, time.time() - t0))
    if extra_settings:
        from experiment import select
        dfl = dfl + select(pb, x, count=extra_settings, objective=design_objective)
    candidates = []
    if adaptive_threshold is not None:
        candidates = [st for st in dfl if st.get("lens") or
                      (quick and (0,1) in st.get("deflector", {}).values())]
        dfl = [st for st in dfl if st not in candidates]
    log("2. deflected images (%d): all parameters" % len(dfl))
    p = to_params(spec, x)
    def measure_setting(st, img, px, p):
        try:
            key = json.dumps(st.get("lens", {}), sort_keys=True)
            if not st.get("deflector"):
                xs, c, n = measure(img, px)
            elif key in ref:                                   # model-free: the illuminated disc moves with the image
                A_r, dc_r = ref[key]
                shift = (disc_centre(img) - dc_r) * np.array([1.0, -1.0]) * px
                xs, c, n = measure(img, px, undeflected=False, A_guess=A_r, t_guess=shift)
            else:
                xs, c, n = measure(img, px, p, st, undeflected=False)
        except (ValueError, IndexError, np.linalg.LinAlgError) as e:
            record_recovery('l1_deflected_cells', e, setting=st, column=col,
                            fallback='skip_unresolved_cells')
            log("   skip %s (%s)" % (st, e)); return None
        if len(xs) >= 4:
            return (st, xs, c, 0.1 * px)

    for st,img,px in acquire_series(col, sorted(dfl, key=lambda s: len(s.get("lens", {})))):
        row = measure_setting(st, img, px, p)
        if row is not None:
            pb.data.append(row)

    from scipy.optimize import least_squares
    defl_idx = np.array([i for i in all_idx if i not in lens_idx])
    anchor = x.copy()
    deflected = Problem(spec, cell_area=pb.cell_area)
    deflected.data = [d for d in pb.data if d[0].get("deflector")]

    def deflector_residual(z):
        trial = anchor.copy()
        trial[defl_idx] += z * pb.sig0[defl_idx]
        return np.r_[deflected.residuals(trial), z] if deflected.data else z

    fit = least_squares(deflector_residual, np.zeros(len(defl_idx)), loss="soft_l1",
                        f_scale=2.0, diff_step=1e-4, max_nfev=80)
    x[defl_idx] += fit.x * pb.sig0[defl_idx]
    outs = pb._pred(x[None])
    retained = []
    for i, (st, xs, c, sg) in enumerate(pb.data):
        if st.get("deflector"):
            err = (outs[i, :len(xs)] - c) / sg
            good = np.sqrt(np.mean(err ** 2, axis=1)) <= 5.0
            xs, c = xs[good], c[good]
            if len(xs) < 4:
                log("   skipping inconsistent deflector setting %s" % st)
                continue
        retained.append((st, xs, c, sg))
    pb.data = retained
    x, cov, chi2 = pb.fit(x, all_idx, verbose=False)
    log("   reduced chi2 %.2f  (%.0f s)" % (chi2, time.time() - t0))
    while candidates:
        from experiment import rank
        gains = rank(pb, x, cov, candidates, max(chi2, 1.0))
        best = int(np.argmax(gains))
        if not np.isfinite(gains[best]) or gains[best] < adaptive_threshold:
            break
        st = candidates.pop(best)
        img, px = acquire(col, st)
        row = measure_setting(st, img, px, to_params(spec, x))
        if row is None:
            continue
        _, xs, c, noise = row
        pred = pb.predict_cells(x[None], [st], [xs])[0]
        keep = np.mean(((pred-c)/noise)**2, axis=1) <= 25
        if keep.sum() < 4:
            continue
        pb.data.append((st, xs[keep], c[keep], noise))
        x, cov, chi2 = pb.fit(x, all_idx, verbose=False)
    from local_covariance import bound_diagnostics
    uncertainty = bound_diagnostics(x, cov, pb.x0-2.5*pb.sig0, pb.x0+2.5*pb.sig0)
    if uncertainty["active_or_near_bounds"]:
        failed_target = Path(out or RUNS / ("submission_%s_seed%d.json" % (level, seed)))
        failed_target.parent.mkdir(parents=True, exist_ok=True)
        failed_target.with_suffix(".uncertainty_failure.json").write_text(json.dumps(dict(
            reason="legacy_joint_bounded_posterior_not_implemented", point_estimate=x.tolist(),
            uncertainty=uncertainty), indent=2))
        raise RuntimeError("Legacy posterior release refused: boundary-sensitive covariance")
    sig = np.sqrt(np.diag(cov))
    est, ident = {}, {}
    for (n, k, v0, s0, _), v, s in zip(spec, x, sig):
        est.setdefault(n, {})[k] = [float(v), float(s)]
        r = s / s0
        ident["%s.%s" % (n, k)] = "well" if r < 0.1 else "coarse" if r < 0.5 else "not"
    acq = col.state()["acquisitions"]
    sub = {"team": "analytic", "level": level, "seed": seed, "acquisitions": acq, "estimates": est,
           "identifiability": ident}
    out = out or RUNS / ("submission_%s_seed%d.json" % (level, seed))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(sub, indent=1))
    log("written %s (%d acquisitions, %.0f s)" % (out, acq or -1, time.time() - t0))
    return sub, pb, x, cov


def local_A(xs, c):
    """Linear part at the specimen origin of an affine + cubic fit of the cell positions."""
    q = xs / P
    X = np.c_[np.ones(len(q)), q, q ** 2, q[:, :1] * q[:, 1:]] if len(q) >= 8 else np.c_[np.ones(len(q)), q]
    cf, *_ = np.linalg.lstsq(X, c, rcond=None)
    return cf[1:3].T / P, cf[0]                               # d cam / d spec (2x2), image of the origin


_SIM = None


def global_start(pb, idx, n_starts=64, seed=0, iters=(6, 20), keep=8, log=print, paraxial_screen=False):
    global _SIM
    _SIM = _SIM or fs.FastColumn()
    data = [d for d in pb.data if not d[0].get("deflector")]
    rng = np.random.default_rng(seed)
    Z = np.clip(rng.normal(0, 1, (n_starts, len(idx))), -2.5, 2.5); Z[0] = 0
    h = 1e-3

    sets = [d[0] for d in data]; S = len(data)
    pts_list = [d[1] for d in data]
    C = [d[2] for d in data]; SG = [d[3] for d in data]

    def resid(Zs):
        X = np.repeat(pb.x0[None], len(Zs), 0); X[:, idx] += Zs * pb.sig0[idx]
        outs, _ = predict_batch(pb.spec, X, sets, pts_list, iters=1, adiv=10.0, kfrac=0.3)


        out = []
        for i,points in enumerate(pts_list):
            seg = ((outs[i::S,:len(points)] - C[i])/SG[i]).reshape(len(Zs),-1)
            seg = np.where(np.isfinite(seg),seg,1e6)
            rms = np.sqrt(np.mean(seg**2,axis=1)) + 1e-12
            cc = 10.0
            out.append(seg * (cc*np.sqrt(np.log1p((rms/cc)**2))/rms)[:,None])
        return np.concatenate(out + [Zs], 1)                       # data + prior
    def paraxial_resid(Zs):
        X = np.repeat(pb.x0[None],len(Zs),axis=0)
        X[:,idx] += Zs * pb.sig0[idx]
        enc = encode_batch(pb.spec,X,sets)
        maps = np.empty((len(X)*S,42))
        fs._run_batch_nb(*enc,maps)
        maps = maps[:,38:42].reshape(len(X),S,2,2)
        err = (maps-observed) / tolerance
        return np.concatenate([err.reshape(len(X),-1),Zs],axis=1)

    if paraxial_screen:
        observed = []
        tolerance = []
        for xs,c,noise in zip(pts_list,C,SG):

            q = (xs[:,0]+1j*xs[:,1])/P
            y = (c[:,0]+1j*c[:,1])/P
            basis = np.c_[q,q*abs(q)**2]
            coeff = np.linalg.lstsq(basis,y,rcond=None)[0][0]
            observed.append([[coeff.real,-coeff.imag],[coeff.imag,coeff.real]])
            tolerance.append(max(2*noise/P,abs(coeff)*0.005))
        observed = np.asarray(observed)
        tolerance = np.asarray(tolerance)[:,None,None]
    objective = paraxial_resid if paraxial_screen else resid

    lam = np.full(n_starts, 1e-2)
    t0 = time.time()
    r = objective(Z); cost = (r ** 2).sum(1)
    for stage, n_it in enumerate(iters):
        if stage == 1:                                         # keep only the most promising starts
            if paraxial_screen:
                objective = resid
                r = resid(Z)
                cost = (r**2).sum(1)
            sel = np.argsort(cost)[:keep]
            Z, cost, lam, r = Z[sel], cost[sel], lam[sel], r[sel]
        for it in range(n_it):
            npar = len(idx)
            Zl = [Z + h * direction for direction in np.eye(npar)]
            R = objective(np.concatenate(Zl)).reshape(npar, len(Z), -1)
            J = np.transpose((R - r[None]) / h, (1, 2, 0))
            g = np.einsum("snp,sn->sp", J, r); H = np.einsum("snp,snq->spq", J, J)
            dZ = -np.linalg.solve(H + lam[:, None, None] * np.eye(npar)[None] * np.einsum("spp->sp", H)[:, :, None],
                                  g[:, :, None])[:, :, 0]
            Zn = np.clip(Z + dZ, -4, 4)
            rn = objective(Zn); cn = (rn ** 2).sum(1)
            ok = cn < cost
            Z[ok], cost[ok], r[ok] = Zn[ok], cn[ok], rn[ok]
            lam = np.where(ok, lam / 5, lam * 10)
    order = np.argsort(cost)
    log("   global start: %d starts, %s iterations in %.0f s, best costs %s"
        % (n_starts, iters, time.time() - t0, " ".join("%.3g" % c for c in cost[order[:6]])))
    x = pb.x0.copy(); x[idx] += Z[order[0]] * pb.sig0[idx]
    return x, (cost[order], Z[order])


def drop_outliers(pb, x, thr=5.0, log=print):
    """Keep good cells within each image, retaining at least four per usable setting."""
    keep = []
    outs = pb._pred(x[None])
    total = sum(len(d[1]) for d in pb.data)
    for i, (st, xs, c, sg) in enumerate(pb.data):
        r = (outs[i, :len(xs)] - c) / sg
        good = np.sqrt(np.mean(r**2, axis=1)) <= thr
        if good.sum() >= 4:
            keep.append((st, xs[good], c[good], sg))
        else:
            log("   insufficient consistent cells: %s (%d/%d)" % (st,good.sum(),len(xs)))
    pb.data = keep
    return sum(len(d[1]) for d in keep) / max(total, 1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="bounded preliminary run with fewer images and starts")
    ap.add_argument("--level", choices=("L1","L2","L3"), default="L1")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--server", action="store_true")
    ap.add_argument("--v2", action="store_true", help="use the v2 adaptive nonlinear solver (pipeline/v2/solve.py)")
    ap.add_argument("--host", default="127.0.0.1", help="oracle server host (used with --v2 --server)")
    ap.add_argument("--port", type=int, default=8790, help="oracle server port (used with --v2 --server)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--save-fit", action="store_true", help="save a reusable fit checkpoint with measured cells")
    ap.add_argument("--mcmc", type=int, default=0, metavar="STEPS",
                    help="compare Laplace uncertainties to nonlinear Metropolis chains")
    ap.add_argument("--extra-settings", type=int, default=0, help="additional Fisher-selected images")
    ap.add_argument("--design-objective", choices=("information","deflector-z"), default="information")
    ap.add_argument("--calibration", type=Path, help="optional practice-fitted uncertainty scales")
    ap.add_argument("--fast-start", action="store_true", help="screen first-stage starts with paraxial optics")
    ap.add_argument("--adaptive-threshold", type=float, help="L1: sequential score gain cutoff per exposure")
    ap.add_argument("--finite-spots", action=argparse.BooleanOptionalAction, default=None, help="trace displaced aperture images through the finite lens fields")
    ap.add_argument("--angular-transfer", nargs="?", const="pairs", choices=("off","pairs","curve"),
                    help="isolated L2/L3 gold diffraction plan (default: curve)")
    ap.add_argument("--current-series", action="store_true", help="L3: acquire seven C1/C2 current probes and fit their ratios")
    ap.add_argument("--isolated",action=argparse.BooleanOptionalAction,default=None,help="fit isolated lenses using axial and deflected blank beams")
    ap.add_argument("--pilot-fit", action="store_true", help="L2/L3: include illumination pilots in the fit")
    ap.add_argument("--profile", type=Path, help="write a cProfile file for this run")
    ap.add_argument("--gold-current", action=argparse.BooleanOptionalAction, default=None, help="L3: fit currents from paired gold blanks")
    ap.add_argument("--gun-probes", action="store_true", help="L3: take four signed gun-deflector exposures")
    ap.add_argument("--interval-scales", type=Path, help="override interval scale factors with a JSON mapping")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if a.v2:
        if str(HERE.parent) not in sys.path:
            sys.path.insert(0, str(HERE.parent))
        from pipeline.v2.solve import run_solve
        run_solve(level=a.level, seed=a.seed, out=a.out, server=a.server, host=a.host, port=a.port)
        sys.exit(0)
    if a.adaptive_threshold is not None and (a.level != "L1" or a.isolated or a.extra_settings or
                                             not np.isfinite(a.adaptive_threshold) or a.adaptive_threshold < 0):
        ap.error("--adaptive-threshold requires the L1 cell fit, a nonnegative finite cutoff and no extra settings")
    if a.level == "L1" and a.isolated is None:
        a.isolated = not (a.quick or a.fast_start or a.save_fit or a.calibration or a.extra_settings
                          or a.adaptive_threshold is not None or a.repeats != 1)
    if a.finite_spots and a.isolated is False:
        ap.error("finite spot moments require isolated exposures")
    if a.angular_transfer in ("pairs","curve") and (a.level=="L1" or a.quick or a.pilot_fit or a.current_series or a.isolated is False):
        ap.error("angular transfer and finite spot moments require the isolated L2/L3 plan")
    if (a.gold_current or a.gun_probes) and (a.level != "L3" or a.isolated is False or a.quick or a.pilot_fit or a.current_series):
        ap.error("--gold-current and --gun-probes require the isolated L3 plan")
    if a.interval_scales and a.level == "L1" and not a.isolated:
        ap.error("--interval-scales requires the isolated L1 plan")
    if a.current_series and a.level != "L3":
        ap.error("--current-series requires L3")
    if a.pilot_fit and (a.level == "L1" or a.isolated):
        ap.error("--pilot-fit requires an L2 or L3 illumination scan")
    if a.profile:
        import atexit
        import cProfile
        profiler = cProfile.Profile()
        atexit.register(profiler.dump_stats,str(a.profile))
        profiler.enable()
    if a.quick and (a.extra_settings or a.repeats != 1):
        ap.error("--quick uses one acquisition series without extra settings")
    if a.quick and not a.out:
        a.out = HERE / f"quick_{a.level}_seed{a.seed}.json"
    if a.level != "L1" or a.isolated:
        if a.extra_settings or a.calibration or a.save_fit:
            ap.error("--save-fit, --calibration and --extra-settings apply to the L1 cell fit")
        from column_fit import run as fit_column
        fit_column(a.level, a.seed, a.server, a.out, quick=a.quick, mcmc=a.mcmc,
                   pilot_fit=a.pilot_fit,current_series=a.current_series,isolated=a.isolated,angular_transfer=a.angular_transfer,finite_spots=a.finite_spots,
                   gold_current=a.gold_current,gun_probes=a.gun_probes,
                   interval_scales=json.loads(a.interval_scales.read_text()) if a.interval_scales else None)
        sys.exit(0)
    sub, problem, x, cov = run("L1", a.seed, a.server, a.repeats, out=a.out, extra_settings=a.extra_settings, design_objective=a.design_objective, fast_start=a.fast_start, quick=a.quick, adaptive_threshold=a.adaptive_threshold)
    if a.calibration:
        from calibrate import apply
        calibration = json.loads(a.calibration.read_text())
        if calibration["level"] != "L1":
            ap.error("calibration level mismatch")
        adjusted = apply(sub, calibration["scales"], {(n,k):s for n,k,_,s,_ in problem.spec})
        destination = a.out or RUNS / ("submission_L1_seed%d.json" % a.seed)
        destination.write_text(json.dumps(adjusted, indent=1))
    if a.save_fit or a.mcmc:
        from posterior import checkpoint
        output = a.out or RUNS / ("submission_L1_seed%d.json" % a.seed)
        checkpoint(output.with_suffix(".npz"), problem, x, cov)
    if a.mcmc:
        from posterior import compare
        report = compare(problem, x, cov, steps=a.mcmc)
        path = (a.out or RUNS / ("submission_L1_seed%d.json" % a.seed)).with_suffix(".mcmc.json")
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
