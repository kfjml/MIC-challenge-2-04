import math

import numba as nb
import numpy as np

import fastsim as fs
from aberr import _field4, _fnl

NNODE = 6000


@nb.njit(cache=True, fastmath=True)
def _step(z, L, c2, adiv, kfrac):
    h = 2e-3
    for i in range(L.shape[0]):
        if L[i, 2] == 0.0:
            continue
        zeta = (z - L[i, 0]) / L[i, 1]
        if abs(zeta) < L[i, 4] + 1.0:
            hi = L[i, 1] * (1.0 + zeta * zeta) / adiv
            if hi < h:
                h = hi
    qs = math.sqrt(c2) * abs(fs._B(z, L))
    if qs > 0.0 and kfrac / qs < h:
        h = kfrac / qs
    return max(h, 1e-6)


@nb.njit(cache=True, fastmath=True)
def _lab_G(L, cm, g11, g12, g21, g22, za, z, M):
    th = fs._chi_nb(L, cm, za, z)
    k1 = 0.5 * cm * fs._B(za, L); k2 = 0.5 * cm * fs._B(z, L)
    _lab_tk(g11, g12, g21, g22, th, k1, k2, M)


@nb.njit(cache=True, fastmath=True)
def _lab_tk(g11, g12, g21, g22, th, k1, k2, M):
    cs, sn = math.cos(th), math.sin(th)


    A = np.empty((4, 4))
    for (r, ga, gb) in ((0, g11, g12), (2, g21, g22)):

        A[r, 0] = ga; A[r, 1] = gb * k1; A[r, 2] = gb; A[r, 3] = 0.0

        A[r + 1, 0] = -gb * k1; A[r + 1, 1] = ga; A[r + 1, 2] = 0.0; A[r + 1, 3] = gb
    for j in range(4):
        wx, wy, vx, vy = A[0, j], A[1, j], A[2, j], A[3, j]

        M[0, j] = cs * wx - sn * wy
        M[1, j] = sn * wx + cs * wy
        ux = vx - k2 * wy; uy = vy + k2 * wx
        M[2, j] = cs * ux - sn * uy
        M[3, j] = sn * ux + cs * uy


@nb.njit(cache=True, fastmath=True)
def _solve4(M, b, x):
    """x = M^-1 b (Gauss with partial pivoting, 4x4, no allocation outside)."""
    A = M.copy(); y = b.copy()
    for c in range(4):
        piv = c
        for r in range(c + 1, 4):
            if abs(A[r, c]) > abs(A[piv, c]):
                piv = r
        if piv != c:
            for k in range(4):
                t = A[c, k]; A[c, k] = A[piv, k]; A[piv, k] = t
            t = y[c]; y[c] = y[piv]; y[piv] = t
        for r in range(c + 1, 4):
            f = A[r, c] / A[c, c]
            for k in range(c, 4):
                A[r, k] -= f * A[c, k]
            y[r] -= f * y[c]
    for c in range(3, -1, -1):
        t = y[c]
        for k in range(c + 1, 4):
            t -= A[c, k] * x[k]
        x[c] = t / A[c, c]


@nb.njit(cache=True, fastmath=True)
def _illum(L, c2, cm, dE, kz, kv, nk, s_gun, S0S, spec):
    """Source -> specimen only: S0S (4x4) and the axis-ray state at the specimen (kicks above it)."""
    m = 2
    for j in range(nk):
        if fs.Z0 <= kz[j] < fs.ZSPEC:
            m += 1
    zs_l = np.empty(m); zs_l[0] = fs.Z0; zs_l[1] = fs.ZSPEC; m = 2
    for j in range(nk):
        if fs.Z0 <= kz[j] < fs.ZSPEC:
            zs_l[m] = kz[j]; m += 1
    zs = np.unique(zs_l)
    G = np.empty((zs.shape[0], 2, 2))
    fs._propagate(L, c2, zs, G)
    th = 0.0
    dG11 = 0.0; dG12 = 0.0; dG21 = 0.0; dG22 = 0.0
    for n in range(fs._TZ.shape[0]):
        f = 0.5 * fs._TC[n] * fs._B(fs._TZ[n], L)
        th += fs._TWc[n] * f
        wq = fs._TWc[n] * f * f
        dG11 += wq * fs._TKc[n, 0, 0]; dG12 += wq * fs._TKc[n, 0, 1]
        dG21 += wq * fs._TKc[n, 1, 0]; dG22 += wq * fs._TKc[n, 1, 1]
    E = fs._TG_END
    g11 = -(E[0, 0] * dG11 + E[0, 1] * dG21); g12 = -(E[0, 0] * dG12 + E[0, 1] * dG22)
    g21 = -(E[1, 0] * dG11 + E[1, 1] * dG21); g22 = -(E[1, 0] * dG12 + E[1, 1] * dG22)
    Mg = fs._MG + dE * fs._dMG
    for p in range(2):
        Mg[p, p] += g11; Mg[p, 2 + p] += g12; Mg[2 + p, p] += g21; Mg[2 + p, 2 + p] += g22
    cs, sn = math.cos(th), math.sin(th)
    k0 = 0.5 * cm * fs._B(fs.Z0, L)
    T = np.zeros((4, 4)); T[0, 0] = cs; T[0, 1] = -sn; T[1, 0] = sn; T[1, 1] = cs
    T[2, 2] = cs; T[2, 3] = -sn; T[3, 2] = sn; T[3, 3] = cs
    T[2, 0] = -k0 * sn; T[2, 1] = -k0 * cs; T[3, 0] = k0 * cs; T[3, 1] = -k0 * sn
    M0 = T @ Mg
    sst = T @ s_gun
    S0S[:, :] = fs._lab_nb(L, cm, G, zs, fs.Z0, fs.ZSPEC) @ M0
    order = np.argsort(kz[:nk])
    z = fs.Z0
    for jj in range(nk):
        j = order[jj]
        if not (fs.Z0 <= kz[j] < fs.ZSPEC):
            continue
        sst = fs._lab_nb(L, cm, G, zs, z, kz[j]) @ sst
        sst[2] += kv[j, 0]; sst[3] += kv[j, 1]
        z = kz[j]
    sst = fs._lab_nb(L, cm, G, zs, z, fs.ZSPEC) @ sst
    spec[:] = sst


@nb.njit(cache=True, fastmath=True)
def _inv_cols23(g11, g12, g21, g22, th, k1, out_i):
    cs, sn = math.cos(th), math.sin(th)


    for col in range(2):
        vx = cs if col == 0 else sn
        vy = -sn if col == 0 else cs

        wx = -g12 * vx; wy = -g12 * vy
        ux = g11 * vx; uy = g11 * vy

        out_i[0, col] = wx; out_i[1, col] = wy
        out_i[2, col] = ux - k1 * wy; out_i[3, col] = uy + k1 * wx


@nb.njit(cache=True, fastmath=True)
def _predict_one(L, c2, cm, dE, kz, kv, nk, s_gun, pts, npt, iters, adiv, kfrac, out):
    K = npt
    s0 = np.empty((K, 4))
    if pts.shape[1] == 4:
        s0[:] = pts[:K]
    else:
        S0S = np.empty((4, 4)); spec = np.empty(4)
        _illum(L, c2, cm, dE, kz, kv, nk, s_gun, S0S, spec)

        a, b, c, d = S0S[0, 2], S0S[0, 3], S0S[1, 2], S0S[1, 3]
        det = a * d - b * c
        for k in range(K):
            x, y = pts[k, 0], pts[k, 1]
            t1 = (d * x - b * y) / det; t2 = (-c * x + a * y) / det
            s0[k, 0] = x; s0[k, 1] = y
            s0[k, 2] = S0S[2, 2] * t1 + S0S[2, 3] * t2 + spec[2]           # + beam tilt from kicks above
            s0[k, 3] = S0S[3, 2] * t1 + S0S[3, 3] * t2 + spec[3]

    za = fs.ZSPEC; zb = fs.ZCAM
    planes = np.empty(nk + 1); kidx = np.empty(nk + 1, np.int64); m = 0
    for j in range(nk):
        if za < kz[j] < zb:
            planes[m] = kz[j]; kidx[m] = j; m += 1
    order = np.argsort(planes[:m])
    pl = np.empty(m + 1); pk = np.empty(m, np.int64)
    for i in range(m):
        pl[i] = planes[order[i]]; pk[i] = kidx[order[i]]
    pl[m] = zb

    nstep = 0
    z = za
    for seg in range(m + 1):
        zt = pl[seg]
        while z < zt - 1e-15:
            h = _step(z, L, c2, adiv, kfrac)
            if z + h > zt:
                h = zt - z
            z += h; nstep += 1
    NN = 2 * nstep + 2

    zn = np.empty(NN); wn = np.empty(NN); Mn = np.empty((NN, 4, 4)); F = np.empty((NN, 4))
    Pn = np.empty((NN, 4, 2))
    nodek = np.empty(NN, np.int64)                    # number of kicks before the node
    Mk = np.empty((max(m, 1), 4, 4))                     # M(z_kick <- za)
    c1, cc2 = 0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0
    s3 = math.sqrt(3.0) / 12.0
    g11, g12, g21, g22 = 1.0, 0.0, 0.0, 1.0
    f4 = np.empty(4)
    ka = 0.5 * cm * fs._B(za, L)
    z = za; n = 0
    for seg in range(m + 1):
        zt = pl[seg]
        while z < zt - 1e-15 and n < NN - 2:
            h = _step(z, L, c2, adiv, kfrac)
            if z + h > zt:
                h = zt - z
            for cc in (c1, cc2):
                zc = z + cc * h
                bm = fs._B(z + 0.5 * cc * h, L)
                e11, e12, e21, e22 = fs._expm2(0.0, cc * h, -cc * h * c2 * bm * bm)
                h11 = e11 * g11 + e12 * g21; h12 = e11 * g12 + e12 * g22
                h21 = e21 * g11 + e22 * g21; h22 = e21 * g12 + e22 * g22
                zn[n] = zc; wn[n] = 0.5 * h; nodek[n] = seg
                _field4(zc, L, f4)
                th = fs._chi_nb(L, cm, za, zc)
                _lab_tk(h11, h12, h21, h22, th, ka, 0.5 * cm * f4[0], Mn[n])
                _inv_cols23(h11, h12, h21, h22, th, ka, Pn[n])
                F[n, 0] = f4[0]; F[n, 1] = f4[1]; F[n, 2] = f4[2]; F[n, 3] = f4[3]
                n += 1
            b1 = fs._B(z + c1 * h, L); b2 = fs._B(z + cc2 * h, L)
            q1 = c2 * b1 * b1; q2 = c2 * b2 * b2
            e11, e12, e21, e22 = fs._expm2(s3 * h * h * (q2 - q1), h, -0.5 * h * (q1 + q2))
            n11 = e11 * g11 + e12 * g21; n12 = e11 * g12 + e12 * g22
            n21 = e21 * g11 + e22 * g21; n22 = e21 * g12 + e22 * g22
            g11, g12, g21, g22 = n11, n12, n21, n22
            z += h
        if seg < m:
            _lab_G(L, cm, g11, g12, g21, g22, za, zt, Mk[seg])
    Mab = np.empty((4, 4)); _lab_G(L, cm, g11, g12, g21, g22, za, zb, Mab)

    D = np.zeros((max(m, 1), 4))
    for i in range(m):
        dv = np.zeros(4); dv[2] = kv[pk[i], 0]; dv[3] = kv[pk[i], 1]
        _solve4(Mk[i], dv, D[i])
    P = Pn

    a1 = c1 * c1 / 2 - c1 * c1
    a2 = cc2 * cc2 / 2 - c1 * cc2
    S0 = np.empty((n, 4)); S = np.empty((n, 4)); v = np.empty((n, 4)); Ib = np.empty(4); acc = np.empty(4)
    st = np.empty(4)
    for k in range(K):
        u0 = s0[k].copy()
        for i in range(n):
            for r in range(4):
                st[r] = u0[r]
            for q in range(nodek[i]):
                for r in range(4):
                    st[r] += D[q, r]
            for r in range(4):
                t = 0.0
                for j in range(4):
                    t += Mn[i, r, j] * st[j]
                S0[i, r] = t
                S[i, r] = t
        for it in range(iters + 1):
            for i in range(n):
                fx, fy = _fnl(F, i, cm, S[i, 0], S[i, 1], S[i, 2], S[i, 3])
                for r in range(4):
                    v[i, r] = P[i, r, 0] * fx + P[i, r, 1] * fy
            if it == iters:
                break
            for r in range(4):
                acc[r] = 0.0
            for mm in range(n // 2):
                n1 = 2 * mm; n2 = n1 + 1
                hh = 2.0 * wn[n1]
                for sub in range(2):
                    ni = n1 + sub
                    cc = c1 if sub == 0 else cc2
                    aa = a1 if sub == 0 else a2
                    for r in range(4):
                        dv = (v[n2, r] - v[n1, r]) / (cc2 - c1)
                        Ib[r] = acc[r] + hh * (cc * v[n1, r] + dv * aa)
                    for r in range(4):
                        t = S0[ni, r]
                        for j in range(4):
                            t += Mn[ni, r, j] * Ib[j]
                        S[ni, r] = t
                for r in range(4):
                    acc[r] += 0.5 * hh * (v[n1, r] + v[n2, r])
        tot = u0.copy()
        for q in range(m):
            for r in range(4):
                tot[r] += D[q, r]
        for i in range(n):
            for r in range(4):
                tot[r] += wn[i] * v[i, r]
        for r in range(2):
            t = 0.0
            for j in range(4):
                t += Mab[r, j] * tot[j]
            out[k, r] = t


@nb.njit(cache=True, parallel=True)
def predict_batch(Ls, c2s, cms, dEs, kzs, kvs, nks, sguns, pts, npts, iters, adiv, kfrac, outs):
    for i in nb.prange(Ls.shape[0]):
        _predict_one(Ls[i], c2s[i], cms[i], dEs[i], kzs[i], kvs[i], nks[i], sguns[i], pts[i], npts[i],
                     iters, adiv, kfrac, outs[i])


def predict_jobs(jobs, iters=3, adiv=40.0, kfrac=0.08):
    """Camera positions from specimen points (K, 2) or explicit input rays (K, 4)."""
    enc = [fs.encode(fs.Setting(p, l, d, e)) for p, l, d, e, _ in jobs]
    K = max(len(j[4]) for j in jobs)
    N = len(jobs)
    width = jobs[0][4].shape[1]
    if width not in (2,4) or any(j[4].shape[1] != width for j in jobs):
        raise ValueError("use one common point or ray representation per batch")
    pts = np.zeros((N, K, width)); npts = np.array([len(j[4]) for j in jobs])
    for i, j in enumerate(jobs):
        pts[i, :len(j[4])] = j[4]
    outs = np.zeros((N, K, 2))
    predict_batch(np.stack([e[0] for e in enc]), np.array([e[1] for e in enc]), np.array([e[2] for e in enc]),
                  np.array([e[3] for e in enc], float), np.stack([e[4] for e in enc]), np.stack([e[5] for e in enc]),
                  np.array([e[6] for e in enc]), np.stack([e[7] for e in enc]), pts, npts, iters, adiv, kfrac, outs)
    return [outs[i, :npts[i]] for i in range(N)]
