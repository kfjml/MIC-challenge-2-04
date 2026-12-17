import math

import numba as nb
import numpy as np

import fastsim as fs

NMAX = 400000


# Field derivatives follow _glaser_local in EDMORE/vendor/emtwin/emtwin/RaySim.py (Apache-2.0).
@nb.njit(cache=True, fastmath=True)
def _field4(z, L, out):
    """B, B', B'', B''' on the axis (closed form, sum over lenses)."""
    out[0] = 0.0; out[1] = 0.0; out[2] = 0.0; out[3] = 0.0
    for i in range(L.shape[0]):
        Bn = L[i, 2]
        if Bn == 0.0:
            continue
        a = L[i, 1]; s = z - L[i, 0]
        if abs(s) >= L[i, 4] * a:
            continue
        a2 = a * a; D = s * s + a2
        out[0] += Bn * (a2 / D - L[i, 3])
        out[1] += Bn * (-2.0 * a2 * s / (D * D))
        out[2] += Bn * a2 * (6.0 * s * s - 2.0 * a2) / (D * D * D)
        out[3] += Bn * 24.0 * a2 * s * (a2 - s * s) / (D * D * D * D)


@nb.njit(cache=True, fastmath=True)
def _field2_arr(zs, L):
    out = np.empty((zs.shape[0], 2)); f = np.empty(4)
    for n in range(zs.shape[0]):
        _field4(zs[n], L, f); out[n, 0] = f[0]; out[n, 1] = f[1]
    return out


@nb.njit(cache=True, fastmath=True)
def _nodes(L, c2, za, zb, zn, wn, Gn, Fn):
    c1, cc2 = 0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0
    s3 = math.sqrt(3.0) / 12.0
    g11, g12, g21, g22 = 1.0, 0.0, 0.0, 1.0
    f = np.empty(4)
    z = za; n = 0
    while z < zb and n < zn.shape[0] - 2:
        h = fs._step_len(z, L, c2, 1e-6, 2e-3, 0.08)
        if z + h > zb:
            h = zb - z
        for c in (c1, cc2):
            zc = z + c * h
            bm = fs._B(z + 0.5 * c * h, L)                       # midpoint rule to the node
            e11, e12, e21, e22 = fs._expm2(0.0, c * h, -c * h * c2 * bm * bm)
            zn[n] = zc; wn[n] = 0.5 * h
            Gn[n, 0, 0] = e11 * g11 + e12 * g21; Gn[n, 0, 1] = e11 * g12 + e12 * g22
            Gn[n, 1, 0] = e21 * g11 + e22 * g21; Gn[n, 1, 1] = e21 * g12 + e22 * g22
            _field4(zc, L, f)
            Fn[n, 0] = f[0]; Fn[n, 1] = f[1]; Fn[n, 2] = f[2]; Fn[n, 3] = f[3]
            n += 1
        b1 = fs._B(z + c1 * h, L); b2 = fs._B(z + cc2 * h, L)
        q1 = c2 * b1 * b1; q2 = c2 * b2 * b2
        e11, e12, e21, e22 = fs._expm2(s3 * h * h * (q2 - q1), h, -0.5 * h * (q1 + q2))
        n11 = e11 * g11 + e12 * g21; n12 = e11 * g12 + e12 * g22
        n21 = e21 * g11 + e22 * g21; n22 = e21 * g12 + e22 * g22
        g11, g12, g21, g22 = n11, n12, n21, n22
        z += h
    return n, g11, g12, g21, g22


@nb.njit(cache=True, fastmath=True, inline="always")
def _fnl(F, n, c, x, y, xp, yp):
    """Nonlinear part of (x'', y'') of emtwin's equation of motion at node n."""
    B, B1, B2, B3 = F[n, 0], F[n, 1], F[n, 2], F[n, 3]
    r2 = x * x + y * y
    rho = math.sqrt(1.0 + xp * xp + yp * yp)
    Bz = B - 0.25 * r2 * B2
    Br = -0.5 * B1 + r2 * B3 / 16.0
    Bx = x * Br; By = y * Br
    fx = rho * ((1 + xp * xp) * By - yp * Bz - xp * yp * Bx) - (-0.5 * B1 * y - B * yp)
    fy = rho * (-(1 + yp * yp) * Bx + xp * Bz + xp * yp * By) - (0.5 * B1 * x + B * xp)
    return c * fx, c * fy


@nb.njit(cache=True, fastmath=True, parallel=True)
def _trace_kernel(Mn, P, Mab, w, F, c, S0, iters, out):
    """Iterated perturbation for each ray k (parallel): S0 (N, K, 4) paraxial states at the nodes."""
    N, K = S0.shape[0], S0.shape[1]
    c1 = 0.5 - math.sqrt(3.0) / 6.0; c2 = 0.5 + math.sqrt(3.0) / 6.0
    a1 = c1 * c1 / 2 - c1 * c1; a2 = c2 * c2 / 2 - c1 * c2
    for k in nb.prange(K):
        S = S0[:, k, :].copy()
        v = np.empty((N, 4))
        for it in range(iters + 1):
            for n in range(N):
                fx, fy = _fnl(F, n, c, S[n, 0], S[n, 1], S[n, 2], S[n, 3])
                for i in range(4):
                    v[n, i] = P[n, i, 0] * fx + P[n, i, 1] * fy
            if it == iters:
                break
            acc = np.zeros(4)
            for m in range(N // 2):
                n1 = 2 * m; n2 = n1 + 1
                h = 2.0 * w[n1]
                for (n, cc, aa) in ((n1, c1, a1), (n2, c2, a2)):
                    I = np.empty(4)
                    for i in range(4):
                        dv = (v[n2, i] - v[n1, i]) / (c2 - c1)
                        I[i] = acc[i] + h * (cc * v[n1, i] + dv * aa)
                    for i in range(4):
                        t = S0[n, k, i]
                        for j in range(4):
                            t += Mn[n, i, j] * I[j]
                        S[n, i] = t
                for i in range(4):
                    acc[i] += 0.5 * h * (v[n1, i] + v[n2, i])
        tot = np.zeros(4)
        for n in range(N):
            for i in range(4):
                tot[i] += w[n] * v[n, i]
        for i in range(4):
            t = 0.0
            for j in range(4):
                t += Mab[i, j] * tot[j]
            out[k, i] = t


def _R(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]]).transpose(*range(2, 2 + np.ndim(t)), 0, 1) if np.ndim(t) else \
        np.array([[c, -s], [s, c]])


def _chi_vec(st, z1, z):
    """Larmor angle z1 -> z for an array z (closed form)."""
    t = np.zeros_like(z)
    for z0, a, Bn, g, K in st.L:
        if Bn == 0.0:
            continue
        lo = np.clip((z1 - z0) / a, -K, K); hi = np.clip((z - z0) / a, -K, K)
        t += np.where(hi > lo, Bn * a * (np.arctan(hi) - np.arctan(lo) - g * (hi - lo)), 0.0)
    return 0.5 * st.cm * t


def _lab_batch(G, th, k1, k2):
    """Lab 4x4 maps from Larmor 2x2 G (N,2,2), rotation th (N,), chi' at start k1 (scalar) and end k2 (N,)."""
    N = G.shape[0]
    c, s = np.cos(th), np.sin(th)
    R = np.empty((N, 2, 2)); R[:, 0, 0] = c; R[:, 0, 1] = -s; R[:, 1, 0] = s; R[:, 1, 1] = c
    J = np.array([[0.0, -1.0], [1.0, 0.0]])
    W = np.einsum("nij,kl->nikjl", G, np.eye(2)).reshape(N, 4, 4)
    T2 = np.zeros((N, 4, 4)); T2[:, :2, :2] = R; T2[:, 2:, 2:] = R; T2[:, 2:, :2] = k2[:, None, None] * (R @ J)
    T1i = np.eye(4); T1i[2:, :2] = -k1 * J
    return T2 @ W @ T1i


class Segment:
    """Everything along z_a -> z_b for one setting: nodes, lab maps M(z_n <- z_a), M(z_b <- z_n)."""

    def __init__(self, st, za, zb):
        zn = np.empty(NMAX); wn = np.empty(NMAX); Gn = np.empty((NMAX, 2, 2)); Fn = np.empty((NMAX, 4))
        n, *g = _nodes(st.L, st.c2, za, zb, zn, wn, Gn, Fn)
        self.st, self.za, self.zb = st, za, zb
        self.z, self.w, self.F = zn[:n], wn[:n], Fn[:n]
        ka = st.chip(za)
        self.Mn = _lab_batch(Gn[:n], _chi_vec(st, za, self.z), ka, 0.5 * st.cm * self.F[:, 0])
        self.Mab = _lab_batch(np.array(g).reshape(1, 2, 2), np.array([st.chi(za, zb)]), ka,
                              np.array([st.chip(zb)]))[0]
        self.Mback = self.Mab @ np.linalg.inv(self.Mn)            # M(z_b <- z_n)
        self.c = st.cm


    def F3(self, S):
        """Third-order part of (x'', y'') for paraxial states S (N, K, 4) at the nodes."""
        B, B1, B2, B3 = (self.F[:, i, None] for i in range(4))
        x, y, xp, yp = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
        r2 = x * x + y * y; p2 = 0.5 * (xp * xp + yp * yp)
        fx = (r2 * B3 / 16) * y - 0.5 * B1 * xp * xp * y + yp * r2 * B2 / 4 + 0.5 * B1 * xp * yp * x \
            + p2 * (-0.5 * B1 * y - B * yp)
        fy = -(r2 * B3 / 16) * x + 0.5 * B1 * yp * yp * x - xp * r2 * B2 / 4 - 0.5 * B1 * xp * yp * y \
            + p2 * (0.5 * B1 * x + B * xp)
        return self.c * fx, self.c * fy

    def paraxial_states(self, s0, kicks=()):
        """Paraxial lab states at the nodes for start states s0 (K, 4); kicks [(z, (dx', dy'))] inside the segment
        (affine first-order trajectory)."""
        S = s0 @ self.Mn.transpose(0, 2, 1)
        for zk, kv in kicks:
            if self.za <= zk < self.zb:

                Mzk = self._M_at(zk)
                after = self.z > zk
                d = np.zeros(4); d[2:] = kv
                S[after] += (self.Mn[after] @ np.linalg.solve(Mzk, d))[:, None, :]
        return S

    def _M_at(self, z):
        st = self.st
        zn = np.empty(NMAX); wn = np.empty(NMAX); Gn = np.empty((NMAX, 2, 2)); Fn = np.empty((NMAX, 4))
        _, *g = _nodes(st.L, st.c2, self.za, z, zn, wn, Gn, Fn)
        return _lab_batch(np.array(g).reshape(1, 2, 2), np.array([st.chi(self.za, z)]), st.chip(self.za),
                          np.array([st.chip(z)]))[0]

    def aberration(self, s0, kicks=()):
        """Third-order deviation at z_b for start states s0 (K, 4) (incl. the kicks' nonlinear effect)."""
        S = self.paraxial_states(s0, kicks)
        fx, fy = self.F3(S)
        f = np.stack([fx, fy], -1) * self.w[:, None, None]                      # (N, K, 2)
        return np.einsum("nij,nkj->ki", self.Mback[:, :, 2:], f)

    def Ffull(self, S):
        """Full nonlinear (x'', y'') of emtwin's equation of motion minus its linear part, at the nodes."""
        B, B1, B2, B3 = (self.F[:, i, None] for i in range(4))
        x, y, xp, yp = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
        r2 = x * x + y * y
        rho = np.sqrt(1.0 + xp * xp + yp * yp)
        Bz = B - 0.25 * r2 * B2
        Br = -0.5 * B1 + r2 * B3 / 16.0
        Bx, By = x * Br, y * Br
        fx = rho * ((1 + xp * xp) * By - yp * Bz - xp * yp * Bx) - (-0.5 * B1 * y - B * yp)
        fy = rho * (-(1 + yp * yp) * Bx + xp * Bz + xp * yp * By) - (0.5 * B1 * x + B * xp)
        return self.c * fx, self.c * fy

    def trace(self, s0, kicks=(), iters=3):
        S0 = self.paraxial_states(s0, kicks)
        if not hasattr(self, "_P"):
            self._P = np.ascontiguousarray(np.linalg.inv(self.Mn)[:, :, 2:])   # M(z_n <- z_a)^-1, x'', y'' columns
        out = np.empty((S0.shape[1], 4))
        _trace_kernel(np.ascontiguousarray(self.Mn), self._P, self.Mab, self.w, np.ascontiguousarray(self.F),
                      self.c, np.ascontiguousarray(S0), iters, out)
        return out

    def trace_numpy(self, s0, kicks=(), iters=3):
        S0 = self.paraxial_states(s0, kicks)
        if not hasattr(self, "_P"):
            self._P = np.ascontiguousarray(np.linalg.inv(self.Mn)[:, :, 2:])
        N = len(self.z)
        h = 2 * self.w[0::2]
        c1, c2 = 0.5 - np.sqrt(3) / 6, 0.5 + np.sqrt(3) / 6
        S = S0
        for _ in range(iters):
            fx, fy = self.Ffull(S)
            v = np.einsum("nij,nkj->nki", self._P, np.stack([fx, fy], -1))     # integrand in start coordinates
            v1, v2 = v[0::2], v[1::2]
            step = 0.5 * h[:, None, None] * (v1 + v2)
            before = np.concatenate([np.zeros_like(step[:1]), np.cumsum(step, 0)[:-1]])
            dv = (v2 - v1) / (c2 - c1)
            I = np.empty_like(v)
            I[0::2] = before + h[:, None, None] * (c1 * v1 + dv * (c1 * c1 / 2 - c1 * c1))
            I[1::2] = before + h[:, None, None] * (c2 * v1 + dv * (c2 * c2 / 2 - c1 * c2))
            S = S0 + np.einsum("nij,nkj->nki", self.Mn, I)
            total = step.sum(0)
        fx, fy = self.Ffull(S)
        v = np.einsum("nij,nkj->nki", self._P, np.stack([fx, fy], -1))
        total = np.einsum("n,nki->ki", self.w, v)
        return total @ self.Mab.T


    def lens_dfield(self, i, kind, eps=1e-7):
        """d(B, B') at the nodes for lens i and parameter kind: 'gain' (per unit relative gain), 'z' [per m],
        'a' [per m]."""
        row = self.st.L[i:i + 1].copy()
        f = np.empty(4)

        def fld(r):
            return _field2_arr(self.z, r)
        if kind == "gain":
            v = fld(row)
            return v[:, 0], v[:, 1]
        k = 0 if kind == "z" else 1
        rp, rm = row.copy(), row.copy()
        d = eps if kind == "z" else eps * row[0, 1]
        rp[0, k] += d; rm[0, k] -= d
        v = (fld(rp) - fld(rm)) / (2 * d)
        return v[:, 0], v[:, 1]

    def edge_dM(self, i, kind):
        """Delta terms of d(B')/dp at the truncation edges of lens i (B' jumps there): moving edges."""
        z0, a, Bn, g, K = self.st.L[i]
        if Bn == 0.0 or kind == "gain":
            return np.zeros((4, 4))
        out = np.zeros((4, 4))
        jump = 2 * K / (a * (1 + K * K) ** 2) * Bn             # |B'| just inside each edge
        for ze, Bin, dzdp in ((z0 - K * a, jump, 1.0 if kind == "z" else -K),
                              (z0 + K * a, -jump, 1.0 if kind == "z" else K)):
            if not (self.za < ze < self.zb):
                continue
            w = -Bin * dzdp if ze < z0 else Bin * dzdp         # weight of delta(z - ze) in dB'/dp
            dA = np.zeros((4, 4)); dA[2, 1] = -0.5 * w; dA[3, 0] = 0.5 * w; dA *= self.c
            Mze = self._M_at(ze)
            out += self.Mab @ np.linalg.inv(Mze) @ dA @ Mze
        return out

    def dc_rel_dE(self):
        phi = fs.D["phi"] + self.st.dE
        return -(1 + 2 * fs.EPS * phi) / (2 * phi * (1 + fs.EPS * phi))

    def dM(self, dB=None, dB1=None, dc_rel=0.0):
        B, B1 = self.F[:, 0], self.F[:, 1]
        dB = (np.zeros_like(B) if dB is None else dB) + dc_rel * B
        dB1 = (np.zeros_like(B) if dB1 is None else dB1) + dc_rel * B1
        dA = np.zeros((len(B), 4, 4))

        dA[:, 2, 1] = -0.5 * dB1; dA[:, 2, 3] = -dB; dA[:, 3, 0] = 0.5 * dB1; dA[:, 3, 2] = dB
        dA *= self.c
        return np.tensordot(self.w, np.matmul(np.matmul(self.Mback, dA), self.Mn), 1)


MONO = [(i, j, k, l) for i in range(4) for j in range(4) for k in range(4) for l in range(4)
        if i + j + k + l <= 3]


def _monos(X):
    return np.stack([X[:, 0] ** i * X[:, 1] ** j * X[:, 2] ** k * X[:, 3] ** l for i, j, k, l in MONO], 1)


def cubic_map(seg, scale=(2e-6, 2e-6, 1e-2, 1e-2), kicks=(), lin=None):
    """Full map z_a -> z_b to third order as polynomial in the start state (incl. kicks):
    returns (monomials, coefficients (35, 4)) in physical units."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (80, 4)); X[0] = 0
    s0 = X * np.array(scale)
    out = seg.aberration(s0, kicks)
    coef, *_ = np.linalg.lstsq(_monos(X), out, rcond=None)
    sc = np.array([np.prod(np.array(scale) ** np.array(m)) for m in MONO])
    return MONO, coef / sc[:, None]


def omega(st, params=None):
    """Source solid angle through the C2 aperture (paraxial, like the oracle): pi R^2 / |det M(src -> ap)[x, theta]|."""
    ap = dict(fs.D["apertures"]["c2_aperture"])
    p = (params or {}).get("c2_aperture", {})
    z_ap = p["z_mm"] * 1e-3 if "z_mm" in p else ap["z"]
    R = (p["diameter_um"] * 1e-6 if "diameter_um" in p else ap["diameter"]) / 2
    seg = Segment(st, fs.Z0, z_ap)
    M = seg.Mab @ st.M0
    return np.pi * R * R / abs(np.linalg.det(M[:2, 2:]))


class Column:

    def __init__(self, params=None, lens=None, deflector=None, dE=0.0):
        self.params = params or {}
        self.st = fs.Setting(params, lens, deflector, dE)
        out = np.empty(42); fs._run_nb(*fs.encode(self.st), out)
        self.lin = fs.decode(out)
        self._seg = None

    @property
    def seg(self):
        if self._seg is None:
            self._seg = Segment(self.st, fs.ZSPEC, fs.ZCAM)
        return self._seg

    def cubic(self, scale=(2e-6, 2e-6, 1e-2, 1e-2)):
        return cubic_map(self.seg, scale)

    def trace(self, s_spec, iters=5):
        """Camera states of rays starting at the specimen (lab states (K, 4), relative to the axis)."""
        s_spec = np.atleast_2d(s_spec)
        kicks = [k for k in self.st.kicks if fs.ZSPEC <= k[0] < fs.ZCAM]
        lin = s_spec @ self.seg.Mab.T
        for zk, kv in kicks:                                   # linear part of the kicks
            d = np.zeros(4); d[2:] = kv
            lin = lin + self.seg.Mab @ np.linalg.solve(self.seg._M_at(zk), d)
        return lin + self.seg.trace(s_spec, kicks, iters)

    def cam_offset(self, iters=4):
        """Camera position of the axis ray from the source incl. the nonlinear effect of large kicks."""
        seg = Segment(self.st, fs.Z0, fs.ZCAM)
        kicks = [k for k in self.st.kicks if k[0] >= fs.Z0]
        return self.lin["cam_offset"] + seg.trace(self.st.s0[None], kicks, iters)[0, :2]

    def dM_dE(self):
        return self.seg.dM(dc_rel=self.seg.dc_rel_dE())

    def dM_dp(self, lens_name, kind):
        """d spec_to_cam / d parameter: kind gain (per unit gain), z or a (per metre)."""
        i = fs.LENSES.index(lens_name)
        dB, dB1 = self.seg.lens_dfield(i, kind)
        if kind == "gain":
            g = self.params.get(lens_name, {}).get("gain", 1.0)
            dB, dB1 = dB / g, dB1 / g
        return self.seg.dM(dB, dB1) + self.seg.edge_dM(i, kind)

    _omega0 = None

    def current(self):
        if Column._omega0 is None:
            Column._omega0 = omega(fs.Setting())
        return omega(self.st, self.params) / Column._omega0


def _spec_state(col, iters=4):
    """Nonlinear state of the axis ray (from the source, incl. all kicks) at the specimen."""
    seg = Segment(col.st, fs.Z0, fs.ZSPEC)
    kicks = [k for k in col.st.kicks if fs.Z0 <= k[0] < fs.ZSPEC]
    return col.lin["spec_offset"] + seg.trace(col.st.s0[None], kicks, iters)[0]


def spec_to_cam_local(col, eps=(1e-8, 1e-8, 1e-5, 1e-5), iters=4):
    s_ref = _spec_state(col, iters)
    E = np.diag(eps)
    S = np.vstack([s_ref + E, s_ref - E, s_ref[None]])
    Y = col.trace(S, iters)
    J = ((Y[:4] - Y[4:8]) / (2 * np.array(eps))[:, None]).T
    return J, Y[8]


Column.spec_state = _spec_state
Column.spec_to_cam_local = spec_to_cam_local


def poly_map(col, scale=(2e-6, 2e-6, 1e-2, 1e-2), deg=7, n=260, center=None, iters=5):
    center = np.zeros(4) if center is None else np.asarray(center, float)
    scale = np.asarray(scale, float)
    mono = [(i, j, k, l) for i in range(deg + 1) for j in range(deg + 1) for k in range(deg + 1)
            for l in range(deg + 1) if i + j + k + l <= deg]
    E = np.array(mono)
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (max(n, 2 * len(mono)), 4))
    Y = col.trace(center + X * scale, iters)
    V = np.prod(X[:, None, :] ** E[None], -1)
    coef, *_ = np.linalg.lstsq(V, Y, rcond=None)

    def f(S):
        Xs = np.ascontiguousarray((np.atleast_2d(S) - center) / scale)
        out = np.empty((Xs.shape[0], 4))
        _poly_eval(Xs, E.astype(np.int64), np.ascontiguousarray(coef), deg, out)
        return out
    f.coef, f.mono = coef, mono
    return f


Column.poly_map = poly_map


@nb.njit(cache=True, fastmath=True, parallel=True)
def _poly_eval(X, E, C, deg, out):
    for k in nb.prange(X.shape[0]):
        pw = np.empty((4, deg + 1))
        for v in range(4):
            pw[v, 0] = 1.0
            for e in range(1, deg + 1):
                pw[v, e] = pw[v, e - 1] * X[k, v]
        for i in range(4):
            out[k, i] = 0.0
        for m in range(E.shape[0]):
            t = pw[0, E[m, 0]] * pw[1, E[m, 1]] * pw[2, E[m, 2]] * pw[3, E[m, 3]]
            for i in range(4):
                out[k, i] += C[m, i] * t
