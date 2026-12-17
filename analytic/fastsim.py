import math
from pathlib import Path

import numba as nb
import numpy as np

import design

# Numba freezes detector and optics constants in compiled functions. Isolate
# binaries from profiles built with different public instrument data.
_cache_root = nb.config.CACHE_DIR or str(design.ROOT / "runs/numba")
nb.config.CACHE_DIR = str(Path(_cache_root) / design.CACHE.stem)

# Constants and axial field convention follow EDMORE/vendor/emtwin/emtwin/RaySim.py (Apache-2.0).
Q_E, M_E, C_L = 1.602176634e-19, 9.1093837015e-31, 299792458.0
EPS = Q_E / (2 * M_E * C_L ** 2)
ETA = math.sqrt(Q_E / (2 * M_E))
D = design.load()
LENSES, DEFLECTORS = design.LENSES, design.DEFLECTORS
NL, ND = len(LENSES), len(DEFLECTORS)
Z0, ZSPEC, ZCAM = D["z_start"], D["z_spec"], D["z_cam"]
M_GUN = np.array(D["M_source_to_start"])
dM_GUN = np.array(D["dM_source_to_start_dE"])
LEN_DEFL = np.array([D["deflectors"][n]["length"] for n in DEFLECTORS])
TAIL_Z, TAIL_CM = np.array(D["tail_z"]), np.array(D["tail_cm"])     # C1 tail inside the accelerator
TAIL_G = np.array(D["tail_G"])                                      # accelerator fundamental rays there
_TK = np.einsum("ni,nj->nij", np.linalg.inv(TAIL_G)[:, :, 1], TAIL_G[:, 0, :])   # G^-1 [[0,0],[1,0]] G
_TW = np.r_[np.diff(TAIL_Z), 0.0] * 0.5 + np.r_[0.0, np.diff(TAIL_Z)] * 0.5     # trapezoid weights
GUN_RESP = np.array(D["gun_deflector_response"])                    # state at Z0 per tesla (bx, by)


@nb.njit(cache=True, fastmath=True)
def _B(z, L):
    """Axial field: L rows [z0, a, Bn, g, K] (Bn = B0 / (1 - g))."""
    s = 0.0
    for i in range(L.shape[0]):
        if L[i, 2] == 0.0:
            continue
        zeta = (z - L[i, 0]) / L[i, 1]
        if abs(zeta) < L[i, 4]:
            s += L[i, 2] * (1.0 / (1.0 + zeta * zeta) - L[i, 3])
    return s


@nb.njit(cache=True, fastmath=True)
def _B_arr(zs, L):
    out = np.empty(zs.shape[0])
    for k in range(zs.shape[0]):
        out[k] = _B(zs[k], L)
    return out


@nb.njit(cache=True, fastmath=True)
def _step_len(z, L, c2, hmin, hmax, kfrac):
    """Local step: resolve the field shape (a / 40 near a lens centre, growing with distance) and the
    oscillation (h sqrt(q) <= kfrac)."""
    h = hmax
    for i in range(L.shape[0]):
        if L[i, 2] == 0.0:
            continue
        zeta = (z - L[i, 0]) / L[i, 1]
        if abs(zeta) < L[i, 4] + 1.0:
            hi = L[i, 1] * (1.0 + zeta * zeta) / 40.0
            if hi < h:
                h = hi
    b = _B(z, L)
    qs = math.sqrt(c2) * abs(b)                     # sqrt(q)
    if qs > 0.0 and kfrac / qs < h:
        h = kfrac / qs
    return max(h, hmin)


@nb.njit(cache=True, fastmath=True)
def _expm2(o11, o12, o21):
    """exp of the traceless 2x2 [[o11, o12], [o21, -o11]] (closed form)."""
    r2 = o11 * o11 + o12 * o21
    if r2 > 1e-30:
        r = math.sqrt(r2); ch = math.cosh(r); sh = math.sinh(r) / r
    elif r2 < -1e-30:
        r = math.sqrt(-r2); ch = math.cos(r); sh = math.sin(r) / r
    else:
        ch = 1.0 + 0.5 * r2; sh = 1.0 + r2 / 6.0
    return ch + sh * o11, sh * o12, sh * o21, ch - sh * o11


@nb.njit(cache=True, fastmath=True)
def _propagate(L, c2, zs, out):
    g11, g12, g21, g22 = 1.0, 0.0, 0.0, 1.0
    out[0, 0, 0] = 1.0; out[0, 0, 1] = 0.0; out[0, 1, 0] = 0.0; out[0, 1, 1] = 1.0
    c1, cc2 = 0.5 - math.sqrt(3.0) / 6.0, 0.5 + math.sqrt(3.0) / 6.0
    s3 = math.sqrt(3.0) / 12.0
    z = zs[0]
    for k in range(1, zs.shape[0]):
        zt = zs[k]
        while z < zt:
            h = _step_len(z, L, c2, 1e-6, 2e-3, 0.08)
            if z + h > zt:
                h = zt - z
            b1 = _B(z + c1 * h, L); b2 = _B(z + cc2 * h, L)
            q1 = c2 * b1 * b1; q2 = c2 * b2 * b2
            o11 = s3 * h * h * (q2 - q1)
            o12 = h
            o21 = -0.5 * h * (q1 + q2)
            e11, e12, e21, e22 = _expm2(o11, o12, o21)
            n11 = e11 * g11 + e12 * g21; n12 = e11 * g12 + e12 * g22
            n21 = e21 * g11 + e22 * g21; n22 = e21 * g12 + e22 * g22
            g11, g12, g21, g22 = n11, n12, n21, n22
            z += h
        out[k, 0, 0] = g11; out[k, 0, 1] = g12; out[k, 1, 0] = g21; out[k, 1, 1] = g22


@nb.njit(cache=True, parallel=True)
def _propagate_batch(Ls, c2s, zss, outs):
    for i in nb.prange(Ls.shape[0]):
        _propagate(Ls[i], c2s[i], zss[i], outs[i])


def _R(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s], [s, c]])


_J = np.array([[0.0, -1.0], [1.0, 0.0]])


class Setting:
    """One column (params) under one set of commands: field table, constants, kicks."""

    def __init__(self, params=None, lens=None, deflector=None, dE=0.0):
        params, lens, deflector = params or {}, lens or {}, deflector or {}
        phi = D["phi"] + dE
        self.cm = ETA / math.sqrt(phi * (1 + EPS * phi))
        self.c2 = 0.25 * self.cm * self.cm
        self.dE = dE
        L = np.zeros((NL, 5))
        for i, n in enumerate(LENSES):
            d, p = D["lenses"][n], params.get(n, {})
            g = 1.0 / (1.0 + d["K"] ** 2)
            B0 = d["B0"] * lens.get(n, 1.0) * p.get("gain", 1.0)
            L[i] = [p["z_mm"] * 1e-3 if "z_mm" in p else d["z"],
                    p["half_width_mm"] * 1e-3 if "half_width_mm" in p else d["a"], B0 / (1 - g), g, d["K"]]
        self.L = L
        self.kicks = []
        self.s_gun = np.zeros(4)
        for j, n in enumerate(DEFLECTORS):
            d, p = D["deflectors"][n], params.get(n, {})
            z = p["z_mm"] * 1e-3 if "z_mm" in p else d["z"]
            gain = p.get("gain_mT_per_unit", 0.1) * 1e-3
            rot = math.radians(p.get("rotation_deg", 0.0))
            x, y = deflector.get(n, (0.0, 0.0))
            if n == "gun_deflector":
                self.s_gun = GUN_RESP @ (gain * (_R(rot) @ np.array([x, y], float)))
                continue
            if x or y:
                self.kicks.append((z, self.cm * LEN_DEFL[j] * (gain * (_R(rot) @ np.array([x, y], float)))))

        kz = sorted(k[0] for k in self.kicks if k[0] >= Z0)
        self.zs = np.array(sorted(set([Z0, ZSPEC, ZCAM] + kz)))

    _M0 = None

    def _gun(self):

        Bt = _B_arr(TAIL_Z, self.L)
        f = 0.5 * TAIL_CM * Bt
        th = float(_TW @ f)


        q = (0.5 * TAIL_CM * Bt) ** 2
        dG = -TAIL_G[-1] @ np.tensordot(_TW * q, _TK, 1)
        self.dM_tail = np.kron(dG, np.eye(2))
        R = _R(th)
        T = np.block([[R, np.zeros((2, 2))], [self.chip(Z0) * R @ _J, R]])
        self.M0_ = T @ (M_GUN + self.dE * dM_GUN + self.dM_tail)
        self.s0_ = T @ self.s_gun
        self._M0 = self.M0_

    @property
    def M0(self):
        if self._M0 is None:
            self._gun()
        return self._M0

    @property
    def s0(self):
        if self._M0 is None:
            self._gun()
        return self.s0_

    def chi(self, z1, z2):
        """Larmor rotation z1 -> z2 (closed form, truncated bells)."""
        t = 0.0
        for z0, a, Bn, g, K in self.L:
            if Bn == 0.0:
                continue
            lo, hi = max((z1 - z0) / a, -K), min((z2 - z0) / a, K)
            if hi > lo:
                t += Bn * a * (math.atan(hi) - math.atan(lo) - g * (hi - lo))
        return 0.5 * self.cm * t

    def chip(self, z):
        return 0.5 * self.cm * float(_B(z, self.L))

    def finish(self, G):
        """Lab-frame results from the Larmor-frame matrices G(z_k <- Z0) at the planes self.zs."""
        idx = {round(z, 12): k for k, z in enumerate(self.zs)}

        def lab(z1, z2):
            G1, G2 = G[idx[round(z1, 12)]], G[idx[round(z2, 12)]]
            Gr = G2 @ np.linalg.inv(G1)
            W = np.kron(Gr, np.eye(2))
            th = self.chi(z1, z2)
            T2 = np.block([[_R(th), np.zeros((2, 2))], [self.chip(z2) * _R(th) @ _J, _R(th)]])
            T1i = np.block([[np.eye(2), np.zeros((2, 2))], [-self.chip(z1) * _J, np.eye(2)]])
            return T2 @ W @ T1i
        S2C = lab(ZSPEC, ZCAM)
        S0S = lab(Z0, ZSPEC) @ self.M0
        M = S2C @ S0S
        A_eff = M[:2, 2:] @ np.linalg.inv(S0S[:2, 2:])

        s, z = self.s0.copy(), Z0
        spec = None
        for zk, kick in sorted([k for k in self.kicks if k[0] >= Z0], key=lambda k: k[0]):
            if zk > ZSPEC and spec is None:
                s = lab(z, ZSPEC) @ s; z = ZSPEC; spec = s.copy()
            s = lab(z, zk) @ s
            s[2:] += kick
            z = zk
        if spec is None:
            s = lab(z, ZSPEC) @ s; z = ZSPEC; spec = s.copy()
        s = lab(z, ZCAM) @ s
        return dict(spec_to_cam=S2C, source_to_spec=S0S, effective_A=A_eff, cam_offset=s[:2], spec_offset=spec)


class FastColumn:
    def run(self, params=None, lens=None, deflector=None, dE=0.0):
        st = Setting(params, lens, deflector, dE)
        G = np.empty((len(st.zs), 2, 2))
        _propagate(st.L, st.c2, st.zs, G)
        return st.finish(G)

    def run_batch(self, jobs):
        sts = [Setting(*j) for j in jobs]
        nz = max(len(s.zs) for s in sts)
        Ls = np.stack([s.L for s in sts])
        c2s = np.array([s.c2 for s in sts])
        zss = np.empty((len(sts), nz))
        for i, s in enumerate(sts):
            zss[i, :len(s.zs)] = s.zs
            zss[i, len(s.zs):] = s.zs[-1]                 # pad: zero-length steps
        outs = np.empty((len(sts), nz, 2, 2))
        _propagate_batch(Ls, c2s, zss, outs)
        return [s.finish(outs[i, :len(s.zs)]) for i, s in enumerate(sts)]

    def core_batch(self, jobs):
        """Only the numba core (for timing): Larmor matrices at the planes."""
        sts = [Setting(*j) for j in jobs]
        Ls = np.stack([s.L for s in sts]); c2s = np.array([s.c2 for s in sts])
        zss = np.stack([np.array([Z0, ZSPEC, ZCAM])] * len(sts))
        outs = np.empty((len(sts), 3, 2, 2))
        _propagate_batch(Ls, c2s, zss, outs)
        return outs


_TG_END = np.ascontiguousarray(TAIL_G[-1])
_MG = np.ascontiguousarray(M_GUN); _dMG = np.ascontiguousarray(dM_GUN)
_TZ, _TC = np.ascontiguousarray(TAIL_Z), np.ascontiguousarray(TAIL_CM)
_TKc, _TWc = np.ascontiguousarray(_TK), np.ascontiguousarray(_TW)


@nb.njit(cache=True, fastmath=True)
def _chi_nb(L, cm, z1, z2):
    t = 0.0
    for i in range(L.shape[0]):
        Bn = L[i, 2]
        if Bn == 0.0:
            continue
        z0, a, g, K = L[i, 0], L[i, 1], L[i, 3], L[i, 4]
        lo = max((z1 - z0) / a, -K); hi = min((z2 - z0) / a, K)
        if hi > lo:
            t += Bn * a * (math.atan(hi) - math.atan(lo) - g * (hi - lo))
    return 0.5 * cm * t


@nb.njit(cache=True, fastmath=True)
def _lab_nb(L, cm, G, zs, z1, z2):
    """Lab 4x4 map z1 -> z2 from the Larmor matrices G at the planes zs."""
    i1 = 0; i2 = 0
    for k in range(zs.shape[0]):
        if zs[k] == z1:
            i1 = k
        if zs[k] == z2:
            i2 = k
    a, b, c, d = G[i1, 0, 0], G[i1, 0, 1], G[i1, 1, 0], G[i1, 1, 1]
    det = a * d - b * c
    ia, ib, ic, id_ = d / det, -b / det, -c / det, a / det
    r11 = G[i2, 0, 0] * ia + G[i2, 0, 1] * ic; r12 = G[i2, 0, 0] * ib + G[i2, 0, 1] * id_
    r21 = G[i2, 1, 0] * ia + G[i2, 1, 1] * ic; r22 = G[i2, 1, 0] * ib + G[i2, 1, 1] * id_
    th = _chi_nb(L, cm, z1, z2)
    k1 = 0.5 * cm * _B(z1, L); k2 = 0.5 * cm * _B(z2, L)
    cs, sn = math.cos(th), math.sin(th)
    R = np.array([[cs, -sn], [sn, cs]])
    RJ = np.array([[-sn, -cs], [cs, -sn]])                  # R @ J
    W = np.zeros((4, 4))
    for p in range(2):
        W[p, p] = r11; W[p, 2 + p] = r12; W[2 + p, p] = r21; W[2 + p, 2 + p] = r22
    T2 = np.zeros((4, 4)); T2[:2, :2] = R; T2[2:, 2:] = R; T2[2:, :2] = k2 * RJ
    T1i = np.eye(4); T1i[2, 1] = k1; T1i[3, 0] = -k1         # -k1 J
    return T2 @ W @ T1i


@nb.njit(cache=True, fastmath=True)
def _source_map_nb(L, cm, dE):

    th = 0.0
    dG11 = 0.0; dG12 = 0.0; dG21 = 0.0; dG22 = 0.0
    for n in range(_TZ.shape[0]):
        f = 0.5 * _TC[n] * _B(_TZ[n], L)
        th += _TWc[n] * f
        wq = _TWc[n] * f * f
        dG11 += wq * _TKc[n, 0, 0]; dG12 += wq * _TKc[n, 0, 1]; dG21 += wq * _TKc[n, 1, 0]; dG22 += wq * _TKc[n, 1, 1]
    E = _TG_END
    g11 = -(E[0, 0] * dG11 + E[0, 1] * dG21); g12 = -(E[0, 0] * dG12 + E[0, 1] * dG22)
    g21 = -(E[1, 0] * dG11 + E[1, 1] * dG21); g22 = -(E[1, 0] * dG12 + E[1, 1] * dG22)
    Mg = _MG + dE * _dMG
    for p in range(2):
        Mg[p, p] += g11; Mg[p, 2 + p] += g12; Mg[2 + p, p] += g21; Mg[2 + p, 2 + p] += g22
    cs, sn = math.cos(th), math.sin(th)
    k0 = 0.5 * cm * _B(Z0, L)
    T = np.zeros((4, 4)); T[0, 0] = cs; T[0, 1] = -sn; T[1, 0] = sn; T[1, 1] = cs
    T[2, 2] = cs; T[2, 3] = -sn; T[3, 2] = sn; T[3, 3] = cs
    T[2, 0] = -k0 * sn; T[2, 1] = -k0 * cs; T[3, 0] = k0 * cs; T[3, 1] = -k0 * sn
    M0 = T @ Mg
    return T, M0


@nb.njit(cache=True, fastmath=True)
def _run_nb(L, c2, cm, dE, kz, kv, nk, s_gun, out):
    """Block 1 completely in numba. out (42,): spec_to_cam (16), source_to_spec (16), cam_offset (2),
    spec_offset (4), effective_A (4)."""

    zs_l = np.empty(3 + nk); zs_l[0] = Z0; zs_l[1] = ZSPEC; zs_l[2] = ZCAM
    m = 3
    for j in range(nk):
        if kz[j] >= Z0:
            zs_l[m] = kz[j]; m += 1
    zs = np.unique(zs_l[:m])
    G = np.empty((zs.shape[0], 2, 2))
    _propagate(L, c2, zs, G)
    T, M0 = _source_map_nb(L, cm, dE)
    s = T @ s_gun
    S2C = _lab_nb(L, cm, G, zs, ZSPEC, ZCAM)
    S0S = _lab_nb(L, cm, G, zs, Z0, ZSPEC) @ M0
    Mt = S2C @ S0S
    a, b, c, d = S0S[0, 2], S0S[0, 3], S0S[1, 2], S0S[1, 3]
    det = a * d - b * c
    A = np.ascontiguousarray(Mt[:2, 2:]) @ np.array([[d / det, -b / det], [-c / det, a / det]])

    order = np.argsort(kz[:nk])
    z = Z0; have_spec = False; spec = np.zeros(4)
    for jj in range(nk):
        j = order[jj]
        if kz[j] < Z0:
            continue
        if kz[j] > ZSPEC and not have_spec:
            s = _lab_nb(L, cm, G, zs, z, ZSPEC) @ s; z = ZSPEC; spec = s.copy(); have_spec = True
        s = _lab_nb(L, cm, G, zs, z, kz[j]) @ s
        s[2] += kv[j, 0]; s[3] += kv[j, 1]
        z = kz[j]
    if not have_spec:
        s = _lab_nb(L, cm, G, zs, z, ZSPEC) @ s; z = ZSPEC; spec = s.copy()
    s = _lab_nb(L, cm, G, zs, z, ZCAM) @ s
    out[0:16] = S2C.ravel(); out[16:32] = S0S.ravel(); out[32:34] = s[:2]; out[34:38] = spec; out[38:42] = A.ravel()


@nb.njit(cache=True, parallel=True)
def _run_batch_nb(Ls, c2s, cms, dEs, kzs, kvs, nks, sguns, outs):
    for i in nb.prange(Ls.shape[0]):
        _run_nb(Ls[i], c2s[i], cms[i], dEs[i], kzs[i], kvs[i], nks[i], sguns[i], outs[i])


def encode(st):
    """Setting -> numba arrays."""
    kz = np.full(ND, ZCAM); kv = np.zeros((ND, 2))
    for j, (z, v) in enumerate(st.kicks):
        kz[j] = z; kv[j] = v
    return st.L, st.c2, st.cm, st.dE, kz, kv, len(st.kicks), st.s_gun


def decode(o):
    return dict(spec_to_cam=o[0:16].reshape(4, 4), source_to_spec=o[16:32].reshape(4, 4), cam_offset=o[32:34],
                spec_offset=o[34:38], effective_A=o[38:42].reshape(2, 2))


def _run_fast(self, params=None, lens=None, deflector=None, dE=0.0):
    out = np.empty(42)
    _run_nb(*encode(Setting(params, lens, deflector, dE)), out)
    return decode(out)


def _run_batch_fast(self, jobs):
    enc = [encode(Setting(*j)) for j in jobs]
    Ls = np.stack([e[0] for e in enc]); c2s = np.array([e[1] for e in enc]); cms = np.array([e[2] for e in enc])
    dEs = np.array([e[3] for e in enc]); kzs = np.stack([e[4] for e in enc]); kvs = np.stack([e[5] for e in enc])
    nks = np.array([e[6] for e in enc]); sg = np.stack([e[7] for e in enc])
    outs = np.empty((len(jobs), 42))
    _run_batch_nb(Ls, c2s, cms, dEs, kzs, kvs, nks, sg, outs)
    return [decode(o) for o in outs]


FastColumn.run_python = FastColumn.run
FastColumn.run = _run_fast
FastColumn.run_batch = _run_batch_fast
FastColumn.run_arrays = staticmethod(_run_batch_nb)
