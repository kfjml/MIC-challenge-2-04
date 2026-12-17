from functools import lru_cache

import numpy as np

from experimental import bragg_anchor as anchor, seven

eu = anchor.eu
NAMES = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
BDU = anchor.BDU
KICK, REF = 4., anchor.BARE_KICK


def setting(name, drive=None):
    """Isolate an UP branch with the condensers off. P2 needs a larger spot."""
    if name not in NAMES:
        raise ValueError("Expected an isolated downstream relay")
    if drive is None:
        drive = 1.3 if name == NAMES[-1] else .8
    return dict(lens={**anchor.ZERO, name: drive}, deflector={BDU: (KICK, 0.)},
                down=[], kind="s1_tilted", use_finite=True, use_radius=True)


@lru_cache(maxsize=1)
def source():
    """Source basis just after acceleration, all condensers off."""
    L = np.zeros((eu.fs.NL, 5))
    return np.array([eu._rk4_par_seg(L, eu.PHI0, eu.STEPS, eu.Z_CUT, r, p,
                                     eu.Z_CONST, .04, 40., .004)
                     for r, p in ((eu._RA_CUT, eu._RAP_CUT),
                                  (eu._RB_CUT, eu._RBP_CUT))]).T


def incident(ap_z, distance, reference, kick=KICK, ref=REF):
    """Return intercepts and slopes extrapolated to the detector [m, rad]."""
    alpha, beta = np.array([1., ap_z-eu.Z_CONST]) @ source()
    disc = eu.RAP_NOM*(eu._DISC9_U[:, 0]+1j*eu._DISC9_U[:, 1])
    s = np.r_[np.zeros(9), eu.SIG_S_NOM*np.array([1., -1., 1j, -1j])]
    p = (np.r_[disc, np.zeros(4)]-alpha*s)/beta
    r, p = source() @ np.array([s, p])


    slope = reference*(kick/ref)/distance
    return r + (eu.Z_CAM-eu.Z_CONST)*p + distance*slope, p + slope


def invert(name, beam, obs, drive):
    x, p = beam
    D = (x[0]/p[0]).real
    ratio = complex(*obs[:2])/p[0]
    lens = eu.fs.D["lenses"][name]
    nominal = seven.lens_phase(name, drive, 1e3*lens["a"], 1.)
    phase = nominal + .5*np.angle(np.exp(2j*(np.angle(ratio)-nominal)))
    if not .5*nominal < phase < 1.6*nominal:
        raise ValueError("Phase outside the relay prior")
    H = (ratio*np.exp(-1j*phase)).real
    A, B, C = seven._linear(phase)

    def norm2(y):
        return np.exp(2*seven._moments(y)[2])

    u, v = x-D*p, H*p
    a, c = norm2(u), norm2(v)
    b = .5*(norm2(u+v)-a-c)
    disc = b*b-a*(c-np.exp(2*obs[2]))
    if disc <= 0 or a <= 0 or abs(C) < 1.e-10:
        raise ValueError("Unresolved radius")
    candidates = []
    for U in ((-b+np.sqrt(disc))/a, (-b-np.sqrt(disc))/a):
        q = (U-A)/C
        if abs(B-q*q*C) < 1.e-10:
            continue
        width = (H-U*D)/(B-q*q*C)
        if width <= 0:
            continue
        pos = eu.Z_CAM-q*width
        gain = phase/seven.lens_phase(name, drive, 1e3*width, 1.)
        score = ((pos-lens["z"])/.002)**2 + ((width/lens["a"]-1)/.15)**2 + ((gain-1)/.05)**2
        candidates.append((score, np.array([1e3*pos, 1e3*width, gain])))
    if not candidates:
        raise ValueError("No positive half-width")
    return min(candidates, key=lambda pair: pair[0])[1]


def predict(name, beam, params, order, drive):
    z, width, gain = params
    a, d = width*1e-3, eu.Z_CAM-z*1e-3
    phase = seven.lens_phase(name, drive, width, gain)
    x, p = beam
    y, v = seven.ul.transfer(phase, (x-d*p)/a, p, order)
    return np.array(seven._moments(a*y+d*v))


def recover(name, obs, bare, distance, ap_z, px, *, drive=None, kick=KICK,
            ref=REF, corrections=4, half=np.inf):
    if drive is None:
        drive = setting(name)["lens"][name]
    obs = np.asarray(obs, float)
    if np.ndim(bare):
        bare = complex(*bare[:2])
    if (obs.shape != (3,) or not np.isfinite(obs).all() or
            not np.isfinite([bare, distance, ap_z, px, drive, kick, ref]).all() or
            min(abs(bare), distance, ap_z, px, drive, kick, ref) <= 0 or
            np.exp(obs[2]) <= 2*px or np.max(abs(obs[:2]))+np.exp(obs[2]) >= half):
        raise ValueError("Expected a visible relay, reference and valid distances")
    beam = incident(ap_z, distance, bare, kick, ref)
    seed = obs.copy()
    seed[2] = .5*np.log(np.exp(2*obs[2])-px*px/3)
    params = invert(name, beam, seed, drive)
    for _ in range(corrections):
        linear = predict(name, beam, params, 1, drive)
        nonlinear = predict(name, beam, params, 7, drive)
        measured = anchor.ns.pixel_moments(nonlinear[None], px)[0]
        params = invert(name, beam, obs-(measured-linear), drive)
    return params


def _read(blanks, lens, command, kind):
    for row in blanks:
        st = row["setting"]
        if (row["kind"] == kind and not st["down"] and st["lens"] == lens
                and st["deflector"] == command and row.get("blank") is not None):
            return row
    raise ValueError(f"Missing {kind} for relay calibration")


def extend(spec, seed, blanks):
    cols = {s[:2]: i for i, s in enumerate(spec)}
    center, sigma, low, high = np.array([s[2:6] for s in spec]).T
    x = center+sigma*seed
    distance = eu.Z_CAM-x[cols[(BDU, "z_mm")]]*1.e-3
    ap_z = x[cols[("c2_aperture", "z_mm")]]*1.e-3
    bare = _read(blanks, anchor.BASE, {BDU: (REF, 0.)}, "s1_defl")["blank"]
    result = seed.copy()
    for name in NAMES:
        st = setting(name)
        row = _read(blanks, st["lens"], st["deflector"], st["kind"])
        if not row.get("use_radius", True):
            raise ValueError(f"Missing radius for {name}")
        pos, width, gain = recover(name, row["blank"], bare, distance, ap_z,
                                   row["px"], half=row["half"])
        indices = [cols[(name, k)] for k in ("z_mm", "half_width_mm", "gain")]
        values = np.array([pos, width, gain/(1+x[cols[(name, "hysteresis")]])])
        z = (values-center[indices])/sigma[indices]


        if not np.all(np.abs(z) <= [6., 3., 3.]):
            raise ValueError(f"Implausible single-tilt solution for {name}")
        result[indices] = np.clip(z, low[indices], high[indices])
    return result
