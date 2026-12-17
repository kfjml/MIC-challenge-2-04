"""Objective depth and width from one weak diffraction probe and Stage 1 blanks."""
import numpy as np

from pipeline.v2 import exact_upstream as eu
from pipeline.v2 import nonlinear_spots as ns

OBJ = "objective_lens"
LENS = eu.fs.D["lenses"][OBJ]
K = LENS["K"]
G = 1 / (1 + K*K)
DRIVE = .12

SINGLE_TILT_C2 = .90
TILTS = (.45, .8)
ZERO = dict.fromkeys(eu.fs.LENSES, 0.)
BASE = {**ZERO, "c1_lens": 1., "c2_lens": 1.}
BDU = "beam_deflector_upper"
BARE_KICK = 6.
TILT_KICK = .5
ISOLATED_KICK = 1.


def F(t):
    return np.arctan(t) - G*t


NOMINAL = eu.CM_NOM * LENS["B0"] * LENS["a"] * F(K) / (1-G)
FULL_MIN = NOMINAL * .875 * 1.0005 * .625
FULL_MAX = NOMINAL * 1.125 * 1.005 * 1.375


def setting(*, c2=1.):


    return dict(lens={**ZERO, "c2_lens": c2, OBJ: DRIVE},
                deflector={}, down=[], kind="bragg")


def isolated_tilt():
    """Measure rotation, magnification and steering with the same exposure."""
    return dict(lens={**ZERO, OBJ: TILTS[0]}, deflector={BDU: (ISOLATED_KICK, 0.)},
                down=[], kind="s1_tilted", use_radius=True, use_finite=True)


def visible(spec, x, px, *, c2=1.):
    probes = [setting(c2=c2)]
    X = np.asarray(x)[None]
    chief = ns.bragg_from_spec(spec, X, probes, finite_cone=False)[0, 0]
    arm = ns.bragg_from_spec(spec, X, probes, finite_cone=True)[0, 0]
    beam = ns.spot_moments_from_spec(spec, X, probes, ld=32.)[0, 0]
    r = np.exp(beam[2])/px
    a, b = abs(chief)/px, abs(arm)/px
    return (95 <= a <= 355 and 95 <= b <= 355 and .8 <= r < .17*a
            and max(a, b) + 2.6*r < 440 and abs(arm-chief) <= .1*abs(chief))


def full_phase(steering, gap=.35):
    """Cancel the unknown coil rotation and the sign of the focusing coefficient."""
    steer = np.asarray(steering)
    if (not steer.ndim or steer.shape[-1] != 2 or not np.isfinite(steer).all()
            or np.any(steer == 0) or not 0 < gap*FULL_MAX < np.pi):
        raise ValueError("Invalid or ambiguous tilt pair")
    return np.mod(np.angle(steer[..., 1]/steer[..., 0]), np.pi)/gap


def single_phase(tilted, bare, drive=TILTS[0]):
    if (not 0 < drive*(FULL_MAX-FULL_MIN) < np.pi or not tilted or not bare
            or not np.isfinite([tilted, bare]).all()):
        raise ValueError("Invalid or ambiguous tilt reference")
    mid = .5*(FULL_MAX+FULL_MIN)
    delta = np.angle(tilted/bare)-drive*mid
    return mid + np.angle(np.exp(2j*delta))/(2*drive)


def partial_phase(angle, drive=DRIVE):
    if not 0 < drive*FULL_MAX < np.pi/2:
        raise ValueError("Ambiguous Bragg phase")
    mid = .5*drive*FULL_MAX
    return (mid + np.angle(np.exp(4j*(np.asarray(angle)-mid)))/4)/drive


def normalized_depth(fraction):
    """Return (objective z - specimen z)/half-width. Flag impossible data."""
    grid = np.linspace(-K, K, 20001)
    return np.interp((2*np.asarray(fraction)-1)*F(K), F(grid), grid,
                     left=np.nan, right=np.nan)


def _incident(spec, x, *, condensers=True):
    """One-axis covariance of (camera intercept, slope) with the objective off."""
    L, _, ap, _ = eu.encode_LD_batch(spec, x, [dict(lens=BASE if condensers else ZERO)])
    L = L[0]
    rays = np.array([eu._rk4_par_seg(L, eu.PHI0, eu.STEPS, eu.Z_CUT, r, p,
                                     eu.Z_CONST, .04, 40., .004)
                     for r, p in ((eu._RA_CUT, eu._RAP_CUT),
                                  (eu._RB_CUT, eu._RBP_CUT))]).T
    maps = np.empty((3, 2, 2))
    eu.fs._propagate(L, eu.C2_NOM, np.array([eu.Z_CONST, ap[0], eu.Z_CAM]), maps)
    alpha, beta = maps[1, 0] @ rays

    if abs(beta) < 1e-12:
        raise ValueError("Degenerate illumination at the aperture")
    factor = maps[2] @ rays @ np.array([[eu.SIG_S_NOM, 0.],
                                       [-alpha*eu.SIG_S_NOM/beta, eu.RAP_NOM/(2*beta)]])
    return factor @ factor.T


def _transfer(phase, start):
    """Dimensionless fundamental matrix from start to K at fixed full phase."""
    a = LENS["a"]
    field = phase/(eu.CM_NOM*a*F(K))
    lens = np.array([[0., a, field, G, K]])
    maps = np.empty((2, 2, 2))
    eu.fs._propagate(lens, eu.C2_NOM, np.array([start*a, K*a]), maps)
    return maps[1]*np.array([[1., 1/a], [a, 1.]])


def _matrix(phase):
    """Real dimensionless transfer referred to the centre on both sides."""
    back = np.array([[1., -K], [0., 1.]])
    m = back @ _transfer(phase, -K) @ back
    return m[0, 0], m[0, 1], m[1, 0]


def arm_transfer(q, phase, width):
    (A, B), (C, D) = _transfer(phase, -q)
    drift = eu.Z_CAM - eu.Z_SPEC - width*(K+q)
    return width*B + drift*D, width*(A-D) + drift*C


def joint_depth(q, full, width, angle, length):
    """Project the observed angle and log-length onto the weak-lens curve."""
    phase = DRIVE*full
    measured = DRIVE*partial_phase(angle)
    q = np.clip(q, -4., 4.)
    for _ in range(5):
        H, slope = arm_transfer(q, phase, width)
        alpha = phase*(F(K)+F(q))/(2*F(K))
        da = phase*(1/(1+q*q)-G)/(2*F(K))

        dl = slope/H
        step = (da*(measured-alpha) + dl*np.log(length/(H*ns.bragg_angle())))/(da*da+dl*dl)
        q = np.clip(q+step, -4., 4.)
        if abs(step) < 1.e-7:
            break
    return q


def radius_polynomial(cov, q, phase):
    A, B, C = _matrix(phase)
    S, a0 = eu.Z_CAM - eu.Z_SPEC, LENS["a"]
    v = np.array([[C*S, -C*S*S], [a0*(A-q*C), 2*a0*C*q*S],
                  [0., a0*a0*(B-C*q*q)]])
    weights = 4*v @ cov @ v.T
    return np.bincount(np.add.outer(np.arange(3), np.arange(3)).ravel(),
                       weights=weights.ravel())


def width_from_radii(cov, q, full, radii):
    """Rank physical roots for one illumination covariance. Width in m."""
    a0 = LENS["a"]
    equations, candidates = [], []
    for drive, radius2 in radii:
        coeff = radius_polynomial(cov, q, full*drive)
        coeff[2] -= a0*a0*radius2
        equations.append(coeff/(a0*a0*radius2))
        for root in np.polynomial.polynomial.polyroots(coeff):
            if abs(root.imag) < 1e-8 and .625 <= root.real <= 1.375:
                candidates.append(root.real)
    if not candidates:
        return None
    errors = np.array(equations) @ np.vander(candidates, 5, increasing=True).T
    scores = np.log1p((errors/.04)**2).sum(axis=0)
    return a0*candidates[np.argmin(scores)]


def width_from_tilts(q, full, tilted, bare, distance, *, drives=TILTS):
    a0, S = LENS["a"], eu.Z_CAM - eu.Z_SPEC
    if len(drives) not in (1, 2) or np.shape(tilted) != (len(drives),):
        raise ValueError("Expected one centroid per objective drive")
    phase = full*np.asarray(drives)
    A, B, C = np.array([_matrix(v) for v in phase]).T
    ratio = BARE_KICK/TILT_KICK
    h = distance*(ratio*np.asarray(tilted)/bare*np.exp(-1j*phase)).real
    p = a0*(B-C*q*q)
    r = distance*A + C*q*(2*S-distance) - h
    s = C*S*(distance-S)/a0
    if len(drives) == 1:


        p, r, s = p[0], r[0], s[0]
        disc = r*r-4*p*s
        if abs(s) <= abs(p)*1.375**2 or disc <= 0:
            return None
        t = -2*s/(r+np.copysign(np.sqrt(disc), r))
        return a0*t if .625 <= t <= 1.375 else None
    roots = np.polynomial.polynomial.polyroots([-s@s, -s@r, 0., p@r, p@p])
    candidates = [t.real for t in roots if abs(t.imag)<1e-8 and .625 <= t.real <= 1.375]
    if not candidates:
        return None
    return a0*min(candidates, key=lambda t: np.linalg.norm(p*t+r+s/t))


def coil_distance(q, full, width, tilted, bare):
    phase = full*TILTS[0]
    A, B, C = _matrix(phase)
    d = eu.Z_CAM - eu.Z_SPEC - q*width
    h = (BARE_KICK/ISOLATED_KICK * tilted/bare * np.exp(-1j*phase)).real
    denom = h-A-C*d/width
    if abs(denom) < 1.e-10:
        return None
    return (width*B-C*d*d/width)/denom


def _set_coil(trial, spec, distance, bare):
    """Translate the measured reference slope into a transverse momentum kick."""
    slope = bare/distance
    kick = slope/np.sqrt(1+abs(slope)**2)
    length = eu.fs.D["deflectors"][BDU]["length"]
    values = {"z_mm": 1.e3*(eu.Z_CAM-distance), "rotation_deg": np.angle(kick, deg=True),
              "gain_mT_per_unit": 1.e3*abs(kick)/(BARE_KICK*length*eu.CM_NOM)}
    for i, (name, key, center, sigma, lo, hi, *_) in enumerate(spec):
        if name == BDU:
            trial[i] = np.clip(values[key], center+lo*sigma, center+hi*sigma)


def starts(spec, z, blanks, bragg, *, require_scale=False, single_tilt=False, c2=1.,
           require_coil=False):
    expected = setting(c2=c2)["lens"]
    observation = next((r["bragg"] for r in bragg
                        if r["setting"]["lens"] == expected
                        and not r["setting"]["down"] and not r["setting"]["deflector"]), None)
    if observation is None:
        return []
    angle = observation["angle_mod_quarter"]
    steer, radii, bare = {}, [], None
    isolated = isolated_tilt()
    isolated_radius = isolated_centroid = None
    for row in blanks:
        st, obs = row["setting"], row.get("blank")
        u = st["lens"][OBJ]
        if obs is None or st["down"]:
            continue
        if single_tilt and np.max(np.abs(obs[:2])) + np.exp(obs[2]) >= row.get("half", np.inf):
            continue
        if (row["kind"] == "s1_tilted" and st["lens"] == isolated["lens"]
                and st["deflector"] == isolated["deflector"]
                and np.hypot(*obs[:2]) >= 3*row["px"]):

            isolated_centroid = complex(*obs[:2])
            steer[u] = isolated_centroid * (TILT_KICK/ISOLATED_KICK)
            if single_tilt and row.get("use_radius", True) and np.exp(obs[2]) > 8*row["px"]:
                isolated_radius = np.exp(2*obs[2]) - row["px"]**2/3
            continue
        if st["lens"] != {**BASE, OBJ: u}:
            continue
        if (row["kind"] == "s1_defl" and u == 0
                and st["deflector"] == {BDU: (BARE_KICK, 0.)}
                and np.hypot(*obs[:2]) >= 3*row["px"]):
            bare = complex(*obs[:2])
        if (row["kind"] == "s1_tilted" and u in TILTS
                and st["deflector"] == {BDU: (TILT_KICK, 0.)}
                and np.hypot(*obs[:2]) >= 3*row["px"]):
            steer[u] = complex(*obs[:2])
        if (row["kind"] == "s1_axial" and u > 0 and not st["deflector"]
                and row["use_radius"] and np.exp(obs[2]) > 8*row["px"]):
            radii.append((u, np.exp(2*obs[2]) - row["px"]**2/3))
    if single_tilt:
        if bare is None or TILTS[0] not in steer:
            return []
        drives = TILTS[:1]
        full = single_phase(steer[TILTS[0]], bare)
    else:
        if len(steer) != 2:
            return []
        drives = TILTS
        full = full_phase([steer[u] for u in drives])
    if not 0 < full <= FULL_MAX or (single_tilt and full < FULL_MIN):
        return []
    q = normalized_depth(partial_phase(angle)/full)
    if not np.isfinite(q):
        return []
    cols = {s[1]: i for i, s in enumerate(spec) if s[0] == OBJ}
    iz, iw, ig, ih = [cols[k] for k in ("z_mm", "half_width_mm", "gain", "hysteresis")]
    center, sigma, low, high = np.array([s[2:6] for s in spec]).T
    x = center + sigma*z
    out = []

    def add(trial, depth):
        trial[iz] = eu.Z_SPEC*1000 + depth*trial[iw]
        proposal = (trial-center)/sigma
        if np.all((low-1e-9 <= proposal) & (proposal <= high+1e-9)):
            out.append(np.clip(proposal, low, high))

    if not (require_scale or require_coil):
        add(x.copy(), q)


    if isolated_radius is not None:
        radii = [(TILTS[0], isolated_radius)]
    cov = _incident(spec, x, condensers=isolated_radius is None) if radii else None
    if require_coil and isolated_radius is None:
        return []
    if bare is not None:
        j = next(i for i, s in enumerate(spec) if s[:2] == (BDU, "z_mm"))

    def scale(depth):
        if radii:
            width = width_from_radii(cov, depth, full, radii)
            if width is not None:
                return width, True
        if bare is not None and not require_coil:
            return width_from_tilts(depth, full, [steer[u] for u in drives], bare,
                                    eu.Z_CAM - x[j]*1e-3, drives=drives), False
        return None, False

    width = scale(q)[0] or x[iw]*1e-3
    refined = joint_depth(q, full, width, angle, observation["length_m"])
    if not (require_scale or require_coil):
        add(x.copy(), refined)
    width, independent = scale(refined)
    if width is not None:
        trial = x.copy()
        trial[iw] = 1000*width
        trial[ig] = full*LENS["a"]/(NOMINAL*width*(1+x[ih]))
        if independent and isolated_radius is not None:
            distance = coil_distance(refined, full, width, isolated_centroid, bare)
            if distance is not None and np.isfinite(distance) and distance > 0:

                z_coil = (1.e3*(eu.Z_CAM-distance)-center[j])/sigma[j]
                if require_coil and not low[j]-.5 <= z_coil <= high[j]+.5:
                    return []
                _set_coil(trial, spec, distance, bare)
            elif require_coil:
                return []
        add(trial, refined)
    return out
