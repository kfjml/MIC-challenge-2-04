"""Experimental L1 inverse with four focused illumination probes and three steering probes."""
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from pipeline.v2 import level1 as m
from experimental import universal_lens as ul

eu = m.eu
LENSES = m.l1.L1_LENSES
COILS = m.l1.L1_DEFL
ZERO = dict.fromkeys(m.fs.LENSES, 0.)


def settings():
    probes = []
    for i, lens in enumerate(LENSES):
        illuminator = "mini_condenser" if i else "c3_lens"
        lenses = {**ZERO, lens: (1.15 if i < 3 else 1.8),
                  illuminator: (.69, 1.86, 1.74, 1.78)[i]}
        probes.append(dict(lens=lenses, deflector={"beam_deflector_upper": (2., 0.)},
                           down=[], kind="s1_tilted"))
    for coil in COILS:
        probes.append(dict(lens=ZERO.copy(), deflector={coil: (10., 0.)},
                           down=[], kind="s1_defl"))
    probes.append(dict(lens={**ZERO, LENSES[2]: .85},
                       deflector={COILS[0]: (3.5, 0.), COILS[1]: (0., 3.5)},
                       down=[], kind="s1_defl"))
    return probes


def spec():
    nom = {n: dict(z_mm=d["z"]*1000, half_width_mm=d["a"]*1000)
           for n,d in m.fs.D["lenses"].items()}
    nom.update({n: dict(z_mm=d["z"]*1000, gain_mT_per_unit=.1)
                for n,d in m.fs.D["deflectors"].items()})
    return m.l1.param_spec(nom)


@lru_cache(maxsize=1)
def incident():
    """Trace the known source to a field-free plane before each L1 probe."""
    from pipeline.v2 import level2 as l2
    inputs = []
    for i, st in enumerate(settings()[:5]):
        commands = {**st["lens"], **dict.fromkeys(LENSES, 0.)}
        kicks = st["deflector"] if i < 4 else {}
        L,D,z = eu.build_LD({}, commands, defl_cmd=kicks)

        def trace(rays, start, end, energy):
            l2._trace_dE_smooth(L, eu.PHI0, eu.STEPS, D, *rays, energy, start, end,
                                .04, 160., .05, .001)


        rays = np.array([[1.,0.],[0.,0.],[0.,1.],[0.,0.]])*1e-8
        trace(rays, 0., z, np.zeros(2))
        a,b = (rays[0]+1j*rays[1])/1e-8
        disc = eu.RAP_NOM*(eu._DISC9_U[:,0]+1j*eu._DISC9_U[:,1])
        s = np.r_[np.zeros(9), eu.SIG_S_NOM*np.array([1,-1,1j,-1j])]
        slope = (np.r_[disc,np.zeros(4)]-a*s)/b
        y = np.tile(np.array([s.real,s.imag,slope.real,slope.imag]),(1,2))
        trace(y, 0., eu.Z_SPEC, np.repeat([eu.DE_GL_ORACLE,-eu.DE_GL_ORACLE],13))
        y0 = (y[:,:13]+y[:,13:])/2
        delta = (y[:,0]-y[:,13])*(.5*eu.SIG_E_NOM/eu.DE_GL_ORACLE)
        y = np.column_stack([y0,y0[:,0]+delta,y0[:,0]-delta])

        end = .93 if i in (1,2,3) else eu.Z_SPEC
        if end > eu.Z_SPEC:
            trace(y, eu.Z_SPEC, end, np.r_[np.zeros(13), eu.SIG_E_NOM, -eu.SIG_E_NOM])
        p = y[2]+1j*y[3]
        inputs.append((y[0]+1j*y[1]+(eu.Z_CAM-end)*p, p))
    return inputs


def lens_phase(name, excitation, width_mm, gain):
    d = m.fs.D["lenses"][name]
    k = d["K"]
    g = 1/(1+k*k)
    return (eu.CM_NOM*d["B0"]*excitation*width_mm*1e-3*gain
            * (np.arctan(k)-g*k)/(1.-g))


def _lens(beam, i, excitation, params, order):
    pos, width, gain = params
    dist = eu.Z_CAM-pos*1e-3
    a = width*1e-3
    phase = lens_phase(LENSES[i], excitation, width, gain)
    x,p = beam
    y,v = ul.transfer(phase, (x-dist*p)/a, p, order)
    return a*y+dist*v


def _kick(beam, params, command):


    x,p = beam
    pos,gain,rotation = params
    tangent = p/np.sqrt(1+np.abs(p)**2)
    tangent += eu.CM_NOM*.01e-3*gain*np.exp(1j*np.deg2rad(rotation))*complex(*command)
    v = tangent/np.sqrt(1-np.abs(tangent)**2)
    return x+(eu.Z_CAM-pos*.001)*(v-p), v


def _moments(x):
    center = x[:9] @ eu._DISC9_W
    var = np.abs(x[:9]-center)**2 @ eu._DISC9_W
    center += .5*(x[9:13].sum()-4*x[0])
    var += .25*np.sum(np.abs(x[9::2]-x[10::2])**2)
    return center.real, center.imag, .5*np.log(2*var)


def predict(params, order=7, px=14e-6):
    """Metres, metres, log metres. Inputs in L1 parameter order."""
    params = np.asarray(params).reshape(6,3)
    probes = settings()
    beams = incident()
    out = np.empty((7,3))
    for i, name in enumerate(LENSES):
        out[i] = _moments(_lens(beams[i], i, probes[i]["lens"][name], params[i], order))
    both = beams[4]
    for i,name in enumerate(COILS):
        out[4+i] = _moments(_kick(beams[4], params[4+i], probes[4+i]["deflector"][name])[0])
        both = _kick(both, params[4+i], probes[-1]["deflector"][name])
    out[6] = _moments(_lens(both, 2, probes[-1]["lens"][LENSES[2]], params[2], order))
    return m.ns.pixel_moments(out, px) if px else out


def _linear(phase):
    u,p = ul.transfer(phase, np.array([1.,0.]), np.array([0.,1.]), 1)
    return (np.exp(-1j*phase)*np.array([u[0],u[1],p[0]])).real


def _initial_lens(beam, i, obs, px):


    x,p = beam
    h = complex(*obs[:2])/p[0]
    phase = np.angle(-h) % (2*np.pi)
    if not .2 < phase < ul.MAX_PHASE:
        raise ValueError("Phase outside the single-image branch")
    H, D = -abs(h), (x[0]/p[0]).real
    A,B,C = _linear(phase)

    def square(y):
        return np.exp(2*_moments(y)[2])
    u,v = x-D*p, H*p
    a,c = square(u),square(v)
    b = .5*(square(u+v)-a-c)
    r2 = np.exp(2*obs[2])-px**2/3
    disc = b*b-a*(c-r2)
    if disc <= 0:
        raise ValueError("Unresolved aperture radius")
    guesses = []
    lens = LENSES[i]
    setting = settings()[i]["lens"][lens]
    centre = m.fs.D["lenses"][lens]
    for X in ((-b+np.sqrt(disc))/a,(-b-np.sqrt(disc))/a):
        q = (X-A)/C
        width = (H-X*D)/(B-q*q*C)
        pos = eu.Z_CAM-q*width
        gain = phase/lens_phase(lens, setting, 1000*width, 1.)
        params = np.array([1000*pos, 1000*width, gain])
        cost = ((pos-centre["z"])/.002)**2 + ((width/centre["a"]-1)/.15)**2 + ((gain-1)/.05)**2
        guesses.append((cost, params))
    return min(guesses,key=lambda pair: pair[0])[1]


def _initial_coils(third, spots):
    z,w,g = third
    e = settings()[-1]["lens"][LENSES[2]]
    phase = lens_phase(LENSES[2], e, w, g)
    A,B,C = _linear(phase)
    q = (eu.Z_CAM-z*.001)/(.001*w)
    X,Y = A+q*C, .001*w*(B-q*q*C)
    baseline = (spots[:2,0]+1j*spots[:2,1])/10.
    vectors = baseline*np.array([3.5, 3.5j])
    target = complex(*spots[-1,:2])*np.exp(-1j*phase)
    matrix = np.array([vectors.real,vectors.imag])
    if np.linalg.cond(matrix) > 10:
        raise ValueError("Steering responses are nearly parallel")
    h = np.linalg.solve(matrix,[target.real,target.imag])
    d = Y/(h-X)
    return np.column_stack(((eu.Z_CAM-d)*1000, abs(baseline)/(eu.CM_NOM*.01e-3*d),
                            np.angle(baseline, deg=True)))


def initial(spots, px=14e-6):
    lenses = [_initial_lens(incident()[i],i,spots[i],px) for i in range(4)]
    return np.vstack((lenses,_initial_coils(lenses[2], spots[4:]))).ravel()


def uncertainty(obs, probes, px, detected=1e6):
    """Same effective noise as L1 fit_joint, in (m,m,log m)."""
    rad = np.exp(obs[:,2])/px
    floor = np.array([.07 if p["kind"]=="s1_tilted" else .04 for p in probes])
    c = px*np.hypot(rad/np.sqrt(detected), floor)
    return np.column_stack((c,c,np.hypot(.002,.45/np.maximum(rad,1.)**2)))


def solve(spots, px=14e-6, detected=1e6):
    """Infer L1 from settings() in order. Return the local MAP and curvature."""
    spots = np.asarray(spots,float)
    if (spots.shape != (7,3) or not np.isfinite(spots).all() or px<=0 or
            np.any(np.exp(spots[:,2]) < 3*px) or
            np.any(np.abs(spots[:,:2]).max(axis=1)+np.exp(spots[:,2]) >= m.HALF_CAM)):
        raise ValueError("Seven visible, resolved blank spots required")
    if np.any(np.asarray(detected)<=0):
        raise ValueError("Positive effective counts required")
    centre, prior = np.array([s[2:4] for s in spec()]).T
    sigma = uncertainty(spots,settings(),px,detected)
    start = np.clip((initial(spots,px)-centre)/prior, -2.5, 2.5)

    corrected = spots - (predict(centre+prior*start,7,px)-predict(centre+prior*start,1,px))
    start = np.clip((initial(corrected,px)-centre)/prior, -2.5, 2.5)

    def residual(z):
        return np.r_[((predict(centre+prior*z,7,px)-spots)/sigma).ravel(),z]


    def jac(z):
        matrix = np.zeros((39,18))
        matrix[21:] = np.eye(18)
        for group in range(3):
            cols = np.arange(4) if not group else [3+group]
            for k in range(3):
                step = np.zeros(18)
                step[3*np.asarray(cols)+k] = 1e-5
                d = (residual(z+step)-residual(z-step))/(2e-5)
                for col in cols:
                    sl = slice(3*col,3*col+3)
                    matrix[sl,3*col+k] = d[sl]
                matrix[18:21,3*[2,4,5][group]+k] = d[18:21]
        return matrix

    result = least_squares(residual,start,jac=jac,bounds=(-2.5,2.5),
                           max_nfev=15,x_scale="jac")
    H = result.jac.T @ result.jac
    return dict(x=centre+prior*result.x, z=result.x, H=H, cov_z=np.linalg.inv(H),
                success=result.success, data_residuals=result.fun[:21],
                rank=np.linalg.matrix_rank(result.jac[:21]), nfev=result.nfev)


def checked_start(schema, rows):
    probes = settings()
    if len(rows) != len(probes) or any(row["blank"] is None for row in rows):
        raise ValueError("Incomplete seven-frame sequence")
    for row, probe in zip(rows, probes):
        if (row["setting"]["lens"] != probe["lens"] or
                row["setting"]["deflector"] != probe["deflector"] or
                not np.isclose(row["px"],14e-6,atol=1e-12)):
            raise ValueError("Unexpected L1 probe or binning")
    if list(schema) != spec():
        raise ValueError("Incompatible L1 parameter schema")
    obs = np.array([row["blank"] for row in rows])
    counts = np.array([row["detected"] for row in rows])
    fit = solve(obs, detected=counts)
    if not fit["success"] or fit["rank"] != 18:
        raise ValueError("Unresolved seven-frame solution")
    check = m.gun_spot_from_spec(schema, fit["x"], probes, px=14e-6, ld=96.)[0]
    sigma = uncertainty(obs, probes, 14e-6, counts)
    err = (check-obs)/sigma

    if not np.all(np.isfinite(err)) or np.max(abs(err-fit["data_residuals"].reshape(7,3))) > 1:
        raise ValueError("Universal transfer disagrees with full L1 tracer")
    if np.max(abs(err)) > 5:
        raise ValueError("Inconsistent seven-frame observations")
    fit["chi2_red"] = float(np.mean(err**2))
    return fit
