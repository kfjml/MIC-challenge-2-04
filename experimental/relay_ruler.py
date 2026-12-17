import numpy as np

from experimental import bragg_anchor as anchor, relay_start, seven

NAMES = relay_start.NAMES
S = anchor.eu.Z_CAM-anchor.eu.Z_SPEC


def rescale(spec, x, factor):
    """Thin-lens projective orbit in physical units, without clipping to priors."""
    if not np.isfinite(factor) or factor <= 0:
        raise ValueError("Expected a positive projective scale")
    cols = {s[:2]: j for j, s in enumerate(spec)}
    trial = np.array(x, dtype=float, copy=True)
    for name in NAMES:
        j = cols[name, "z_mm"]
        d = anchor.eu.Z_CAM-x[j]*1.e-3
        f = 1+(factor-1)*d/S
        trial[j] = 1000*(anchor.eu.Z_CAM-factor*d/f)
        trial[cols[name, "half_width_mm"]] *= factor/f**2
        trial[cols[name, "gain"]] *= f**2/factor
    return trial


def _transfer(spec, x, name, drive):
    if not drive:
        return np.eye(2)
    lens = {s[1]: x[i] for i, s in enumerate(spec) if s[0] == name}
    width = lens["half_width_mm"]
    a = width*.001
    d = anchor.eu.Z_CAM-.001*lens["z_mm"]
    phase = seven.lens_phase(name, drive, width, lens["gain"]*(1+lens["hysteresis"]))
    A, B, C = anchor._matrix(phase)
    return np.array([[A+d*C/a, a*B-d*d*C/a], [C/a, A-d*C/a]])


def shortlist(spec, x, px, limit=24):
    levels = np.array([0., .23, .3, .38, .45, .52, .6, .68, .77, .9, 1.1, 1.4, 1.7, 2.])
    indices = np.indices((len(levels),)*len(NAMES)).reshape(len(NAMES), -1).T
    indices = indices[np.count_nonzero(indices, axis=1) >= 2]
    cov = anchor._incident(spec, x, condensers=False)
    maps = np.broadcast_to(np.eye(2), (len(indices), 2, 2))
    clean = np.ones(len(indices), bool)
    for name, ids in zip(NAMES, indices.T):
        lens = {s[1]: x[i] for i, s in enumerate(spec) if s[0] == name}
        d = anchor.eu.Z_CAM-.001*lens["z_mm"]
        row = np.array([1., -d]) @ maps
        r2 = 4*np.sum((row @ cov)*row, axis=1)
        clean &= (ids == 0) | (r2 < (.06*lens["half_width_mm"]*.001)**2)
        table = np.array([_transfer(spec, x, name, u) for u in levels])
        maps = table[ids] @ maps
    row = maps[:, 0]
    v = row @ cov
    variance = np.sum(v*row, axis=1)
    r = 2*np.sqrt(variance)/px
    ok = np.flatnonzero(clean & (r > 9) & (r < 300))
    response = row[ok, 1]*(v[ok, 1]-v[ok, 0]/S)/variance[ok]
    score = abs(response)/np.hypot(.0025, .45/r[ok]**2)
    selected, seen = [], set()
    for i in ok[np.argsort(-score)]:
        key = tuple(indices[i, :3])
        if key in seen:
            continue
        seen.add(key)
        cmd = {**anchor.ZERO, **dict(zip(NAMES, levels[indices[i]].tolist()))}
        selected.append(dict(lens=cmd, deflector={}, down=[], kind="relay_ruler",
                             use_finite=True, use_radius=True))
        if len(selected) == limit:
            break
    return selected


def select(spec, x, covariance, px, trace, count=2):
    target = np.array([s[3]/len(NAMES) if s[0] in NAMES and s[1] == "z_mm"
                       else 0. for s in spec])
    sd = [float(np.sqrt(target @ covariance @ target))]
    bank = shortlist(spec, x, px) if count > 0 else []
    if not bank:
        return [], sd
    live = [i for i, s in enumerate(spec) if s[0] in NAMES or s[0] == "c2_aperture"]
    step = 1.e-4
    delta = (step*np.eye(len(spec))*np.array([s[3] for s in spec]))[live]
    log_r = trace(spec, np.vstack([x, x+delta, x-delta]), bank, px=px, ld=48.)[:, :, 2]
    r = np.exp(log_r[0])/px
    J = np.zeros((len(bank), len(spec)))
    plus, minus = np.split(log_r[1:], 2)
    J[:, live] = ((plus-minus)/(2*step)).T
    valid = (r > 9) & (r < 320) & np.isfinite(J).all(axis=1)
    J[~valid] = 0.
    noise = .0025**2+(.45/np.where(valid, r, 1.)**2)**2
    cov = covariance
    chosen = []
    for _ in range(count):
        cross = J @ cov
        innovation = np.sum(J*cross, axis=1)+noise
        safe = valid & (innovation > 0) & (innovation < .08**2)
        if not safe.any():
            break
        score = (cross @ target)**2/np.where(safe, innovation, 1.)
        i = int(np.argmax(np.where(safe, score, -np.inf)))
        if score[i] < .01*sd[-1]**2:
            break
        chosen.append(dict(bank[i], pred_r_m=float(r[i]*px)))
        valid[i] = False
        cov = cov - np.outer(cross[i], cross[i])/innovation[i]
        sd.append(float(np.sqrt(max(0., target @ cov @ target))))
    return chosen, sd
