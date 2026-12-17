from itertools import combinations

import numpy as np

from experimental import bragg_anchor as anchor
from experimental.relay_start import NAMES


def candidates(spec, x, px):
    """Return visible two-lens probes with arm lengths, radii and cone errors."""
    bank, keys = [], []
    for a, b in combinations(NAMES, 2):
        for u in (.35, .5, .65, .8, 1., 1.2):
            for v in (.45, .7, .95, 1.2, 1.45, 1.7):
                bank.append(dict(lens={**anchor.ZERO, a: u, b: v}, down=[], deflector={}, kind="bragg"))
                keys.append(((a, u), (b, v)))

    X = np.asarray(x)[None]
    ns = anchor.ns
    chief = ns.bragg_from_spec(spec, X, bank, finite_cone=False)[0]
    r = np.exp(ns.spot_moments_from_spec(spec, X, bank, ld=32.)[0, :, 2])/px
    length = abs(chief)/px
    eligible = np.flatnonzero((length >= 100) & (length < 350) & (r >= 1.) &
                              (r < .16*length) & (length+2.6*r < 430))
    if not len(eligible):
        return []
    finite = ns.bragg_from_spec(spec, X, [bank[i] for i in eligible], finite_cone=True)[0]
    pool = []
    for i, arm in zip(eligible, finite):
        length = abs(arm)/px
        error = abs(arm-chief[i])/abs(chief[i])
        if 100 <= length < 350 and length+2.6*r[i] < 430 and error < .08:
            pool.append((bank[i], keys[i], length, r[i], error))
    return pool


def sharpest(spec, x, px):
    """Preserve all six baselines and penalize finite-cone distortions."""
    best = {}
    for st, ((a, _), (b, _)), length, radius, error in candidates(spec, x, px):
        score = length/(max(radius, 3.)*(1+15*error))
        if (a, b) not in best or score > best[a, b][0]:
            best[a, b] = (score, st)
    return [st for _, st in best.values()]
