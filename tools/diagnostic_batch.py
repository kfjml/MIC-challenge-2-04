"""Pack the same active ray jobs in a single encoder call per observation type.

Only used inside a single process handling one independent diagnostic fit.
The original ray tracers, physics constants and detector corrections are unchanged.
"""
from contextlib import contextmanager
import numpy as np
from pipeline.v2 import level3 as l3

def _jobs(spec, x, settings, kind):
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n, m = len(x), len(settings)
    lens, coils, apertures, _ = l3.eu.encode_LD_batch(spec, x, settings, default_lens=1.)
    if n == 1:
        return lens, coils, apertures, np.arange(m)[None]
    indexes, inverse, offset = [], [], 0
    duplicates = {}
    xt = np.ascontiguousarray(x.T)
    for i, setting in enumerate(settings):
        live = tuple(l3._live_cols_l3(spec, setting, kind=kind))
        if live not in duplicates:
            # Sort by exact bytes instead of a structured array. Keep the same
            # first-occurrence representative, including for inactive columns.
            subset = np.ascontiguousarray(xt[list(live)].T)
            keys = subset.view(f'V{subset.shape[1]*8}').reshape(-1)
            _, ix, inv = np.unique(keys, return_index=True, return_inverse=True)
            duplicates[live] = ix, inv
        ix, inv = duplicates[live]
        indexes.append(ix*m + i)
        inverse.append(offset + inv)
        offset += len(ix)
    keep = np.concatenate(indexes)
    return lens[keep], coils[keep], apertures[keep], np.stack(inverse, axis=1)


def current(spec, X, settings):
    l, _, ap, idx = _jobs(spec, X, settings, 'current')
    return l3.eu.log_current_batch(l, ap)[idx]


def bragg(spec, X, settings, finite_cone=True, ld=48.):
    l, d, ap, idx = _jobs(spec, X, settings, 'bragg')
    eu = l3.eu
    arms = l3._bragg_smooth_batch_nb(l, d, ap, float(eu.RAP_NOM), bool(finite_cone),
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        float(ld), 0.2, 4e-3)
    return (arms[:, 0] + 1j*arms[:, 1])[idx]


def spots(spec, X, settings, px=None, half=None, ld=48., tangent_method='finite'):
    if tangent_method != 'finite':
        raise ValueError('This batch is defined for the finite source tangent')
    l, d, ap, idx = _jobs(spec, X, settings, 'spot')
    eu = l3.eu
    raw = l3._spot_moments_smooth_batch_nb(l, d, ap, float(eu.RAP_NOM),
        float(eu.SIG_S_NOM), float(eu.SIG_E_NOM), float(eu.DE_GL_ORACLE),
        eu.PHI0, eu.STEPS, eu._RA_CUT, eu._RAP_CUT, eu._RB_CUT, eu._RBP_CUT,
        0.12, float(ld), 0.2, 4e-3)
    out = raw[idx]
    for width, fn in ((half, l3.ns.clipped_spot_moments), (px, l3.ns.pixel_moments)):
        if width is None:
            continue
        widths = np.broadcast_to(np.asarray(width, float), (len(settings),))
        for value in np.unique(widths):
            if value > 0.:
                mask = widths == value
                block = out[:, mask, :]
                out[:, mask, :] = fn(np.ascontiguousarray(block.reshape(-1, 3)),
                                      float(value)).reshape(block.shape)
    return out


@contextmanager
def packed_jobs():
    original = l3.log_current_from_spec, l3.spot_moments_smooth_from_spec, l3.bragg_smooth_from_spec
    try:
        l3.log_current_from_spec, l3.spot_moments_smooth_from_spec, l3.bragg_smooth_from_spec = current, spots, bragg
        yield
    finally:
        l3.log_current_from_spec, l3.spot_moments_smooth_from_spec, l3.bragg_smooth_from_spec = original
