import itertools
import numpy as np


def stage0_grid(rows):
    """Extract only consistent UP, undeflected Stage-0 C1/C2 observations."""
    observations = []
    excluded = 0
    unavailable = 0
    for row in rows:
        if row.get('kind') != 's0_curr':
            continue
        st = row['setting']; lens = st['lens']
        if (st.get('down') or any(any(xy) for xy in st.get('deflector', {}).values())
                or any(value != 0 for name, value in lens.items() if name not in ('c1_lens', 'c2_lens'))):
            excluded += 1; continue
        if row.get('beam_current_A') is None:
            unavailable += 1; continue
        current = float(row['beam_current_A'])
        if not np.isfinite(current) or current <= 0:
            raise ValueError('Current grid requires finite positive currents')
        observations.append((float(lens['c1_lens']), float(lens['c2_lens']), current))
    if not observations:
        raise ValueError('No eligible recorded current grid observations')
    c1 = sorted({a for a, b, current in observations})
    c2 = sorted({b for a, b, current in observations})
    currents = np.full((len(c1), len(c2)), np.nan)
    for a, b, current in observations:
        i, j = c1.index(a), c2.index(b)
        if np.isfinite(currents[i, j]) and not np.isclose(currents[i, j], current, rtol=1e-8, atol=0):
            raise ValueError('Repeated grid command has inconsistent current; model its noise explicitly')
        currents[i, j] = current
    reference = float(np.nanmedian(currents))
    amplitude = np.sqrt(reference / currents)
    return dict(c1=np.array(c1), c2=np.array(c2), currents=currents, amplitude=amplitude,
                reference_current=reference, excluded_rows=excluded, unavailable_currents=unavailable)


def rank_support(mask, rank=2):
    mask = np.asarray(mask, dtype=bool)
    nr, nc = mask.shape; observed = np.argwhere(mask)
    ranks = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        U, V = rng.normal(size=(nr, rank)), rng.normal(size=(nc, rank))
        J = np.zeros((len(observed), rank * (nr + nc)))
        for k, (i, j) in enumerate(observed):
            J[k, rank * i:rank * (i + 1)] = V[j]
            J[k, rank * nr + rank * j:rank * nr + rank * (j + 1)] = U[i]
        ranks.append(int(np.linalg.matrix_rank(J)) if J.size else 0)
    tangent_rank = max(ranks)
    minors = sum(bool(np.all(mask[np.ix_(rr, cc)]))
                 for rr in itertools.combinations(range(nr), rank + 1)
                 for cc in itertools.combinations(range(nc), rank + 1))
    return dict(shape=[nr, nc], observed=int(mask.sum()), missing=int((~mask).sum()),
                generic_tangent_rank=tangent_rank, residual_degrees_of_freedom=int(mask.sum()) - tangent_rank,
                complete_rank_test_minors=minors,
                informative_for_rank_test=bool(mask.sum() > tangent_rank),
                diagnostic='generic local matrix-completion rank, not physical identifiability')


def singular_ratios(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)):
        raise ValueError('Singular-value diagnostic requires a complete finite matrix')
    singular = np.linalg.svd(matrix, compute_uv=False)
    if not len(singular) or singular[0] == 0:
        raise ValueError('Nonzero amplitude matrix required')
    return singular / singular[0]


def soft_sign_proposals(amplitude, *, maximum_proposals=8, maximum_patterns=10000):
    amplitude = np.asarray(amplitude, dtype=float)
    support = rank_support(np.isfinite(amplitude))
    if np.any(~np.isfinite(amplitude)) or not support['informative_for_rank_test']:
        return dict(status='insufficient_grid_support', proposals=[], support=support)
    if np.any(amplitude <= 0):
        raise ValueError('Amplitudes must be positive')
    nr, nc = amplitude.shape
    if (nr + 1) ** nc > maximum_patterns:
        return dict(status='pattern_budget_exceeded', proposals=[], support=support)
    candidates = []

    seen = set()
    for crossings in itertools.product(range(nr + 1), repeat=nc):
        signs = np.array([[1. if i < k else -1. for k in crossings] for i in range(nr)])
        signs *= signs[0:1, :]
        canonical = signs * signs[:, 0:1]
        key = tuple(canonical.ravel())
        if key in seen:
            continue
        seen.add(key)
        ratios = singular_ratios(signs * amplitude)
        candidates.append(dict(crossings=list(crossings), relative_sigma3=float(ratios[2]), signs=signs.tolist()))
    candidates.sort(key=lambda c: (c['relative_sigma3'], c['crossings']))
    return dict(status='hypothesis_proposals_only', proposals=candidates[:maximum_proposals],
                support=support, evaluated_patterns=len(candidates),
                unresolved_gauge='arbitrary row and column sign flips',
                physical_initialization_validated=False)


def diagnose_stage0(rows):
    grid = stage0_grid(rows)
    support = rank_support(np.isfinite(grid['amplitude']))
    proposals = soft_sign_proposals(grid['amplitude'])
    return dict(c1=grid['c1'].tolist(), c2=grid['c2'].tolist(),
                amplitude=[[float(v) if np.isfinite(v) else None for v in row] for row in grid['amplitude']],
                **support, proposal_status=proposals['status'], proposed_signs=proposals['proposals'],
                reference_current=grid['reference_current'], excluded_rows=grid['excluded_rows'],
                unavailable_currents=grid['unavailable_currents'],
                hard_constraint_applied=False)
