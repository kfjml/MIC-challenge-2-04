from __future__ import annotations
import numpy as np
from scipy.optimize import least_squares


def nuisance_profile(fun, jac, starts, bounds, target, values, *, max_nfev=60):
    lower, upper = [np.asarray(b, dtype=float) for b in bounds]
    starts = [np.asarray(z, dtype=float) for z in starts]
    if not starts or lower.shape != upper.shape or np.any(lower >= upper):
        raise ValueError('Nonempty starts and strictly ordered bounds required')
    n = lower.size
    if not 0 <= target < n or any(z.shape != lower.shape for z in starts):
        raise ValueError('Invalid target or start dimension')
    free = np.arange(n) != target
    records = []
    for value in values:
        value = float(value)
        if not lower[target] <= value <= upper[target]:
            raise ValueError('Profile value outside parameter support')
        candidates = []
        for start in starts:
            base = np.clip(start, lower, upper).copy(); base[target] = value
            def expand(q):
                z = base.copy(); z[free] = q; return z
            try:
                fit = least_squares(lambda q: fun(expand(q)), base[free],
                                    jac=lambda q: jac(expand(q))[:, free],
                                    bounds=(lower[free], upper[free]), x_scale='jac',
                                    ftol=1e-9, xtol=1e-9, gtol=1e-9, max_nfev=max_nfev)
                z = expand(fit.x)
                raw = np.asarray(fun(z))
                finite = bool(np.isfinite(raw).all() and np.isfinite(fit.cost))
                candidates.append(dict(z=z.tolist(), cost=float(fit.cost) if finite else None,
                                       finite=finite, status=int(fit.status), nfev=int(fit.nfev),
                                       success=bool(fit.success), optimality=float(fit.optimality)))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                candidates.append(dict(finite=False, cost=None, error=str(error)))
        valid = [i for i,c in enumerate(candidates) if c['finite']]
        selected = min(valid, key=lambda i:candidates[i]['cost']) if valid else None
        records.append(dict(value=value, selected=selected, candidates=candidates,
                            cost=None if selected is None else candidates[selected]['cost']))
    finite_costs = [r['cost'] for r in records if r['cost'] is not None]
    minimum = min(finite_costs) if finite_costs else None
    for r in records:
        r['delta_cost_grid_min'] = None if r['cost'] is None else r['cost'] - minimum
    return dict(target=int(target), points=records, minimum_grid_cost=minimum,
                interpretation='Finite-start constrained optimization upper bounds; no coverage claim',
                truth_used=False, calibrated=False)
