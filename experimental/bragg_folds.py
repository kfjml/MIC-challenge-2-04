import numpy as np
from scipy.optimize import lsq_linear


def _bounded_step(matrix, r, step, low, high):
    if np.all((low <= step) & (step <= high)):
        return step
    result = lsq_linear(matrix, -r, bounds=(low, high), method="bvls", tol=1e-10)
    if not result.success:
        raise ArithmeticError("Unresolved constrained Bragg proposal")
    return result.x


def _binary_profile(matrix, r, jumps, low, high, max_nodes):
    """Bounded profile with an unconstrained QR lower bound on each subtree."""
    n = jumps.shape[1]


    rhs = np.column_stack((r, jumps))
    free = np.linalg.lstsq(matrix, -rhs, rcond=None)[0]
    reduced = rhs + matrix @ free
    intercept = reduced[:, 0]
    order = np.argsort(np.linalg.norm(reduced[:, 1:], axis=0))
    Q, R = np.linalg.qr(reduced[:, 1+order], mode="reduced")
    offset = Q.T @ intercept
    perpendicular = intercept - Q @ offset
    bits = np.zeros(n, dtype=bool)
    best_bits = bits.copy()
    best_step = _bounded_step(matrix, r, free[:, 0], low, high)
    reference = best = float(np.linalg.norm(matrix @ best_step + r)**2)
    visited = 0
    truncated = False

    def search(i, lower):
        nonlocal best, best_bits, best_step, visited, truncated
        if lower >= best - 1e-9*max(1., best):
            return
        if visited >= max_nodes:
            truncated = True
            return
        visited += 1
        if i < 0:
            if not bits.any():
                return
            mask = bits[np.argsort(order)]
            b = r + jumps @ mask
            step = _bounded_step(matrix, b, free[:, 0]+free[:, 1:]@mask, low, high)
            objective = float(np.linalg.norm(matrix @ step+b)**2)
            if objective < best:
                best, best_bits, best_step = objective, mask.copy(), step
            return

        value = offset[i]+R[i, i+1:] @ bits[i+1:]
        costs = (value**2, (value+R[i,i])**2)
        first = int(costs[1] < costs[0])
        for bit in (first, 1-first):
            bits[i] = bit
            search(i-1, lower+costs[bit])

    search(n-1, float(perpendicular @ perpendicular))
    return best_step, dict(flips=np.flatnonzero(best_bits).tolist(),
                           reference_sse=reference, proposal_sse=best,
                           nodes=visited, truncated=truncated)


def propose(z, residual, jacobian, log_rows, sigma, low, high, max_nodes=4096):
    z, low, high, sigma = (np.asarray(v, float) for v in (z, low, high, sigma))
    r, J = np.array(residual, float, copy=True), np.array(jacobian, float, copy=True)
    rows = np.asarray(log_rows, int)
    if (z.ndim != 1 or r.ndim != 1 or J.shape != (len(r),len(z))
            or low.shape != z.shape or high.shape != z.shape or np.any(low >= high)
            or rows.ndim != 1 or len(np.unique(rows)) != len(rows)
            or sigma.shape != rows.shape or np.any(sigma <= 0)
            or np.any(rows < 0) or np.any(rows >= len(r))
            or max_nodes < 1 or not all(np.isfinite(v).all() for v in (z,r,J,sigma,low,high))):
        raise ValueError("Invalid Bragg profile inputs")
    with np.errstate(over="raise", invalid="raise"):
        log_ratio = r[rows]*sigma
        J[rows] *= np.exp(log_ratio)[:,None]
        r[rows] = np.expm1(log_ratio)/sigma
        jumps = np.zeros((len(r),len(rows)))
        jumps[rows,np.arange(len(rows))] = 2./sigma
    step, info = _binary_profile(J,r,jumps,low-z,high-z,max_nodes)
    if not info["flips"]:
        return z.copy(), info
    return np.clip(z+step,low,high), info
