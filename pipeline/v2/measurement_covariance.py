import numpy as np
from scipy.linalg import solve_triangular


def frame_key(row):
    """Frame identity survives shallow row copies made by outlier pruning."""
    if row.get("frame_id") is not None:
        return ("frame", row["frame_id"])
    return ("local", row.setdefault("_covariance_frame_id", id(row)))


def cell_key(row, point):


    pts = np.asarray(row["cells"][0])
    distance = np.linalg.norm(pts - point, axis=1)
    index = int(np.argmin(distance))
    if distance[index] >= 1e-12:
        raise ValueError("Paired cell is absent from its source frame")
    return (frame_key(row), tuple(float(x) for x in pts[index]))


class SharedNoiseWhitener:
    def __init__(self, loadings, model_variance, enabled=True):
        self.enabled = bool(enabled)
        self.size = len(loadings)
        extra = np.asarray(model_variance, dtype=float)
        if extra.shape != (self.size,) or np.any(~np.isfinite(extra)) or np.any(extra < 0):
            raise ValueError("Model variances must be finite and nonnegative")
        parent = list(range(self.size))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owners = {}
        diag = extra.copy()
        for i, terms in enumerate(loadings):
            for key, value in terms.items():
                if not np.isfinite(value):
                    raise ValueError("Sampling loadings must be finite")
                diag[i] += value * value
                if value != 0:
                    if key in owners:
                        parent[find(i)] = find(owners[key])
                    else:
                        owners[key] = i
        if np.any(diag <= 0):
            raise ValueError("Every observable must have positive variance")
        self.scale = 1.0 / np.sqrt(diag)
        self.blocks = []
        if not self.enabled:

            return
        groups = {}
        for i in range(self.size):
            groups.setdefault(find(i), []).append(i)
        self.blocks = []
        for indices in groups.values():
            if len(indices) == 1:
                continue
            keys = {key for i in indices for key in loadings[i]}
            columns = {key: k for k, key in enumerate(keys)}
            A = np.zeros((len(indices), len(keys)))
            for k, i in enumerate(indices):
                for key, value in loadings[i].items():
                    A[k, columns[key]] = value
            covariance = A @ A.T + np.diag(extra[indices])

            scale = self.scale[indices]
            L = np.linalg.cholesky(covariance * scale[:, None] * scale[None, :])
            W = solve_triangular(L, np.diag(scale), lower=True)
            self.blocks.append((np.asarray(indices), W))

    def __call__(self, residual):
        """Whiten (..., observations, coordinates), retaining its shape."""
        residual = np.asarray(residual)
        if residual.shape[-2] != self.size:
            raise ValueError("Wrong number of covariance observations")
        out = residual * self.scale[:, None]
        for indices, W in (self.blocks if self.enabled else []):
            out[..., indices, :] = np.einsum("ij,...jk->...ik", W, residual[..., indices, :])
        return out
