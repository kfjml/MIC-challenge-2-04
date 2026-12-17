"""Rank additional L1 settings by their conditional gain in log det(Fisher)."""
import numpy as np
from scipy.special import ndtri


def select(problem, x, count=6, objective="information", baseline_measured=False):
    from l1 import predict_batch, plan, L1_LENSES, L1_DEFL
    free = np.arange(len(x))
    _, J = problem.jac(x, free)
    H = np.eye(len(x)) + (J * problem.sig0).T @ (J * problem.sig0)
    candidates = []
    for lens in L1_LENSES:
        for factor in (0.93, 1.07, 1.1):
            st = {"lens": {lens: factor}}
            candidates.append(st)
            for name in L1_DEFL:
                for direction in ((1, 0), (0, 1)):
                    candidates.append({**st, "deflector": {name: direction}})

    refs = [row for row in problem.data if not row[0]]
    if not refs:
        refs = sorted((row for row in problem.data if not row[0].get("deflector")),
                      key=lambda row: sum(abs(v-1) for v in row[0].get("lens",{}).values()))
    if not refs:
        raise ValueError("need a measured undeflected image for visible cells")
    target = [i for i,(name,key,*_) in enumerate(problem.spec) if name in L1_DEFL and key=="z_mm"]
    _, points, _, noise = refs[0]
    trials = np.vstack([x, x + np.diag(problem.step)])
    baseline = [] if baseline_measured else plan(1)[1]
    designs = baseline + candidates
    outputs, _ = predict_batch(problem.spec, trials, designs, [points]*len(designs))
    predictions = outputs.reshape(len(trials), len(designs), len(points), 2)
    derivative = ((predictions[1:] - predictions[0]) *
                  (problem.sig0/problem.step)[:, None, None, None] / noise)
    jac = np.moveaxis(derivative, 0, -1).reshape(len(designs), -1, len(x))
    gains = jac.transpose(0, 2, 1) @ jac
    for block in gains[:len(baseline)]:
        if np.isfinite(block).all():
            H += block
    gains = gains[len(baseline):]
    remaining = np.isfinite(gains).all(axis=(1, 2))
    selected = []
    for _ in range(min(count, remaining.sum())):
        indices = np.flatnonzero(remaining)
        updated = H + gains[indices]
        if objective == "deflector-z":
            scores = -np.linalg.inv(updated).diagonal(axis1=1,axis2=2)[:,target].sum(1)
        elif objective == "information":
            scores = np.linalg.slogdet(updated)[1]
        else:
            raise ValueError(f"unknown design objective {objective}")
        idx = indices[np.argmax(scores)]
        selected.append(candidates[idx])
        H += gains[idx]
        remaining[idx] = False
    return selected


def expected_score(cov, prior):

    sigma = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1)) / prior
    z = ndtri((1 + (np.arange(128) + 0.5) / 128) / 2)
    error = sigma[..., None] * z
    interval = 1 / (1 + sigma[..., None] + 10 * np.maximum(error - 2 * sigma[..., None], 0))
    return (0.6 * np.maximum(1 - error, 0) + 0.4 * interval).mean(axis=(-2, -1))


def rank(problem, x, cov, settings, scale):
    refs = [row for row in problem.data if not row[0].get("deflector")]
    ref = min(refs, key=lambda row: sum(abs(v-1) for v in row[0].get("lens", {}).values()))
    _, points, _, noise = ref
    trials = np.vstack([x, x + np.diag(problem.step)])
    out = problem.predict_cells(trials, settings, [points] * len(settings))
    out = out.reshape(len(trials), len(settings), -1)
    j = np.moveaxis((out[1:] - out[0]) / (problem.step[:, None, None] * noise), 0, -1)
    updated = np.linalg.inv(np.linalg.inv(cov) + j.transpose(0, 2, 1) @ j / scale)
    return expected_score(updated, problem.sig0) - expected_score(cov, problem.sig0)
