"""Independent, batched Metropolis chains on the nonlinear L1 cell likelihood."""
import json
from pathlib import Path

import numpy as np


def compare(problem, x, cov, steps=512, chains=8, seed=42):
    if steps < 32 or chains < 2:
        raise ValueError("use at least 32 steps and two chains")
    rng = np.random.default_rng(seed)
    dim = len(x)
    r = problem.residuals(x)
    scale = max(r @ r / max(1, len(r) - dim), 0.3)

    def energy(X):
        predictions = problem._pred(X)
        residuals = np.array([problem._res(predictions, k) for k in range(len(X))])
        prior = (X - problem.x0) / problem.sig0
        return (np.sum(residuals**2, axis=1) + np.sum(prior**2, axis=1)) / (2 * scale)


    vals, vecs = np.linalg.eigh(cov / np.outer(problem.sig0, problem.sig0))
    L = (problem.sig0[:,None] * vecs[:,::-1]) * np.sqrt(vals[::-1])
    weak = min(6, dim//2)
    pairs = [(i,j) for i in range(weak) for j in range(i,weak)]
    eye = np.eye(dim)
    def residual_coordinates(z):
        X = x + z @ L.T
        out = problem._pred(X)
        data = np.array([problem._res(out,k) for k in range(len(X))])
        return np.c_[data,(X-problem.x0)/problem.sig0]/np.sqrt(scale)
    h = 0.25
    base = residual_coordinates(np.zeros((1,dim)))[0]
    axis = residual_coordinates(h*eye)
    neg = residual_coordinates(-h*eye)
    gradient = (axis-neg)/(2*h)
    plus = residual_coordinates(h*np.array([eye[i]+eye[j] for i,j in pairs]))
    curvature = np.array([((axis[i]+neg[i]-2*base)/(2*h*h) if i==j else
                           (plus[k]-axis[i]-axis[j]+base)/(h*h)) for k,(i,j) in enumerate(pairs)])
    shift = -np.linalg.lstsq(gradient[weak:].T, curvature.T, rcond=1e-8)[0].T
    ii,jj = np.array(pairs).T
    def physical(z):
        v = z.copy()
        v[:,weak:] += (z[:,ii]*z[:,jj]) @ shift
        return x + v @ L.T

    z = rng.normal(size=(chains, dim))
    states = physical(z)
    current = energy(states) - (z*z).sum(1)/2
    if not np.all(np.isfinite(current)):
        raise ValueError("nonfinite starting energy")
    samples = []
    accepted = 0
    width = 0.5
    for it in range(steps):
        trial_z = np.sqrt(1-width**2)*z + width*rng.normal(size=z.shape)
        trial = physical(trial_z)
        e = energy(trial) - (trial_z*trial_z).sum(1)/2
        accept = np.log(rng.random(chains)) < current - e
        states[accept], current[accept], z[accept] = trial[accept], e[accept], trial_z[accept]
        if it < steps // 2:
            width = np.clip(width*np.exp((accept.mean()-0.35)/np.sqrt(it+1)),0.01,1.)
        else:
            samples.append(states.copy())
            accepted += accept.sum()
    return diagnostics(np.array(samples), cov, problem.spec, steps, accepted, scale)


def diagnostics(draws, cov, spec, steps, accepted, scale):
    chains, dim = draws.shape[1:]
    n = len(draws) // 2
    halves = np.concatenate((draws[:n], draws[-n:]), axis=1)
    within = halves.var(axis=0, ddof=1).mean(axis=0)
    between = halves.mean(axis=0).var(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rhat = np.sqrt((n-1)/n + between/within)
    ratio = draws.reshape(-1, dim).std(axis=0, ddof=1) / np.sqrt(cov.diagonal())


    blocks = np.array_split(draws, 8, axis=0)
    block_sigmas = np.concatenate([block.std(axis=0, ddof=1) for block in blocks], axis=0)
    mc_error = block_sigmas.std(axis=0, ddof=1) / np.sqrt(len(block_sigmas)) / np.sqrt(cov.diagonal())
    centred = halves - halves.mean(axis=0)
    size = 2 ** int(np.ceil(np.log2(2*n)))
    freq = np.fft.rfft(centred, n=size, axis=0)
    acov = np.fft.irfft(freq * freq.conjugate(), n=size, axis=0)[:n].mean(axis=1)/n
    var = (n-1)/n * within + between
    rho = 1 - (within-acov)/np.maximum(var, np.finfo(float).tiny)
    rho[0] = 1
    pairs = rho[:2*(n//2):2]+rho[1:2*(n//2):2]
    sums = np.maximum(0, np.minimum.accumulate(pairs, axis=0)).sum(axis=0)
    ess = len(draws)*chains/np.maximum(1,2*sums-1)
    return dict(steps=steps, chains=chains, acceptance=float(accepted/(len(draws)*chains)),
                temperature=float(scale), parameters={
                    f"{el}.{k}": dict(sigma_ratio=float(v), split_rhat=float(h) if np.isfinite(h) else None,
                                      ess=float(e), sigma_ratio_mcse=float(m))
                    for (el,k,*_),v,h,e,m in zip(spec,ratio,rhat,ess,mc_error)},
                passed=bool(np.all((rhat < 1.05) & (ess >= 100) & (ratio-2*mc_error >= 0.8) & (ratio+2*mc_error <= 1.2))))


def bounded_compare(residual, mode, covariance, lower, upper, spec, steps, chains=8, prior_only=()):
    """Metropolis in standardized fit coordinates, using the MAP residual and bounds."""
    if steps < 32 or chains < 2:
        raise ValueError("use at least 32 steps and two chains")
    rng = np.random.default_rng(42)
    from scipy.special import ndtr, ndtri
    active = np.ones(len(mode),dtype=bool)
    active[list(prior_only)] = False
    dim = int(active.sum())
    directions = np.linalg.cholesky(covariance[np.ix_(active,active)])
    states = np.tile(mode,(chains,1))
    states[:,active] += 0.1*rng.normal(size=(chains,dim)) @ directions.T
    states = np.clip(states,lower,upper)


    p_lo = ndtr(np.broadcast_to(lower,mode.shape)[~active])
    p_hi = ndtr(np.broadcast_to(upper,mode.shape)[~active])
    white = np.linalg.solve(directions,(states[:,active]-mode[active]).T).T
    current = ((residual(states)**2).sum(axis=1) - (white**2).sum(axis=1))/2
    width = 0.6
    accepted = 0
    draws = []
    for i in range(steps):


        block = rng.choice(dim,min(6,dim),replace=False)
        trial = white.copy()
        trial[:,block] = np.sqrt(1-width**2)*white[:,block] + width*rng.normal(size=(chains,len(block)))
        proposal = states.copy()
        proposal[:,active] = mode[active] + trial @ directions.T
        valid = np.all((proposal>=lower) & (proposal<=upper),axis=1)
        energy = np.full(chains,np.inf)
        if valid.any():
            energy[valid] = ((residual(proposal[valid])**2).sum(axis=1) - (trial[valid]**2).sum(axis=1))/2
        ok = np.log(rng.random(chains)) < current-energy
        states[ok],current[ok] = proposal[ok],energy[ok]
        white[ok] = trial[ok]
        if i < steps//2:
            width = np.clip(width*np.exp((ok.mean()-0.35)/np.sqrt(i+1)),1e-4,1.)
        else:
            accepted += ok.sum()
            sample = states.copy()
            sample[:,~active] = ndtri(rng.uniform(p_lo,p_hi,size=(chains,len(p_lo))))
            draws.append(sample)
    return diagnostics(np.array(draws),covariance,spec,steps,accepted,1.)


def checkpoint(path, problem, x, cov):
    counts = [len(d[1]) for d in problem.data]
    np.savez_compressed(path, spec=json.dumps(problem.spec), settings=json.dumps([d[0] for d in problem.data]),
                        xs=np.concatenate([d[1] for d in problem.data]), c=np.concatenate([d[2] for d in problem.data]),
                        noise=[d[3] for d in problem.data], counts=counts, cell_area=problem.cell_area, x=x, cov=cov)


def restore(path):
    from l1 import Problem
    with np.load(path,allow_pickle=False) as data:
        problem = Problem(json.loads(str(data["spec"])), cell_area=bool(data.get("cell_area", False)))
        offsets = np.cumsum(data["counts"])[:-1]
        problem.data = list(zip(json.loads(str(data["settings"])), np.split(data["xs"], offsets),
                                np.split(data["c"], offsets), data["noise"]))
        return problem,data["x"],data["cov"]


if __name__ == "__main__":
    import argparse
    from l1 import Problem
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--chains", type=int, default=8)
    args = parser.parse_args()
    problem,x,cov = restore(args.checkpoint)
    report = compare(problem,x,cov,args.steps,args.chains)
    args.checkpoint.with_suffix(".mcmc.json").write_text(json.dumps(report, indent=2, allow_nan=False))
