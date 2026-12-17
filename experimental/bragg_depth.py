"""Objective position from the partial magnetic rotation of Bragg rays."""
import numpy as np
from pipeline.v2 import exact_upstream as eu


def objective_depth(spec, z, settings, lengths, angles):
    from pipeline.v2 import level3 as l3

    depth = next(i for i,row in enumerate(spec) if row[:2] == ("objective_lens","z_mm"))
    centre, prior = np.array([s[2:4] for s in spec],float).T
    ids = [i for i,st in enumerate(settings) if st["lens"]["objective_lens"]>0]
    if not ids:
        return z.copy()
    probes = [settings[i] for i in ids]
    grid = np.tile(z,(1001,1))
    grid[:,depth] = np.linspace(*spec[depth][4:6],len(grid))
    L = eu.encode_LD_batch(spec,centre+prior*grid,probes)[0]
    center,a,b,g,k = np.moveaxis(L,-1,0)
    lo = np.clip((eu.Z_SPEC-center)/a,-k,k)
    hi = np.clip((eu.Z_CAM-center)/a,-k,k)
    phi = .5*eu.CM_NOM*(a*b*(np.arctan(hi)-np.arctan(lo)-g*(hi-lo))).sum(axis=1)
    delta = phi.reshape(len(grid),-1)-np.asarray(angles)[ids]
    cost = np.sum(np.sin(2*delta)**2,axis=1)

    minima = np.flatnonzero((cost<=np.r_[np.inf,cost[:-1]]) &
                            (cost<=np.r_[cost[1:],np.inf]))

    ix = np.unique(np.clip(minima[:,None]+np.arange(-6,7),0,len(grid)-1))
    candidates = np.vstack((z,grid[ix]))
    arms = l3.bragg_smooth_from_spec(spec,centre+prior*candidates,probes,
                                    finite_cone=True,ld=40.)
    dphi = np.angle(np.exp(4j*(np.angle(arms)-np.asarray(angles)[ids])))/4
    dr = np.log(np.maximum(abs(arms),1e-20)/np.asarray(lengths)[ids])
    score = np.sum(np.log1p((dr/.05)**2+(dphi/.02)**2),axis=1)
    if not np.any(np.isfinite(score)):
        raise ValueError("No valid objective depth")
    return candidates[np.argmin(np.where(np.isfinite(score),score,np.inf))].copy()
