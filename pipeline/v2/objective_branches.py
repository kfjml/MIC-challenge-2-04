import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc
from pipeline.v2.numerics import central_jacobian


def screen_objective_branches(batch_residual, z, bounds, objective_indices, *,
                              sobol_power=9, refine_count=16, retain=6,
                              max_nfev=45, distinct_distance=.15,
                              improvement_tolerance=.005, include_nominal=True):
    z=np.asarray(z,float);lo,hi=map(lambda x:np.asarray(x,float),bounds)
    ids=np.asarray(objective_indices,int)
    if ids.shape!=(3,) or len(set(ids))!=3 or np.any(ids<0) or np.any(ids>=len(z)):
        raise ValueError('Exactly three distinct objective gain/width/height indices required')
    if lo.shape!=z.shape or hi.shape!=z.shape or not np.all(np.isfinite([z,lo,hi])) or np.any(lo>=hi) or np.any(z<lo) or np.any(z>hi):
        raise ValueError('Finite feasible start and strictly ordered bounds required')
    if not 0<=sobol_power<=16 or refine_count<1 or retain<1 or max_nfev<1 or distinct_distance<=0 or improvement_tolerance<0:
        raise ValueError('Invalid screen budget or tolerance')
    def expand(v):q=z.copy();q[ids]=v;return q
    def evaluate(Z):
        r=np.asarray(batch_residual(np.atleast_2d(Z)),float)
        if r.ndim!=2 or len(r)!=len(np.atleast_2d(Z)) or not np.all(np.isfinite(r)):
            raise ValueError('Residual batch must be finite and retain batch axis')
        return r
    def cost(Z):return .5*np.sum(evaluate(Z)**2,axis=1)
    initial_cost=float(cost(z)[0]);eps=np.minimum(1e-4,(hi-lo)*1e-4)
    points=qmc.Sobol(3,scramble=True,seed=0).random_base2(sobol_power)
    points=lo[ids]+eps[ids]+points*(hi[ids]-lo[ids]-2*eps[ids])
    points=np.vstack([z[ids],np.clip(np.zeros(3),lo[ids]+eps[ids],hi[ids]-eps[ids]),points])
    costs=[]
    for i in range(0,len(points),32):
        Z=np.repeat(z[None],len(points[i:i+32]),axis=0);Z[:,ids]=points[i:i+32];costs.extend(cost(Z))
    starts=[]
    for i in np.argsort(costs):
        if all(np.linalg.norm(points[i]-p)>.6 for p in starts):starts.append(points[i])
        if len(starts)>=refine_count:break
    candidates=[]
    for p in starts:
        f=least_squares(lambda v:evaluate(expand(v))[0],p,
            jac=lambda v:central_jacobian(evaluate,expand(v),ids)[:,ids],
            bounds=(lo[ids],hi[ids]),x_scale='jac',max_nfev=max_nfev)
        candidates.append(dict(z=expand(f.x),cost=float(f.cost),success=bool(f.success),nfev=int(f.nfev)))
    candidates.sort(key=lambda c:c['cost']);distinct=[]
    for c in candidates:
        if all(np.linalg.norm(c['z'][ids]-p['z'][ids])>distinct_distance for p in distinct):distinct.append(c)
        if len(distinct)>=retain:break
    triggered=bool(distinct and initial_cost-distinct[0]['cost']>improvement_tolerance)


    followups=[dict(label=f'objective_branch_{i}',**c) for i,c in enumerate(distinct)] if triggered else []
    if triggered and include_nominal:
        nominal=np.clip(np.zeros_like(z),lo+eps,hi-eps)
        followups.append(dict(label='nominal_control',z=nominal,cost=float(cost(nominal)[0]),success=None,nfev=0))
    return dict(initial_cost=initial_cost,triggered=triggered,candidates=distinct,followups=followups,
                objective_indices=ids.tolist(),selection='conditional screen only; retain baseline and select full refits by identical objective',
                truth_used=False,global_convergence_proven=False)


def select_stationary_branch(candidates):
    accepted=[]
    for c in candidates:
        d=c.get('diagnostics',{})
        if c.get('success') is not True or d.get('locally_stationary') is not True:
            continue
        try:
            if not np.isfinite(float(c['cost'])) or not np.all(np.isfinite(np.asarray(c['z'],float))):continue
        except (KeyError,TypeError,ValueError):continue
        accepted.append(c)
    if not accepted:raise ValueError('No finite converged stationary branch; unresolved fit')
    return min(accepted,key=lambda c:float(c['cost']))
