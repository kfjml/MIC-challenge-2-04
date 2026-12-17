"""Finite-budget feasible Gauss–Newton recovery with objective-verified steps."""
import numpy as np
from scipy.optimize import lsq_linear


def safeguarded_gauss_newton(batch_residual,z,bounds,jacobian,*,raw_validity=None,max_steps=8,
                              max_backtracks=16,armijo=1e-4):
    z=np.asarray(z,float).copy();lo,hi=map(lambda x:np.asarray(x,float),bounds)
    if np.any(z<lo) or np.any(z>hi) or np.any(lo>=hi):raise ValueError('Invalid initial support')
    if max_steps<0 or max_backtracks<1 or not 0<armijo<1:raise ValueError('Invalid descent budget')
    def evaluate(q):
        if raw_validity is not None and not raw_validity(q):return None
        r=np.asarray(batch_residual(q[None])[0],float)
        return r if np.isfinite(r).all() else None
    r=evaluate(z)
    if r is None:raise ValueError('Initial physical residual is invalid')
    history=[];initial=.5*float(r@r);reason='step_budget_exhausted'
    for _ in range(max_steps):
        J=np.asarray(jacobian(z));gradient=J.T@r
        if not np.isfinite(J).all():reason='nonfinite_jacobian';break
        quadratic=lsq_linear(J,-r,bounds=(lo-z,hi-z),tol=1e-10,max_iter=100)
        d=quadratic.x;slope=float(gradient@d)
        predicted=-slope-.5*float(np.sum((J@d)**2))
        entry=dict(quadratic_success=bool(quadratic.success),predicted_decrease=predicted,
                   directional_derivative=slope,accepted=False)
        history.append(entry)

        if not quadratic.success or not np.isfinite(predicted) or predicted<0:
            reason='invalid_quadratic_step';break
        if slope>=0 or np.linalg.norm(d)==0:reason='no_descent_direction';break
        cost=.5*float(r@r)
        for backtrack in range(max_backtracks):
            alpha=2.**(-backtrack);trial=np.clip(z+alpha*d,lo,hi);tr=evaluate(trial)
            if tr is None:continue
            trialcost=.5*float(tr@tr)
            if trialcost<=cost+armijo*alpha*slope and trialcost<cost:
                entry.update(accepted=True,step_fraction=alpha,actual_decrease=cost-trialcost,
                             cost_before=cost,cost_after=trialcost)
                z=trial;r=tr;break
        if not entry['accepted']:reason='line_search_failed';break
    return dict(z=z,initial_cost=initial,final_cost=.5*float(r@r),steps=history,reason=reason,
                stationarity_claimed=False)
