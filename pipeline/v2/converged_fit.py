import numpy as np
from pipeline.v2.posterior_reliability import assess_local_approximation


class UnresolvedFit(RuntimeError):
    def __init__(self, history):
        super().__init__('Fit budget exhausted without a finite locally stationary solution; uncertainty withheld')
        self.history=history


def fit_with_convergence(fitter, *args, budgets=(40,120), record=None, **options):
    if not budgets or any(type(n) is not int or n<1 for n in budgets):raise ValueError('Positive fixed evaluation budgets required')
    if 'max_nfev' in options:raise ValueError('Use budgets instead of max_nfev')
    history=[];kwargs=dict(options)
    for number,budget in enumerate(budgets):
        try:
            result=fitter(*args,max_nfev=budget,**kwargs)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            entry=dict(attempt=number+1,max_nfev=budget,error_type=type(error).__name__,
                       outcome='fitter_failed_before_reliable_result')
            history.append(entry)
            if record is not None:record(entry)
            raise UnresolvedFit(history) from error
        assessment=assess_local_approximation(result)
        fit=result.get('fit');cost=getattr(fit,'cost',float('nan'))
        if not np.isfinite(cost):
            assessment['local_approximation_releasable']=False
            assessment['reasons'].append('nonfinite_objective')
        entry=dict(attempt=number+1,max_nfev=budget,nfev=int(getattr(fit,'nfev',0)),
                   scipy_success=bool(getattr(fit,'success',False)),
                   cost=float(cost) if np.isfinite(cost) else None,assessment=assessment)
        history.append(entry)
        if record is not None:record(entry)
        if assessment['local_approximation_releasable']:
            result['convergence_attempts']=history
            return result
        point=np.asarray(result.get('z',[]),float)
        if point.size and np.isfinite(point).all():kwargs['z_init']=point.copy()
        else:break
    raise UnresolvedFit(history)
