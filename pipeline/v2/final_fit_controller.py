import numpy as np
from pipeline.v2.converged_fit import fit_with_convergence, UnresolvedFit
from pipeline.v2.objective_branches import screen_objective_branches
from pipeline.v2.posterior_reliability import choose_stationary_candidate


def fit_final_with_branches(fitter, *args, objective_indices=None,
                           budgets=(40,120), branch_budgets=(120,),
                           enable_branches=True, residual_trigger=1.,
                           branch_policy="on_residual",
                           model_bundle=None, screen_options=None, record=None,
                           additional_starts=(),
                           **options):
    if branch_policy not in ('on_residual','verify_objective'):
        raise ValueError('Unknown deterministic branch verification policy')
    if not np.isfinite(residual_trigger) or residual_trigger<=0:
        raise ValueError('Positive finite engineering residual trigger required')
    history=[];candidates=[];labels=[];latest=[]
    def emit(entry):
        history.append(entry)
        if record is not None:
            try:record(entry)
            except Exception as error:
                raise RuntimeError('Fit diagnostic persistence failed; no release') from error
    def wrapped(*aa,**kw):
        result=fitter(*aa,**kw);latest.append(result);candidates.append(result);labels.append(current_label[0])

        cost=float(getattr(result.get('fit'),'cost',np.nan))
        snapshot=dict(event='fit_snapshot',branch=current_label[0],max_nfev=kw['max_nfev'],
            cost=cost if np.isfinite(cost) else None,numerical_diagnostics=result.get('numerical_diagnostics',{}))
        for key in ('z','cov_z','grad_z','chi2_red'):
            value=result.get(key)
            if value is not None:
                value=np.asarray(value,float)
                snapshot[key]=value.tolist() if np.isfinite(value).all() else None
        raw=result.get('raw_residuals');snapshot['raw_residuals_finite']=bool(raw is not None and np.isfinite(raw).all())
        emit(snapshot);return result
    def run(label,attempt_budgets,opts):
        current_label[0]=label
        try:return fit_with_convergence(wrapped,*args,budgets=attempt_budgets,
            record=lambda entry:emit(dict(event='convergence_attempt',branch=label,**entry)),**opts)
        except UnresolvedFit:

            return None
    def last_finite_point():
        for attempted in reversed(latest):
            point=np.asarray(attempted.get('z',[]),float)
            if point.ndim==1 and point.size and np.isfinite(point).all():return attempted
        return None
    current_label=['initial'];initial=run('initial',budgets,dict(options))
    reference=initial or last_finite_point()
    def poor(result):
        if result is None:return True
        chi=result.get('chi2_red',np.nan)
        return not np.isfinite(chi) or chi>residual_trigger
    if enable_branches and (initial is None or poor(initial)):
        for label,start in additional_starts:
            point=np.asarray(start,float)
            if not isinstance(label,str) or not label or point.ndim!=1 or not point.size or not np.isfinite(point).all():
                raise ValueError('Current-run starts require a label and finite parameter vector')
            if reference is not None and point.shape!=np.asarray(reference.get('z',[])).shape:
                raise ValueError('Current-run start parameter shape differs from fit')
            opts=dict(options);opts['z_init']=point.copy()
            run('current_run_'+label,branch_budgets,opts)
        interim=choose_stationary_candidate(candidates)
        initial=candidates[interim['selected']] if interim['selected'] is not None else None
        reference=initial or last_finite_point() or reference
        emit(dict(event='current_run_start_selection',selected=interim['selected'],
                  outcome=interim['outcome'],labels=list(labels)))
    screening=None
    if enable_branches and reference is not None:
        need_search=branch_policy == "verify_objective" or initial is None or poor(initial)
        if need_search:
            point=np.asarray(reference.get('z',[]),float)
            bundle=model_bundle if model_bundle is not None else reference.get('model')
            if point.size and np.isfinite(point).all() and bundle is not None and objective_indices is not None:
                try:
                    screening=screen_objective_branches(bundle['batch_residual'],point,
                        (bundle['lower'],bundle['upper']),objective_indices,**(screen_options or {}))
                except (ValueError,FloatingPointError,np.linalg.LinAlgError) as error:
                    emit(dict(event='objective_branch_screen_failure',error_type=type(error).__name__))
                if screening is not None:
                    emit(dict(event='objective_branch_screen',initial_cost=screening['initial_cost'],
                        triggered=screening['triggered'],engineering_residual_trigger=residual_trigger,
                        branch_policy=branch_policy,
                        candidates=[dict(cost=c['cost'],z=np.asarray(c['z']).tolist()) for c in screening['candidates']]))
                    followups=list(screening['followups'])
                    if branch_policy == 'verify_objective':


                        followups=[dict(label=f'objective_verify_{i}',z=c['z'])
                                   for i,c in enumerate(screening['candidates'])]
                        lo,hi=np.asarray(bundle['lower']),np.asarray(bundle['upper'])
                        eps=np.minimum(1e-4,(hi-lo)*1e-4)
                        followups.append(dict(label='nominal_verify_control',
                                              z=np.clip(np.zeros_like(point),lo+eps,hi-eps)))
                    if initial is None and not followups:


                        lo,hi=np.asarray(bundle['lower']),np.asarray(bundle['upper'])
                        followups=[dict(label='nominal_failure_control',z=np.clip(np.zeros_like(point),lo+1e-4,hi-1e-4))]
                    for candidate in followups:
                        opts=dict(options);opts['z_init']=np.asarray(candidate['z']).copy()
                        run(candidate['label'],branch_budgets,opts)
            else:
                emit(dict(event='objective_branch_screen_unavailable',reason='missing finite point, exact model bundle, or objective indices'))
    selection=choose_stationary_candidate(candidates)
    emit(dict(event='final_fit_selection',selected=selection['selected'],labels=labels,
              assessments=selection['assessments'],outcome=selection['outcome']))
    if selection['selected'] is None:raise UnresolvedFit(history)
    chosen=candidates[selection['selected']]
    chosen['final_fit_controller']=dict(history=history,selected_label=labels[selection['selected']],
        candidate_count=len(candidates),branches_enabled=bool(enable_branches),
        engineering_residual_trigger=residual_trigger,branch_policy=branch_policy,coverage_calibrated=False,
        selection='minimum identical objective among finite locally releasable fits')
    return chosen
