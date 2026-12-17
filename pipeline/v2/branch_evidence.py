"""Describe explored fixed-objective candidates without posterior/coverage claims."""
import numpy as np


def summarize_branch_evidence(candidates,selected_index,*,same_objective=False,parameter_names=None):
    if not same_objective:raise ValueError('Identical frozen objective must be explicitly established')
    if not candidates or not 0<=selected_index<len(candidates):raise ValueError('Valid selected candidate required')
    selected=candidates[selected_index]
    zref=np.asarray(selected['z'],float)
    if zref.ndim!=1 or not zref.size or not np.isfinite(zref).all():raise ValueError('Selected parameter vector invalid')
    n=len(zref);names=list(parameter_names) if parameter_names is not None else [str(i) for i in range(n)]
    if len(names)!=n:raise ValueError('Parameter-name count mismatch')
    costref=float(selected['cost'])
    if not np.isfinite(costref):raise ValueError('Selected objective invalid')
    local_sd=None;cov=selected.get('cov_z')
    if cov is not None:
        cov=np.asarray(cov,float)
        if cov.shape==(n,n) and np.isfinite(cov).all() and np.all(np.diag(cov)>0):local_sd=np.sqrt(np.diag(cov))
    records=[];valid=[];stationary=[];excluded=[]
    for i,c in enumerate(candidates):
        z=np.asarray(c.get('z',[]),float);cost=c.get('cost')
        if z.shape!=(n,) or not np.isfinite(z).all() or cost is None or not np.isfinite(cost):
            excluded.append(i);continue
        label=str(c.get('label',c.get('branch',i)))
        nd=c.get('numerical_diagnostics',c.get('diagnostics',{}))
        stationary_flag=bool(nd.get('locally_stationary',False))
        delta=z-zref;gap=float(cost-costref)
        record=dict(index=i,label=label,cost=float(cost),delta_cost_from_selected=gap,
                    locally_stationary=stationary_flag,max_abs_parameter_shift_prior_units=float(np.max(abs(delta))),
                    parameter_shift_prior_units=delta.tolist(),
                    max_abs_shift_conditional_local_sd=None if local_sd is None else float(np.max(abs(delta)/local_sd)))
        records.append(record);valid.append((i,z,label))
        if stationary_flag:stationary.append((i,z,label))
    if selected_index in excluded:raise ValueError('Selected candidate excluded')
    labels=sorted({label for _,_,label in valid})
    def spread(items):
        if not items:return []
        Z=np.array([z for _,z,_ in items]);width=np.ptp(Z,axis=0)
        return [dict(parameter=names[j],min_z=float(Z[:,j].min()),max_z=float(Z[:,j].max()),
                     range_prior_units=float(width[j]),
                     range_conditional_local_sd=None if local_sd is None else float(width[j]/local_sd[j])) for j in range(n)]
    return dict(selected_index=int(selected_index),selected_label=str(selected.get('label',selected.get('branch',selected_index))),
                candidate_count=len(candidates),valid_candidate_count=len(valid),excluded_indices=excluded,
                distinct_start_labels=labels,distinct_start_count=len(labels),
                independent_start_comparison_available=len(labels)>1,
                stationary_alternative_start_comparison_available=len({label for _,_,label in stationary})>1,
                stationary_candidate_count=len(stationary),
                selected_chi2_red=float(selected['chi2_red']) if selected.get('chi2_red') is not None else None,
                selected_cost_minus_best_observed=float(costref-min(r['cost'] for r in records)),
                physical_model_adequacy_established=False,
                lower_objective_nonstationary_indices=[r['index'] for r in records if r['delta_cost_from_selected']<0 and not r['locally_stationary']],
                candidates=records,all_candidate_spread=spread(valid),stationary_candidate_spread=spread(stationary),
                selected_locally_stationary=bool(selected.get('numerical_diagnostics',selected.get('diagnostics',{})).get('locally_stationary',False)),
                basin_adequacy_proven=False,global_convergence_proven=False,coverage_calibrated=False,
                uncertainty_modified=False,posterior_mixture_weights_computed=False,
                interpretation='Descriptive evidence from attempted starts on one identical objective; unvisited basins remain unknown',
                local_sd_interpretation='Conditional local reference SD for comparison only, not a marginalized uncertainty claim',
                limitations=['Start labels do not establish statistically independent or exhaustive basin exploration',
                             'Observed spread is not a posterior SD, calibrated interval, or mathematical error bound',
                             'Stationarity and small residuals do not establish uniqueness or correct physical branch'])


def evidence_from_controller(controller,parameter_names=None):
    """Extract one fixed-objective controller call; never pool pre/postpruning."""
    if not isinstance(controller,dict):
        return dict(available=False,basin_adequacy_proven=False,reason='No controller history supplied')
    history=controller.get('history',[])
    snapshots=[event for event in history if event.get('event')=='fit_snapshot']
    selections=[event for event in history if event.get('event')=='final_fit_selection']
    if not snapshots or not selections or selections[-1].get('selected') is None:
        return dict(available=False,basin_adequacy_proven=False,reason='No complete selected fixed-objective history')
    report=summarize_branch_evidence(snapshots,selections[-1]['selected'],same_objective=True,parameter_names=parameter_names)
    report['available']=True
    return report
