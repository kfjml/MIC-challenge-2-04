from __future__ import annotations
import numpy as np


def assess_local_approximation(result, *, reduced_chi2_limit=None):
    reasons=[];arrays={}
    for key in ('z','cov_z','grad_z','raw_residuals'):
        value=result.get(key)
        try:array=np.asarray(value,dtype=float) if value is not None else None
        except (ValueError,TypeError):array=None
        arrays[key]=array
        if array is None or not np.isfinite(array).all():
            reasons.append('missing_or_nonfinite_'+key)
    z=arrays['z'];cov=arrays['cov_z'];grad=arrays['grad_z'];raw=arrays['raw_residuals']
    n=z.size if z is not None and z.ndim==1 and z.size>0 else None
    if n is None:reasons.append('invalid_or_empty_parameter_shape')
    if grad is None or n is None or grad.shape!=(n,):reasons.append('invalid_gradient_shape')
    if raw is None or raw.ndim!=1 or raw.size==0:reasons.append('invalid_or_empty_residual_shape')
    if cov is not None:
        if n is None or cov.shape!=(n,n):
            reasons.append('invalid_covariance_shape')
        elif np.isfinite(cov).all():
            scale=max(float(np.max(abs(cov))),np.finfo(float).tiny)
            if not np.allclose(cov,cov.T,rtol=1e-8,atol=1e-12*scale):
                reasons.append('asymmetric_covariance')
            if np.linalg.eigvalsh((cov+cov.T)/2).min() < -1e-10*scale:
                reasons.append('indefinite_covariance')
            if np.any(np.diag(cov)<=0):
                reasons.append('nonpositive_marginal_variance')
    numerical=result.get('numerical_diagnostics',{})
    if not isinstance(numerical,dict) or not numerical.get('locally_stationary',False):
        reasons.append('local_stationarity_not_demonstrated')
    chi=result.get('chi2_red')
    try:chi=np.asarray(chi,dtype=float) if chi is not None else None
    except (ValueError,TypeError):chi=None
    if chi is None or chi.ndim!=0 or not np.isfinite(chi):
        reasons.append('missing_or_nonfinite_reduced_chi2')
    elif chi<0:
        reasons.append('negative_reduced_chi2')
    elif reduced_chi2_limit is not None:
        if not np.isfinite(reduced_chi2_limit) or reduced_chi2_limit<=0:
            raise ValueError('Adequacy tolerance must be positive and finite')
        if chi>reduced_chi2_limit:
            reasons.append('declared_residual_adequacy_tolerance_exceeded')
    return dict(local_approximation_releasable=not reasons,reasons=reasons,
                coverage_calibrated=False,exact_joint_posterior=False,
                residual_adequacy_assessed=reduced_chi2_limit is not None,
                reduced_chi2_limit=reduced_chi2_limit,
                residual_threshold_interpretation='Engineering tolerance; not an independence-based chi-square test',
                limitations=['Necessary numerical checks cannot establish model correctness',
                             'Correlated bounds and structurally unidentifiable nuisance directions require separate analysis'])


def choose_stationary_candidate(candidates, *, reduced_chi2_limit=None):
    assessments=[];valid=[]
    for i,candidate in enumerate(candidates):
        assessment=assess_local_approximation(candidate,reduced_chi2_limit=reduced_chi2_limit)
        fit=candidate.get('fit');cost=getattr(fit,'cost',candidate.get('cost',float('nan')))
        if not np.isfinite(cost):
            assessment['reasons'].append('missing_or_nonfinite_objective')
            assessment['local_approximation_releasable']=False
        assessments.append(assessment)
        if assessment['local_approximation_releasable']:valid.append((float(cost),i))
    selected=min(valid)[1] if valid else None
    return dict(selected=selected,assessments=assessments,
                outcome='stationary_candidate' if selected is not None else 'unresolved_fit_do_not_claim_valid_uncertainty')
