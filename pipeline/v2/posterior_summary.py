import numpy as np
from pipeline.v2.posterior_reliability import assess_local_approximation
from pipeline.v2.up_only_marginal import apply_joint_up_only_reference


def summarize_posterior(spec,result,*,chi_infl=1.,z_scale=1.,reduced_chi2_limit=None):
    if not np.isfinite([chi_infl,z_scale]).all() or chi_infl<1 or z_scale<=0:
        raise ValueError('chi_infl >=1 and positive finite z_scale required')
    # Calibrate the reported widths after integration. Changing the temperature
    # would shift bounded means as well, unlike the development-set experiment.
    temperature=float(chi_infl)
    reliability=assess_local_approximation(result,reduced_chi2_limit=reduced_chi2_limit)
    metadata=dict(coverage_calibrated=False,exact_joint_posterior=False,temperature=temperature,
                  reported_sigma_multiplier=float(z_scale),
                  reliability=reliability,score_optimized=False)
    from pipeline.v2.branch_evidence import evidence_from_controller
    names=[f'{s[0]}.{s[1]}' for s in spec]
    metadata['branch_evidence']=evidence_from_controller(result.get('final_fit_controller'),names)
    if result.get('preprune_controller') is not None:
        metadata['preprune_branch_evidence']=evidence_from_controller(result['preprune_controller'],names)
    metadata['validity_scope']='Local numerical and integration checks, not physical-model adequacy or exhaustive basin verification'
    metadata['physical_model_adequacy_established']=False
    def refusal(reason):
        return dict(releasable=False,reason=reason,estimates=None,identifiability=None,
                    sig_raw_map=None,metadata=metadata)

    fatal=[r for r in reliability['reasons'] if r!='local_stationarity_not_demonstrated' and r!='declared_residual_adequacy_tolerance_exceeded']
    if fatal:return refusal('; '.join(fatal))
    has_h=any(s[1]=='hysteresis' for s in spec)
    down=result.get('observed_down_lenses')
    if has_h and down is None:return refusal('missing_retained_observed_down_lenses')
    down=set(down or ())
    unobserved=[s[0] for s in spec if s[1]=='hysteresis' and s[0] not in down]
    if unobserved:
        integrated=apply_joint_up_only_reference(spec,result['z'],result['cov_z'],down,temperature=temperature)
        metadata['joint_up_only']= {k:v for k,v in integrated.items() if k not in ('z','cov_z')}
        if not integrated['applied']:return refusal(integrated['reason'])
        z=np.asarray(integrated['z']);sd=np.sqrt(np.diag(integrated['cov_z']))
        metadata['method']='joint_up_only_moments_no_second_scalar_truncation'
        integration_release=bool(integrated['uncertainty_releasable'])
    else:
        from pipeline.v2.common import honest_posterior_1d
        moments=[honest_posterior_1d(float(v),float(c),float(g),float(s[4]),float(s[5]),
                                    chi_infl=chi_infl)
                 for s,v,c,g in zip(spec,result['z'],np.diag(result['cov_z']),result['grad_z'])]
        z=np.array([v for v,sd in moments]);sd=np.array([sd for v,sd in moments])
        metadata['method']='scalar_bounded_local_quadratic_approximation'
        metadata['limitations']=['Correlated active bounds are not jointly integrated']
        integration_release=True
    if len(z)!=len(spec) or not np.isfinite(z).all() or not np.isfinite(sd).all() or np.any(sd<=0):
        return refusal('nonfinite_or_nonpositive_reported_moments')
    estimates={};ident={};sigmas={}
    for (name,key,centre,prior,*_),value,sigma in zip(spec,z,sd):
        estimate=float(centre+prior*value)
        raw_sigma=float(prior*sigma)
        sigma=raw_sigma*float(z_scale)
        if not np.isfinite([estimate,sigma]).all() or sigma<=0:return refusal('invalid_physical_moments')
        estimates.setdefault(name,{})[key]=[estimate,sigma]
        sigmas[f'{name}.{key}']=raw_sigma
        ratio=sigma/prior;ident[f'{name}.{key}']='well' if ratio<.1 else 'coarse' if ratio<.5 else 'not'
    release=bool(reliability['local_approximation_releasable'] and integration_release)
    return dict(releasable=release,reason='local_approximation' if release else 'unresolved_numerical_or_bound_adequacy',
                estimates=estimates,identifiability=ident,sig_raw_map=sigmas,metadata=metadata)


def submission_posterior(spec, result, *, z_scale):
    """Preserve successful posteriors. A refused approximation is never certified.

    For a localized integration failure keep the finite joint fit and widen the
    unresolved coordinates. Failed stationarity or covariance checks are global.
    No truth, score or seed enters the decision.
    """
    chi2 = float(result["chi2_red"])
    temperature = float(np.sqrt(np.clip(chi2, 1., 2.5))) if np.isfinite(chi2) else 1.
    posterior = summarize_posterior(spec, result, chi_infl=temperature, z_scale=z_scale)
    if posterior["releasable"]:
        return posterior

    meta = posterior["metadata"]
    joint = meta.get("joint_up_only", {})
    near = joint.get("metadata", {}).get("unintegrated_bounds_within_two_sd", [])
    affected = set(near) | set(joint.get("unintegrated_active_bound_indices", []))
    if not joint.get("applied"):
        affected.update(joint.get("affected_indices", []))
    if not affected or not meta["reliability"]["local_approximation_releasable"]:
        affected = set(range(len(spec)))

    x = np.asarray(result.get("x"), dtype=float)
    z = np.asarray(result.get("z"), dtype=float)
    cov = np.asarray(result.get("cov_z"), dtype=float)
    estimates, ident, sigmas = {}, {}, {}
    widened, reset = [], []
    for i, (name, key, centre, prior, *_) in enumerate(spec):
        label = f"{name}.{key}"
        value = x[i] if x.shape == (len(spec),) else np.nan
        if not np.isfinite(value) and z.shape == (len(spec),):
            value = centre + prior * z[i]
        if not np.isfinite(value):
            value = centre
            reset.append(label)
            affected.add(i)
        if posterior["estimates"] is not None:
            mu, sigma = posterior["estimates"][name][key]
            raw = posterior["sig_raw_map"][label]
        else:
            mu = value
            var = cov[i, i] if cov.shape == (len(spec), len(spec)) else np.nan
            raw = prior * temperature * np.sqrt(var) if np.isfinite(var) and var > 0 else np.nan
            sigma = raw * z_scale
        if not np.isfinite(sigma) or sigma <= 0:
            affected.add(i)
            sigma, raw = prior, None
        if i in affected:
            mu, sigma = value, max(prior, sigma)
            widened.append(label)
        estimates.setdefault(name, {})[key] = [float(mu), float(sigma)]
        sigmas[label] = None if raw is None else float(raw)
        ident[label] = "well" if sigma < .1*prior else "coarse" if sigma < .5*prior else "not"
    meta["fallback"] = dict(reason=posterior["reason"], posterior_releasable=False,
                            affected=widened, prior_centres=reset, integration_reason=joint.get("reason"))
    meta["method"] = "finite_fit_with_conservative_prior_floor"
    meta["prior_scale_floor_parameters"] = widened
    return dict(posterior, estimates=estimates, identifiability=ident, sig_raw_map=sigmas)
