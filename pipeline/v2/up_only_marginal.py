import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import log_ndtr,logsumexp
from pipeline.v2.numerics import scalar_bounded_moments


def _log_interval_mass(a,b):
    if a>=b:raise ValueError('Ordered Gaussian interval required')
    if a>0:a,b=-b,-a
    lb,la=log_ndtr(b),log_ndtr(a)
    return float(lb+np.log(-np.expm1(la-lb)))


def up_only_gain_hysteresis(e_mean,e_sigma,*,gain_mean=1.,gain_sigma=.05,
                            gain_bounds=(.875,1.125),h_bounds=(.0005,.005),order=48):
    values=np.asarray([e_mean,e_sigma,gain_mean,gain_sigma,*gain_bounds,*h_bounds],float)
    if not np.isfinite(values).all() or e_sigma<=0 or gain_sigma<=0:
        raise ValueError('Finite inputs and positive likelihood/prior scales required')
    gl,gu=gain_bounds;hl,hu=h_bounds
    if gl>=gu or hl>=hu or hl<=-1 or order<8:raise ValueError('Invalid support or quadrature order')
    nodes,weights=leggauss(order);h=(hl+hu)/2+(hu-hl)/2*nodes;q=1+h


    se2=e_sigma**2;sg2=gain_sigma**2
    var=1/(q*q/se2+1/sg2);mu=var*(q*e_mean/se2+gain_mean/sg2)
    total=se2+q*q*sg2
    logw=np.log(weights)-.5*(np.log(total)+(e_mean-q*gain_mean)**2/total)
    gm=[];gv=[]
    for i in range(order):
        sd=np.sqrt(var[i]);logw[i]+=_log_interval_mass((gl-mu[i])/sd,(gu-mu[i])/sd)
        mean,sd=scalar_bounded_moments(mu[i],var[i],0.,gl,gu)
        gm.append(mean);gv.append(sd*sd)
    gm=np.asarray(gm);gv=np.asarray(gv);w=np.exp(logw-logsumexp(logw))
    conditional=np.column_stack((gm,h,q*gm));mean=w@conditional
    d=conditional-mean;cov=(d*w[:,None]).T@d

    cov[0,0]+=w@gv;cov[0,2]+=w@(q*gv);cov[2,0]=cov[0,2];cov[2,2]+=w@(q*q*gv)
    return dict(names=['gain','hysteresis','effective_gain'],mean=mean,covariance=cov,
                metadata=dict(method='bounded_gain_uniform_h_scalar_effective_gain_likelihood',
                              input_is_likelihood_not_posterior=True,quadrature_order=order,
                              artificial_precision_added=False,coverage_calibrated=False,
                              limitations=['Requires Gaussian scalar effective-gain likelihood',
                                           'Does not by itself propagate other lens or camera nuisance correlations',
                                           'Imaging-model discrepancy is not corrected']))


def marginalize_reference_posterior(mean,covariance,gain_index,h_index,*,
                                    reference_h,gain_mean=1.,gain_sigma=.05,
                                    gain_bounds=(.875,1.125),h_bounds=(.0005,.005),
                                    e_order=48,h_order=48):
    from numpy.polynomial.hermite import hermgauss
    mean=np.asarray(mean,float);covariance=np.asarray(covariance,float)
    n=len(mean);gi,hi=gain_index,h_index
    if covariance.shape!=(n,n) or gi==hi or not 0<=gi<n or not 0<=hi<n:
        raise ValueError('Invalid Gaussian dimensions or parameter indices')
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError('Finite reference moments required')
    var=covariance[gi,gi];gl,gu=gain_bounds;hl,hu=h_bounds
    if var<=0 or gain_sigma<=0 or reference_h<=-1 or hl<=-1 or hl>=hu:
        raise ValueError('Positive scales and physical support required')
    if mean[gi]-8*np.sqrt(var)<=gl or mean[gi]+8*np.sqrt(var)>=gu:
        raise ValueError('Reference gain support truncation is material; use bounded joint likelihood integration')
    rest=np.array([i for i in range(n) if i not in (gi,hi)],int)
    slope=covariance[rest,gi]/var
    conditional=covariance[np.ix_(rest,rest)]-np.outer(covariance[rest,gi],covariance[rest,gi])/var
    if np.linalg.eigvalsh(conditional).min(initial=0)<-1e-10*max(1.,np.max(abs(covariance))):
        raise ValueError('Reference conditional covariance is not positive semidefinite')
    en,ew=hermgauss(e_order);hn,hw=leggauss(h_order)
    reference_gain=mean[gi]+np.sqrt(2*var)*en
    h=(hl+hu)/2+(hu-hl)/2*hn
    gr,hh=np.meshgrid(reference_gain,h,indexing='ij');gr=gr.ravel();hh=hh.ravel()
    qref=1+reference_h;gain=qref*gr/(1+hh)
    logweight=(np.log(ew)[:,None]+np.log(hw)[None,:]).ravel()
    logweight+=np.log(qref/(1+hh))-.5*((gain-gain_mean)/gain_sigma)**2+.5*((gr-gain_mean)/gain_sigma)**2
    logweight[(gain<gl)|(gain>gu)]=-np.inf
    if not np.isfinite(logweight).any():raise ValueError('No valid reweighted support')
    w=np.exp(logweight-logsumexp(logweight))
    samples=np.tile(mean,(len(w),1));samples[:,gi]=gain;samples[:,hi]=hh
    samples[:,rest]=mean[rest]+(gr-mean[gi])[:,None]*slope
    updated_mean=w@samples;delta=samples-updated_mean
    updated_cov=(delta*w[:,None]).T@delta;updated_cov[np.ix_(rest,rest)]+=conditional
    return dict(mean=updated_mean,covariance=updated_cov,metadata=dict(
        method='single_up_only_prior_reweighted_gaussian_reference',
        reference_h=float(reference_h),gain_index=int(gi),h_index=int(hi),
        quadrature_weight_ess=float(1/np.sum(w*w)),quadrature_nodes=int(len(w)),
        ess_interpretation='Deterministic quadrature concentration diagnostic, not Monte Carlo sample size',
        artificial_precision_added=False,coverage_calibrated=False,exact_joint_posterior=False,
        limitations=['Reference effective-gain/other-parameter posterior approximated Gaussian',
                     'Other coordinate bounds not integrated','Sequential multi-lens applications are moment approximations',
                     'Requires reference gain support to be at least eight SD from boundaries']))


def checked_reference_marginal(mean,covariance,gain_index,h_index,**kwargs):
    order=kwargs.pop('order',32);tolerance=kwargs.pop('tolerance',1e-5)
    low=marginalize_reference_posterior(mean,covariance,gain_index,h_index,e_order=order,h_order=order,**kwargs)
    high=marginalize_reference_posterior(mean,covariance,gain_index,h_index,e_order=2*order,h_order=2*order,**kwargs)
    scale=np.sqrt(np.maximum(np.diag(high['covariance']),np.finfo(float).tiny))
    dm=float(np.max(abs(high['mean']-low['mean'])/scale))
    dc=float(np.max(abs(high['covariance']-low['covariance'])/np.outer(scale,scale)))
    if max(dm,dc)>tolerance:
        raise ValueError(f'Prior reweighting quadrature not converged: mean={dm:g}, covariance={dc:g}')
    high['metadata'].update(order_doubling_mean_sd_difference=dm,
                            order_doubling_covariance_correlation_difference=dc,
                            quadrature_tolerance=tolerance,quadrature_converged=True)
    return high


def apply_single_up_only_reference(spec,z,cov_z,has_down):
    candidates=[j for j,s in enumerate(spec) if s[1]=='hysteresis' and s[0] not in has_down]
    if not candidates:return dict(applied=False,reason='no_up_only_hysteresis',z=np.asarray(z),cov_z=np.asarray(cov_z))
    if len(candidates)!=1:
        return dict(applied=False,reason='multiple_up_only_lenses_require_joint_bounded_integration',
                    affected_indices=candidates,uncertainty_releasable=False,z=np.asarray(z),cov_z=np.asarray(cov_z))
    hi=candidates[0];name=spec[hi][0];gi=next(i for i,s in enumerate(spec) if s[:2]==(name,'gain') or tuple(s[:2])==(name,'gain'))
    centre=np.asarray([s[2] for s in spec]);prior=np.asarray([s[3] for s in spec])
    mean=centre+prior*np.asarray(z);cov=prior[:,None]*np.asarray(cov_z)*prior[None,:]
    gb=tuple(centre[gi]+prior[gi]*np.asarray(spec[gi][4:6]));hb=tuple(centre[hi]+prior[hi]*np.asarray(spec[hi][4:6]))
    try:
        result=checked_reference_marginal(mean,cov,gi,hi,reference_h=float(mean[hi]),
                                         gain_mean=float(centre[gi]),gain_sigma=float(prior[gi]),gain_bounds=gb,h_bounds=hb)
    except ValueError as error:
        return dict(applied=False,reason=str(error),affected_indices=[gi,hi],uncertainty_releasable=False,
                    z=np.asarray(z),cov_z=np.asarray(cov_z))
    return dict(applied=True,z=(result['mean']-centre)/prior,
                cov_z=result['covariance']/prior[:,None]/prior[None,:],metadata=result['metadata'],
                affected_indices=[gi,hi],coverage_calibrated=False)


def joint_reference_marginal(mean,covariance,gain_indices,h_indices,*,reference_h,
                             gain_means,gain_sigmas,gain_bounds,h_bounds,order=8):
    import itertools
    from numpy.polynomial.hermite import hermgauss
    mean=np.asarray(mean,float);C=np.asarray(covariance,float)
    gi=np.asarray(gain_indices,int);hi=np.asarray(h_indices,int);k=len(gi);n=len(mean)
    if not 1<=k<=3 or len(hi)!=k or len(set(gi.tolist()+hi.tolist()))!=2*k:
        raise ValueError('One to three distinct gain/hysteresis pairs required')
    if C.shape!=(n,n) or not np.isfinite(C).all() or not np.isfinite(mean).all():raise ValueError('Invalid reference moments')
    gm=np.asarray(gain_means);gs=np.asarray(gain_sigmas);gb=np.asarray(gain_bounds);hb=np.asarray(h_bounds);rh=np.asarray(reference_h)
    if any(v.shape!=(k,) for v in (gm,gs,rh)) or gb.shape!=(k,2) or hb.shape!=(k,2):raise ValueError('Invalid prior shapes')
    if np.any(gs<=0) or np.any(gb[:,0]>=gb[:,1]) or np.any(hb[:,0]>=hb[:,1]) or np.any(hb[:,0]<=-1) or np.any(rh<=-1):raise ValueError('Invalid priors')
    Cgg=C[np.ix_(gi,gi)];L=np.linalg.cholesky(Cgg);sd=np.sqrt(np.diag(Cgg))
    if np.any(mean[gi]-8*sd<=gb[:,0]) or np.any(mean[gi]+8*sd>=gb[:,1]):
        raise ValueError('Reference gain support truncation is material; bounded joint likelihood required')
    rest=np.array([i for i in range(n) if i not in set(gi.tolist()+hi.tolist())],int)
    K=np.linalg.solve(Cgg,C[np.ix_(gi,rest)]).T
    conditional=C[np.ix_(rest,rest)]-K@C[np.ix_(gi,rest)]
    if len(rest) and np.linalg.eigvalsh(conditional).min() < -1e-10*max(1.,np.max(abs(C))):raise ValueError('Indefinite conditional covariance')
    en,ew=hermgauss(order);hn,hw=leggauss(order)
    indices=np.array(list(itertools.product(range(order),repeat=k)),int)
    refnodes=mean[gi]+np.sqrt(2)*en[indices]@L.T
    reflog=np.log(ew[indices]).sum(axis=1)
    hnodes=(hb[:,0]+hb[:,1])/2+(hb[:,1]-hb[:,0])/2*hn[indices]
    hlog=np.log(hw[indices]).sum(axis=1)
    qref=1+rh;q=1+hnodes

    origin=np.r_[mean[gi],mean[gi],(hb[:,0]+hb[:,1])/2]
    peak=-np.inf;sw=0.;sw2=0.;sx=np.zeros(3*k);sxx=np.zeros((3*k,3*k));count=0
    for gr,le in zip(refnodes,reflog):
        newg=qref*gr/q
        lw=le+hlog+np.sum(np.log(qref/q)-.5*((newg-gm)/gs)**2+.5*((gr-gm)/gs)**2,axis=1)
        lw[np.any((newg<gb[:,0])|(newg>gb[:,1]),axis=1)]=-np.inf
        local=float(np.max(lw))
        if not np.isfinite(local):continue
        newpeak=max(peak,local);factor=np.exp(peak-newpeak)
        sw*=factor;sw2*=factor*factor;sx*=factor;sxx*=factor;peak=newpeak
        weights=np.exp(lw-peak)
        samples=np.column_stack((np.broadcast_to(gr,newg.shape),newg,hnodes))-origin
        sw+=weights.sum();sw2+=weights@weights;sx+=weights@samples;sxx+=(samples*weights[:,None]).T@samples;count+=len(weights)
    if sw==0:raise ValueError('No valid joint support')
    delta=sx/sw;reduced_mean=origin+delta;reduced_cov=sxx/sw-np.outer(delta,delta)
    result_mean=mean.copy();result_mean[gi]=reduced_mean[k:2*k];result_mean[hi]=reduced_mean[2*k:]
    result_mean[rest]+=K@(reduced_mean[:k]-mean[gi])
    result_cov=np.zeros_like(C);updated=np.r_[gi,hi]
    result_cov[np.ix_(updated,updated)]=reduced_cov[k:,k:]
    result_cov[np.ix_(rest,rest)]=conditional+K@reduced_cov[:k,:k]@K.T
    result_cov[np.ix_(rest,updated)]=K@reduced_cov[:k,k:]
    result_cov[np.ix_(updated,rest)]=result_cov[np.ix_(rest,updated)].T
    return dict(mean=result_mean,covariance=result_cov,metadata=dict(
        method='joint_up_only_product_prior_reweighted_gaussian_reference',lenses=k,
        quadrature_order=order,quadrature_nodes=count,quadrature_weight_ess=float(sw*sw/sw2),
        ess_interpretation='Deterministic quadrature concentration, not Monte Carlo sample size',
        exact_joint_posterior=False,coverage_calibrated=False,artificial_precision_added=False,
        limitations=['Joint reference posterior approximated Gaussian','Other coordinate bounds not integrated']))


def checked_joint_reference_marginal(mean,covariance,gain_indices,h_indices,**kwargs):
    tolerance=kwargs.pop('tolerance',1e-5)
    low=joint_reference_marginal(mean,covariance,gain_indices,h_indices,order=6,**kwargs)
    for order in (8,12):
        high=joint_reference_marginal(mean,covariance,gain_indices,h_indices,order=order,**kwargs)
        scale=np.sqrt(np.maximum(np.diag(high['covariance']),np.finfo(float).tiny))
        dm=float(np.max(abs(high['mean']-low['mean'])/scale))
        dc=float(np.max(abs(high['covariance']-low['covariance'])/np.outer(scale,scale)))
        if max(dm,dc)<=tolerance:
            high['metadata'].update(quadrature_converged=True,order_check_mean_sd_difference=dm,
                                    order_check_covariance_correlation_difference=dc,quadrature_tolerance=tolerance)
            return high
        low=high
    raise ValueError(f'Joint quadrature did not converge by order12: mean={dm:g}, covariance={dc:g}')


def apply_joint_up_only_reference(spec,z,cov_z,has_down,*,temperature=1.):
    """Joint normalized fitter adapter with explicit nonselected-bound refusal."""
    if not np.isfinite(temperature) or temperature<=0:raise ValueError('Positive finite temperature required')
    z=np.asarray(z,float);cov_z=np.asarray(cov_z,float)*temperature**2
    hs=[j for j,s in enumerate(spec) if s[1]=='hysteresis' and s[0] not in has_down]
    if not hs:return dict(applied=False,reason='no_up_only_hysteresis',z=z,cov_z=cov_z)
    gs=[next(i for i,s in enumerate(spec) if s[0]==spec[h][0] and s[1]=='gain') for h in hs]
    def refused(reason,**extra):return dict(applied=False,reason=reason,affected_indices=gs+hs,uncertainty_releasable=False,z=z,cov_z=cov_z,**extra)
    if len(hs)>3:return refused('more_than_three_up_only_lenses_not_implemented')
    lower=np.array([s[4] for s in spec]);upper=np.array([s[5] for s in spec])
    other=[i for i in range(len(spec)) if i not in gs+hs]


    active=[i for i in other if min(z[i]-lower[i],upper[i]-z[i])<1e-3]
    if active:return refused('other_active_bounds_require_joint_bounded_integration',unintegrated_active_bound_indices=active)
    centre=np.array([s[2] for s in spec]);prior=np.array([s[3] for s in spec]);mean=centre+prior*z
    covariance=prior[:,None]*cov_z*prior[None,:]
    kwargs=dict(reference_h=mean[hs],gain_means=centre[gs],gain_sigmas=prior[gs]*temperature,
                gain_bounds=np.column_stack((centre[gs]+prior[gs]*lower[gs],centre[gs]+prior[gs]*upper[gs])),
                h_bounds=np.column_stack((centre[hs]+prior[hs]*lower[hs],centre[hs]+prior[hs]*upper[hs])))
    try:
        try:q=checked_joint_reference_marginal(mean,covariance,gs,hs,**kwargs)
        except ValueError as error:
            if 'Reference gain support truncation' not in str(error):raise
            from pipeline.v2.bounded_gain_marginal import checked_bounded_joint_reference
            q=checked_bounded_joint_reference(mean,covariance,gs,hs,**kwargs)
    except (ValueError,np.linalg.LinAlgError) as error:return refused(str(error))
    updated=(q['mean']-centre)/prior;updated_cov=q['covariance']/prior[:,None]/prior[None,:]
    sd=np.sqrt(np.maximum(np.diag(updated_cov),0))
    near=[i for i in other if updated[i]-2*sd[i]<lower[i] or updated[i]+2*sd[i]>upper[i]]
    if len(near)==1:


        from pipeline.v2.bounded_nuisance_reference import checked_joint_reference_with_bound
        bi=near[0]
        try:
            q=checked_joint_reference_with_bound(mean,covariance,gs,hs,**kwargs,
                bounded_index=bi,bounded_limits=(centre[bi]+prior[bi]*lower[bi],centre[bi]+prior[bi]*upper[bi]))
        except (ValueError,np.linalg.LinAlgError) as error:return refused(str(error))
        updated=(q['mean']-centre)/prior;updated_cov=q['covariance']/prior[:,None]/prior[None,:]
        sd=np.sqrt(np.maximum(np.diag(updated_cov),0))
        near=[i for i in other if i!=bi and (updated[i]-2*sd[i]<lower[i] or updated[i]+2*sd[i]>upper[i])]
    q['metadata']['unintegrated_bounds_within_two_sd']=near
    q['metadata']['temperature']=float(temperature)
    q['metadata']['temperature_policy']='Reference covariance and Gaussian gain-prior variance scaled together; uniform h support unchanged'
    return dict(applied=True,z=updated,cov_z=updated_cov,affected_indices=gs+hs,metadata=q['metadata'],
                uncertainty_releasable=not near,coverage_calibrated=False,
                reason='unintegrated_bounds_within_two_sd' if near else 'joint_reference_approximation')
