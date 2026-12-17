import itertools
import numpy as np
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp
from pipeline.v2.numerics import scalar_bounded_moments


def joint_reference_with_bound(mean,covariance,gain_indices,h_indices,*,reference_h,
                              gain_means,gain_sigmas,gain_bounds,h_bounds,
                              bounded_index,bounded_limits,order=8):
    from pipeline.v2.up_only_marginal import _log_interval_mass
    mean=np.asarray(mean,float);C=np.asarray(covariance,float);gi=np.asarray(gain_indices,int);hi=np.asarray(h_indices,int)
    k=len(gi);n=len(mean);bi=int(bounded_index)
    if not 1<=k<=3 or len(hi)!=k or len(set(gi.tolist()+hi.tolist()+[bi]))!=2*k+1:raise ValueError('One to three UP-only pairs and one distinct bounded nuisance required')
    if C.shape!=(n,n) or not np.isfinite(C).all() or not np.isfinite(mean).all():raise ValueError('Invalid reference moments')
    gm=np.asarray(gain_means,float);gs=np.asarray(gain_sigmas,float);gb=np.asarray(gain_bounds,float);hb=np.asarray(h_bounds,float);rh=np.asarray(reference_h,float)
    lo,up=map(float,bounded_limits)
    if not np.isfinite([lo,up]).all() or lo>=up:raise ValueError('Invalid nuisance bounds')
    Cgg=C[np.ix_(gi,gi)];L=np.linalg.cholesky(Cgg);sd=np.sqrt(np.diag(Cgg))
    if np.any(mean[gi]-8*sd<=gb[:,0]) or np.any(mean[gi]+8*sd>=gb[:,1]):
        raise ValueError('Joint material gain bounds and additional nuisance bound are unsupported')
    rest=np.array([i for i in range(n) if i not in set(gi.tolist()+hi.tolist())],int);b=int(np.flatnonzero(rest==bi)[0])
    K=np.linalg.solve(Cgg,C[np.ix_(gi,rest)]).T
    conditional=C[np.ix_(rest,rest)]-K@C[np.ix_(gi,rest)]
    variance=conditional[b,b]
    if variance<=0:raise ValueError('Nonpositive conditional nuisance variance')
    beta=conditional[:,b]/variance
    U=conditional-np.outer(beta,conditional[b,:])
    if np.linalg.eigvalsh((U+U.T)/2).min() < -1e-10*max(1.,np.max(abs(C))):raise ValueError('Indefinite conditional covariance')

    A=np.column_stack((K-beta[:,None]*K[b],beta))
    en,ew=hermgauss(order);hn,hw=leggauss(order)
    indices=np.array(list(itertools.product(range(order),repeat=k)),int)
    references=mean[gi]+np.sqrt(2)*en[indices]@L.T;reflog=np.log(ew[indices]).sum(axis=1)
    hnodes=(hb[:,0]+hb[:,1])/2+(hb[:,1]-hb[:,0])/2*hn[indices];hlog=np.log(hw[indices]).sum(axis=1)
    qref=1+rh;q=1+hnodes;origin=np.r_[mean[gi],mean[gi],(hb[:,0]+hb[:,1])/2,mean[bi]]
    peak=-np.inf;sw=0.;sw2=0.;sx=np.zeros(3*k+1);sxx=np.zeros((3*k+1,3*k+1));count=0
    for gr,le in zip(references,reflog):
        nuisance_mean=mean[bi]+K[b]@(gr-mean[gi]);nuisance_sd=np.sqrt(variance)
        lm=_log_interval_mass((lo-nuisance_mean)/nuisance_sd,(up-nuisance_mean)/nuisance_sd)
        tm,ts=scalar_bounded_moments(nuisance_mean,variance,0.,lo,up)
        gain=qref*gr/q
        lw=le+hlog+lm+np.sum(np.log(qref/q)-.5*((gain-gm)/gs)**2+.5*((gr-gm)/gs)**2,axis=1)
        lw[np.any((gain<gb[:,0])|(gain>gb[:,1]),axis=1)]=-np.inf
        local=float(np.max(lw))
        if not np.isfinite(local):continue
        newpeak=max(peak,local);factor=np.exp(peak-newpeak);sw*=factor;sw2*=factor*factor;sx*=factor;sxx*=factor;peak=newpeak
        weights=np.exp(lw-peak)
        values=np.column_stack((np.broadcast_to(gr,gain.shape),gain,hnodes,np.full(len(gain),tm)))-origin
        mass=weights.sum();sw+=mass;sw2+=weights@weights;sx+=weights@values;sxx+=(values*weights[:,None]).T@values
        sxx[-1,-1]+=mass*ts*ts;count+=len(weights)
    if sw<=0:raise ValueError('No valid joint support')
    delta=sx/sw;m=origin+delta;cov=sxx/sw-np.outer(delta,delta)
    ref=np.r_[np.arange(k),3*k];updated=np.r_[gi,hi]
    result_mean=mean.copy();result_mean[gi]=m[k:2*k];result_mean[hi]=m[2*k:3*k]
    result_mean[rest]+=A@(m[ref]-np.r_[mean[gi],mean[bi]])
    result_cov=np.zeros_like(C);result_cov[np.ix_(updated,updated)]=cov[k:3*k,k:3*k]
    result_cov[np.ix_(rest,rest)]=U+A@cov[np.ix_(ref,ref)]@A.T
    result_cov[np.ix_(rest,updated)]=A@cov[np.ix_(ref,np.arange(k,3*k))]
    result_cov[np.ix_(updated,rest)]=result_cov[np.ix_(rest,updated)].T
    return dict(mean=result_mean,covariance=result_cov,metadata=dict(
        method='joint_up_only_reference_with_conditional_bounded_nuisance',lenses=k,
        integrated_additional_bound_indices=[bi],quadrature_order=order,quadrature_nodes=count,
        quadrature_weight_ess=float(sw*sw/sw2),exact_joint_posterior=False,coverage_calibrated=False,
        artificial_precision_added=False,limitations=['Local Gaussian reference approximation',
        'At most one additional bounded Gaussian nuisance supported','Material gain bounds combined with extra nuisance bound unsupported']))


def checked_joint_reference_with_bound(mean,covariance,gain_indices,h_indices,**kwargs):
    tolerance=kwargs.pop('tolerance',1e-5)
    low=joint_reference_with_bound(mean,covariance,gain_indices,h_indices,order=6,**kwargs)
    for order in (8,12,16):
        high=joint_reference_with_bound(mean,covariance,gain_indices,h_indices,order=order,**kwargs)
        sd=np.sqrt(np.maximum(np.diag(high['covariance']),np.finfo(float).tiny))
        dm=float(np.max(abs(high['mean']-low['mean'])/sd));dc=float(np.max(abs(high['covariance']-low['covariance'])/np.outer(sd,sd)))
        if max(dm,dc)<=tolerance:
            high['metadata'].update(quadrature_converged=True,order_check_mean_sd_difference=dm,order_check_covariance_correlation_difference=dc,quadrature_tolerance=tolerance)
            return high
        low=high
    raise ValueError(f'Additional bounded nuisance quadrature did not converge: mean={dm:g}, covariance={dc:g}')
