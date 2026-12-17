"""Bounded local-Gaussian UP-only likelihood integration, not exact imaging posterior."""
import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr,logsumexp
from pipeline.v2.numerics import scalar_bounded_moments
from pipeline.v2.up_only_marginal import _log_interval_mass


def _box_moments(mean,cov,bounds,tail_tolerance=1e-12):
    sd=np.sqrt(np.diag(cov));a=(bounds[:,0]-mean)/sd;b=(bounds[:,1]-mean)/sd
    tails=ndtr(a)+ndtr(-b);material=np.flatnonzero(tails>tail_tolerance/max(len(mean),1))
    if len(material)>1:raise ValueError('Multiple materially bounded gains require general box integration')
    if len(material)==0:return mean,cov,0.,float(np.sum(tails))
    j=int(material[0]);lm=_log_interval_mass(a[j],b[j]);mass=np.exp(lm)
    omission=float(np.sum(np.delete(tails,j))/mass)
    if omission>tail_tolerance:raise ValueError('Conditional omitted gain-tail bound exceeds tolerance')
    mt,st=scalar_bounded_moments(mean[j],cov[j,j],0.,*bounds[j])
    slope=cov[:,j]/cov[j,j]
    return mean+slope*(mt-mean[j]),cov+np.outer(slope,slope)*(st*st-cov[j,j]),lm,omission


def bounded_joint_reference_marginal(mean,covariance,gain_indices,h_indices,*,reference_h,
                                      gain_means,gain_sigmas,gain_bounds,h_bounds,order=8):
    mean=np.asarray(mean,float);C=np.asarray(covariance,float);gi=np.asarray(gain_indices,int);hi=np.asarray(h_indices,int)
    k=len(gi);n=len(mean);gm=np.asarray(gain_means,float);gs=np.asarray(gain_sigmas,float)
    gb=np.asarray(gain_bounds,float);hb=np.asarray(h_bounds,float);rh=np.asarray(reference_h,float)
    if not 1<=k<=3 or len(hi)!=k or len(set(gi.tolist()+hi.tolist()))!=2*k:raise ValueError('One to three distinct lens pairs required')
    if C.shape!=(n,n) or not np.isfinite(C).all() or not np.isfinite(mean).all():raise ValueError('Invalid reference moments')
    if np.any(gs<=0) or np.any(hb[:,0]>=hb[:,1]) or np.any(gb[:,0]>=gb[:,1]) or np.any(rh<=-1) or np.any(hb[:,0]<=-1):raise ValueError('Invalid priors')
    Cgg=C[np.ix_(gi,gi)];H=np.linalg.inv(Cgg);P=np.diag(1/gs**2);Hlike=H-P
    eigen=np.linalg.eigvalsh(Hlike)
    if eigen.min() < -1e-8*max(1.,np.linalg.norm(H,2)):
        raise ValueError('Deconvolved likelihood precision is not positive semidefinite')


    gradlike=-P@(mean[gi]-gm)
    rest=np.array([i for i in range(n) if i not in set(gi.tolist()+hi.tolist())],int)
    K=np.linalg.solve(Cgg,C[np.ix_(gi,rest)]).T
    conditional=C[np.ix_(rest,rest)]-K@C[np.ix_(gi,rest)]
    if len(rest) and np.linalg.eigvalsh(conditional).min() < -1e-10*max(1.,np.max(abs(C))):raise ValueError('Indefinite conditional covariance')
    nodes,weights=leggauss(order);indices=np.array(list(itertools.product(range(order),repeat=k)),int)
    hs=(hb[:,0]+hb[:,1])/2+(hb[:,1]-hb[:,0])/2*nodes[indices]
    logweights=np.log(weights[indices]).sum(axis=1);means=[];covs=[];maximum_omitted_mass=0.
    for i,h in enumerate(hs):
        q=(1+h)/(1+rh);Q=np.diag(q);offset=q*gm-mean[gi]
        precision=Q@Hlike@Q+P
        sign,logdet=np.linalg.slogdet(precision)
        if sign<=0:raise ValueError('Improper conditional gain precision')
        cv=np.linalg.inv(precision);gradient=q*(Hlike@offset+gradlike)
        mu=gm-cv@gradient
        logweights[i]+=-.5*offset@Hlike@offset-gradlike@offset+.5*gradient@cv@gradient-.5*logdet
        mu,cv,lmass,omitted=_box_moments(mu,cv,gb)
        logweights[i]+=lmass;maximum_omitted_mass=max(maximum_omitted_mass,omitted)
        means.append(np.r_[q*mu,mu,h])
        cc=np.zeros((3*k,3*k));cc[:k,:k]=q[:,None]*cv*q[None,:];cc[:k,k:2*k]=q[:,None]*cv
        cc[k:2*k,:k]=cc[:k,k:2*k].T;cc[k:2*k,k:2*k]=cv;covs.append(cc)
    w=np.exp(logweights-logsumexp(logweights));means=np.asarray(means);m=w@means;d=means-m
    cov=(d*w[:,None]).T@d+np.einsum('i,ijk->jk',w,np.asarray(covs))
    result_mean=mean.copy();result_mean[gi]=m[k:2*k];result_mean[hi]=m[2*k:];result_mean[rest]+=K@(m[:k]-mean[gi])
    result_cov=np.zeros_like(C);updated=np.r_[gi,hi];result_cov[np.ix_(updated,updated)]=cov[k:,k:]
    result_cov[np.ix_(rest,rest)]=conditional+K@cov[:k,:k]@K.T
    result_cov[np.ix_(rest,updated)]=K@cov[:k,k:];result_cov[np.ix_(updated,rest)]=result_cov[np.ix_(rest,updated)].T
    return dict(mean=result_mean,covariance=result_cov,metadata=dict(
        method='bounded_local_gaussian_likelihood_uniform_h_integration',quadrature_order=order,quadrature_nodes=len(w),lenses=k,
        maximum_omitted_gain_tail_probability_bound=maximum_omitted_mass,gain_tail_probability_tolerance=1e-12,
        deconvolved_likelihood_min_eigenvalue=float(eigen.min()),prior_double_counted=False,coverage_calibrated=False,exact_joint_posterior=False,
        limitations=['Reference effective-gain likelihood is a local quadratic','Other coordinate bounds not integrated',
                     'Multiple material gain bounds require general box integration']))


def checked_bounded_joint_reference(mean,covariance,gain_indices,h_indices,**kwargs):
    tolerance=kwargs.pop('tolerance',1e-5)
    low=bounded_joint_reference_marginal(mean,covariance,gain_indices,h_indices,order=6,**kwargs)
    for order in (8,12,20):
        high=bounded_joint_reference_marginal(mean,covariance,gain_indices,h_indices,order=order,**kwargs)
        scale=np.sqrt(np.maximum(np.diag(high['covariance']),np.finfo(float).tiny))
        dm=float(np.max(abs(high['mean']-low['mean'])/scale));dc=float(np.max(abs(high['covariance']-low['covariance'])/np.outer(scale,scale)))
        if max(dm,dc)<=tolerance:
            high['metadata'].update(quadrature_converged=True,order_check_mean_sd_difference=dm,order_check_covariance_correlation_difference=dc,quadrature_tolerance=tolerance)
            return high
        low=high
    raise ValueError(f'Bounded-gain integration did not converge: mean={dm:g}, covariance={dc:g}')
