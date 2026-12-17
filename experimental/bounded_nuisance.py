import itertools
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp


def bounded_quadratic_moments(H, gradient, location, lower, upper, nuisance, *, order=20):
    H=np.asarray(H,float);g=np.asarray(gradient,float);z=np.asarray(location,float)
    lower=np.asarray(lower,float);upper=np.asarray(upper,float)
    n=len(z);idx=np.asarray(nuisance,int)
    if H.shape!=(n,n) or g.shape!=(n,) or lower.shape!=(n,) or upper.shape!=(n,):
        raise ValueError('Inconsistent dimensions')
    if not all(np.isfinite(v).all() for v in (H,g,z,lower,upper)) or np.any(lower>=upper):
        raise ValueError('Finite inputs and ordered support required')
    if len(idx)==0 or len(idx)>4 or len(set(idx.tolist()))!=len(idx) or np.any((idx<0)|(idx>=n)):
        raise ValueError('One to four distinct bounded nuisance coordinates required')
    if order<4:raise ValueError('Quadrature order must be at least four')
    if not np.allclose(H,H.T,rtol=1e-9,atol=1e-10):raise ValueError('Precision must be symmetric')
    rest=np.array([i for i in range(n) if i not in idx],int)
    A=H[np.ix_(rest,rest)];B=H[np.ix_(rest,idx)]

    L=np.linalg.cholesky(A)
    solve=lambda b:np.linalg.solve(L.T,np.linalg.solve(L,b))
    Ainv=solve(np.eye(len(rest)));K=solve(B);shift=solve(g[rest])
    S=H[np.ix_(idx,idx)]-B.T@K;S=(S+S.T)/2
    geff=g[idx]-B.T@shift
    if np.linalg.eigvalsh(S).min() < -1e-8*max(1.,np.linalg.norm(H,2)):
        raise ValueError('Local quadratic is not positive semidefinite')
    nodes,weights=leggauss(order)
    half=(upper[idx]-lower[idx])/2;mid=(upper[idx]+lower[idx])/2-z[idx]
    combinations=np.array(list(itertools.product(range(order),repeat=len(idx))),int)
    d=mid+half*nodes[combinations]
    logw=np.log(weights[combinations]*half).sum(axis=1)-d@geff-.5*np.einsum('bi,ij,bj->b',d,S,d)
    w=np.exp(logw-logsumexp(logw));mean_n=w@d
    centered=d-mean_n;cov_n=(centered*w[:,None]).T@centered
    mean=z.copy();mean[idx]+=mean_n;mean[rest]+=-shift-K@mean_n
    cov=np.zeros_like(H);cov[np.ix_(idx,idx)]=cov_n
    cov[np.ix_(rest,rest)]=Ainv+K@cov_n@K.T
    cov[np.ix_(rest,idx)]=-K@cov_n;cov[np.ix_(idx,rest)]=cov[np.ix_(rest,idx)].T
    sd=np.sqrt(np.maximum(np.diag(cov),0))
    nearby=rest[(mean[rest]-2*sd[rest]<lower[rest])|(mean[rest]+2*sd[rest]>upper[rest])]
    return dict(mean=mean,covariance=cov,metadata=dict(
        method='selected_box_nuisance_quadrature_conditional_unbounded_gaussian',
        bounded_indices=idx.tolist(),quadrature_order=int(order),quadrature_nodes=len(w),
        unintegrated_bounds_within_two_sd=nearby.tolist(),
        artificial_precision_added=False,coverage_calibrated=False,exact_joint_posterior=False,
        limitations=['Nonselected coordinate bounds ignored','Local quadratic linearizes nonlinear parameter coupling','Quadrature requires order-doubling convergence check']))
