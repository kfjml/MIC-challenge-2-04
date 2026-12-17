import numpy as np


def affine_invariant(mean, covariance):
    mean=np.asarray(mean,float);covariance=np.asarray(covariance,float)
    if mean.shape!=(2,) or covariance.shape!=(2,2) or not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError('finite two-dimensional moments required')
    if not np.allclose(covariance,covariance.T):raise ValueError('asymmetric covariance')
    np.linalg.cholesky(covariance)
    return float(mean@np.linalg.solve(covariance,mean))


def image_invariant(image, *, origin=None, independent_event_count=None, pixel_variance=0.):
    a=np.asarray(image,float)
    if a.ndim!=2 or not np.isfinite(a).all() or np.any(a<0) or a.sum()<=0:
        raise ValueError('nonnegative nonempty finite count image required')
    n=float(a.sum() if independent_event_count is None else independent_event_count)
    if not np.isfinite(n) or n<=1 or not np.isfinite(pixel_variance) or pixel_variance<0:
        raise ValueError('invalid sampling count or pixel correction')
    oy,ox=(np.array(a.shape)/2 if origin is None else origin)
    y,x=np.indices(a.shape);x=x+.5-ox;y=oy-y-.5
    p=a/a.sum();mu=np.array([(p*x).sum(),(p*y).sum()])
    dx=x-mu[0];dy=y-mu[1]
    C=np.array([[(p*dx*dx).sum(),(p*dx*dy).sum()],[(p*dx*dy).sum(),(p*dy*dy).sum()]])
    corrected=C-np.eye(2)*pixel_variance
    k=affine_invariant(mu,corrected);v=np.linalg.solve(corrected,mu)
    influences=np.stack([dx,dy,dx*dx-C[0,0],dx*dy-C[0,1],dy*dy-C[1,1]],axis=-1)
    base=np.einsum('ij,ijk,ijl->kl',p,influences,influences)/n
    gradient=np.array([2*v[0],2*v[1],-v[0]**2,-2*v[0]*v[1],-v[1]**2])
    transform=np.vstack([np.eye(5),gradient])
    joint=transform@base@transform.T
    return dict(mean=mu.tolist(),covariance=corrected.tolist(),k=k,k_sampling_sigma=float(np.sqrt(max(joint[5,5],0))),
                joint_sampling_covariance=joint.tolist(),independent_event_count=n,pixel_variance=float(pixel_variance),
                likelihood_warning='k is derived from these same moments; do not append it as independent data')
