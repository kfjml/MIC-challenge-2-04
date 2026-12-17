import numpy as np


def central_residual_jacobian(batch, point, steps, active=None):
    point=np.asarray(point,float);steps=np.broadcast_to(np.asarray(steps,float),point.shape)
    active=np.arange(len(point)) if active is None else np.asarray(active,int)
    if np.any(steps<=0) or not np.isfinite(steps).all():
        raise ValueError('Finite positive derivative steps required')
    r=np.asarray(batch(point[None]),float)
    J=np.zeros((r.shape[1],len(point)))
    if len(active):
        directions=np.eye(len(point))[active]*steps
        values=np.asarray(batch(np.vstack((point+directions,point-directions))),float)
        J[:,active]=((values[:len(active)]-values[len(active):])/(2*steps[active,None])).T
    if not np.isfinite(J).all() or not np.isfinite(r).all():
        raise ValueError('Nonfinite local residual or derivative')
    return J


def local_gaussian_covariance(jacobian, *, scatter=1.):
    """Invert SPD local GN precision; scatter may inflate but never shrink it."""
    from scipy.linalg import solve_triangular
    J=np.asarray(jacobian,float)
    if not np.isfinite(J).all() or not np.isfinite(scatter) or scatter<0:
        raise ValueError('Finite Jacobian and nonnegative scatter required')
    H=J.T@J;s=np.sqrt(np.diag(H))
    if np.any(s<=0): raise ValueError('Unidentified direction in precision')
    L=np.linalg.cholesky(H/s[:,None]/s[None,:])
    Li=solve_triangular(L,np.eye(len(s)),lower=True)
    return (Li.T@Li)/s[:,None]/s[None,:]*max(1.,scatter)


def bound_diagnostics(point,covariance,lower,upper):
    point=np.asarray(point,float);sd=np.sqrt(np.diag(covariance))
    distance=np.minimum(point-np.asarray(lower),np.asarray(upper)-point)
    return dict(method='local_gauss_newton_transformed_residual',
                active_or_near_bounds=np.flatnonzero(distance<=2*sd).tolist(),
                bounded_joint_posterior=False,coverage_calibrated=False,
                limitation='Local Gaussian curvature, not full robust Hessian or sandwich covariance; bounds not integrated')
