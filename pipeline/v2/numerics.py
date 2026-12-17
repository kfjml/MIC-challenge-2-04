"""Truth-free derivative and constrained local convergence diagnostics."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.integrate import quad


def stable_precision_inverse(precision):
    from scipy.linalg import solve_triangular
    h = np.asarray(precision, dtype=float)
    if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.isfinite(h).all():
        raise ValueError("Precision must be a finite square matrix")
    if not np.allclose(h, h.T, rtol=1e-12, atol=0.):
        raise ValueError("Precision must be symmetric")
    if np.any(np.diag(h) <= 0):
        raise ValueError("Precision diagonal must be positive")
    scale = np.sqrt(np.diag(h))
    normalized = h / scale[:, None] / scale[None, :]
    factor = np.linalg.cholesky(normalized)
    inverse_factor = solve_triangular(factor, np.eye(len(h)), lower=True)
    covariance = inverse_factor.T @ inverse_factor
    return covariance / scale[:, None] / scale[None, :]


def central_jacobian(batch_fun, z, active, step=2e-4):
    z = np.asarray(z, float)
    directions = np.eye(len(z))[list(active)]
    if len(directions) == 0:
        return np.zeros((batch_fun(z[None]).shape[1], len(z)))
    residuals = batch_fun(np.vstack((z + step*directions, z - step*directions)))
    jac = np.zeros((residuals.shape[1], len(z)))
    count = len(directions)
    jac[:, list(active)] = ((residuals[:count] - residuals[count:])/(2*step)).T
    return jac


def fit_central_cache(batch_fun, active):
    """Two stencil widths for one immutable residual model and active set."""
    columns = tuple(active)
    cache = {}

    def evaluate(z, step):
        x = np.asarray(z, dtype=float)
        key = (float(step), x.shape, x.tobytes())
        if key not in cache:
            value = central_jacobian(batch_fun, x, columns, step)
            if len(cache) >= 2:
                del cache[next(iter(cache))]
            cache[key] = value

        return cache[key].copy()

    return evaluate


def soft_l1_terms(residuals, scale=3.0):
    """Influence and sqrt curvature for 0.5*soft_l1 standardized-residual loss."""
    r = np.asarray(residuals, float)
    root = np.hypot(1., r/scale)
    return r/root, root**-1.5


def fit_diagnostics(batch_fun, z, active, lower, upper, step=2e-4, jacobian=None, *, central_cache=None):
    if jacobian is not None and central_cache is not None:
        raise ValueError("Ambiguous Jacobian provider")
    derivative = jacobian if central_cache is None else central_cache
    r = batch_fun(z[None])[0]
    j = central_jacobian(batch_fun, z, active, step) if derivative is None else derivative(z, step)
    j_half = central_jacobian(batch_fun, z, active, step/2) if derivative is None else derivative(z, step/2)
    g = j_half.T@r
    lo, hi = np.asarray(lower)-z, np.asarray(upper)-z
    quadratic = lsq_linear(j_half, -r, bounds=(lo, hi), tol=1e-10, max_iter=100)
    delta = quadratic.x
    predicted = -float(g@delta) - .5*float(np.sum((j_half@delta)**2))
    cost = .5*float(r@r)
    trial_r = batch_fun((z+delta)[None])[0]
    actual = cost - .5*float(trial_r@trial_r)
    derivative_error = np.linalg.norm(j-j_half)/max(np.linalg.norm(j_half), 1e-30)
    directional_error = abs(float(((j-j_half).T@r)@delta))


    reduction_roundoff = min(1e-8, 64*np.finfo(float).eps*max(1., abs(cost)))
    feasibility_roundoff = 64*np.finfo(float).eps*max(1., float(np.max(abs(z))))
    model_valid = bool(quadratic.success and np.isfinite(predicted)
                       and predicted >= -reduction_roundoff
                       and np.isfinite(delta).all()
                       and np.all(delta >= lo-feasibility_roundoff)
                       and np.all(delta <= hi+feasibility_roundoff))
    return dict(method='feasible_transformed_residual_gauss_newton',
                jacobian_source='central_difference' if jacobian is None else 'provided_chain_rule',
                central_step=float(step), half_step=float(step/2),
                jacobian_relative_step_difference=float(derivative_error),
                proposed_step_gradient_disagreement=float(directional_error),
                feasible_predicted_reduction=predicted,
                feasible_actual_reduction=actual,
                feasible_step_norm=float(np.linalg.norm(delta)),
                quadratic_subproblem_success=bool(quadratic.success),
                quadratic_model_valid=model_valid,
                negative_reduction_roundoff_tolerance=float(reduction_roundoff),
                locally_stationary=bool(model_valid and predicted < .005
                                        and directional_error < .001),
                stationary_threshold_predicted_reduction=.005,
                stationary_threshold_gradient_disagreement=.001,
                global_convergence_proven=False)


def scalar_bounded_moments(z_hat, covariance, gradient, lower, upper, tau=1.0):
    values = np.asarray([z_hat, covariance, gradient, lower, upper, tau], float)
    if not np.all(np.isfinite(values)) or covariance <= 0 or tau <= 0 or upper <= lower:
        raise ValueError('finite scalar inputs, positive covariance/scale and ordered bounds required')
    mode = float(np.clip(z_hat-gradient*covariance, lower, upper))
    curvature = 1/(covariance*tau*tau)
    slope = (gradient+(mode-z_hat)/covariance)/(tau*tau)
    scale = min(upper-lower, 1/np.sqrt(curvature), 1/abs(slope) if slope else np.inf)
    a, b = max((lower-mode)/scale, -40.), min((upper-mode)/scale, 40.)
    def density(t):
        return np.exp(-slope*scale*t-.5*curvature*(scale*t)**2)
    moments = [quad(lambda t: t**k*density(t), a, b, epsabs=1e-12,
                    epsrel=1e-11, limit=100)[0] for k in range(3)]
    mean_t = moments[1]/moments[0]
    variance_t = max(moments[2]/moments[0]-mean_t*mean_t, 0.)
    return float(np.clip(mode+scale*mean_t, lower, upper)), float(scale*np.sqrt(variance_t))


def pixel_moment_jacobian(beam, pixel_size):
    import math
    values=np.asarray(beam,dtype=float)
    if values.ndim!=2 or values.shape[1]!=3 or not np.isfinite(values).all():
        raise ValueError('Expected finite (N,3) beam moments')
    px=float(pixel_size)
    if not np.isfinite(px) or px<=0:
        raise ValueError('Pixel size must be positive')
    result=np.zeros((len(values),3,3))
    for i,b in enumerate(values):
        radius=math.exp(b[2])/px
        if abs(radius-8.)<=64*np.finfo(float).eps*8.:
            raise ValueError('Pixel model derivative undefined at 8-pixel branch')
        if radius>8.:
            result[i,0,0]=result[i,1,1]=1.
            result[i,2,2]=radius*radius/(radius*radius+1./3.)
            continue
        total_var=0.;var_dc=np.zeros(2);var_dr=0.
        for axis in (0,1):
            center=b[axis]/px
            previous=0.;previous_dc=0.;previous_dr=0.
            mean=second=mean_dc=mean_dr=second_dc=second_dr=0.
            for k in range(math.floor(center-radius),math.ceil(center+radius)):
                u=(k+1.-center)/radius
                t=max(-1.,min(1.,u))
                cdf=.5+(math.asin(t)+t*math.sqrt(max(0.,1.-t*t)))/math.pi
                density=2.*math.sqrt(max(0.,1.-u*u))/math.pi if abs(u)<1. else 0.
                dc=-density/radius;dr=-u*density/radius
                mass=cdf-previous;mass_dc=dc-previous_dc;mass_dr=dr-previous_dr
                delta=k+.5-center
                mean+=mass*delta;second+=mass*delta*delta
                mean_dc+=mass_dc*delta-mass;mean_dr+=mass_dr*delta
                second_dc+=mass_dc*delta*delta-2.*mass*delta
                second_dr+=mass_dr*delta*delta
                previous=cdf;previous_dc=dc;previous_dr=dr
            result[i,axis,axis]=1.+mean_dc
            result[i,axis,2]=px*radius*mean_dr
            variance=second-mean*mean
            if variance>0.:
                total_var+=variance
                var_dc[axis]=second_dc-2.*mean*mean_dc
                var_dr+=second_dr-2.*mean*mean_dr
        if 2.*total_var>1e-20:
            result[i,2,:2]=.5*var_dc/(total_var*px)
            result[i,2,2]=.5*var_dr*radius/total_var
    return result
