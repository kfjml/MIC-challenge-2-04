import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2


def _covariance(covariance, size):
    c=np.asarray(covariance,float)
    if c.shape!=(size,size) or not np.all(np.isfinite(c)) or not np.allclose(c,c.T):
        raise ValueError('finite symmetric covariance of the stated dimension required')
    if np.min(np.linalg.eigvalsh(c)) < -1e-12*max(np.linalg.norm(c),1e-30):
        raise ValueError('covariance must be positive semidefinite')
    return c


def glaser_field_integral(z_start, z_stop, centre, width, peak_field, cutoff=20.):
    """Analytic integral of the public, cutoff-subtracted Glaser field in SI units."""
    if not np.all(np.isfinite([z_start,z_stop,centre,width,peak_field,cutoff])) or width<=0 or cutoff<=0:
        raise ValueError('finite geometry and positive width/cutoff required')
    if z_stop<z_start:
        return -glaser_field_integral(z_stop,z_start,centre,width,peak_field,cutoff)
    lo=max((z_start-centre)/width,-cutoff);hi=min((z_stop-centre)/width,cutoff)
    if hi<=lo:return 0.
    g=1/(1+cutoff**2)
    return float(peak_field*width*(np.arctan(hi)-np.arctan(lo)-g*(hi-lo))/(1-g))


def glaser_rotation_fraction(u, cutoff=20.):
    if not np.isfinite(cutoff) or cutoff<=0 or not np.isfinite(u) or abs(u)>cutoff:
        raise ValueError('positive finite cutoff and plane inside lens support required')
    g=1/(1+cutoff**2)
    return float((np.arctan(cutoff)-np.arctan(u)-g*(cutoff-u))/(2*(np.arctan(cutoff)-g*cutoff)))


def objective_split_from_slopes(image_slope, full_field_slope, covariance, *, cutoff=20., min_snr=5.):
    cov=_covariance(covariance,2)
    below,whole=float(image_slope),float(full_field_slope)
    if not np.all(np.isfinite([below,whole,min_snr])) or min_snr<=0 or whole==0:
        raise ValueError('finite slopes, nonzero full-field slope, positive SNR threshold required')
    if abs(whole)<min_snr*np.sqrt(cov[1,1]):
        raise ValueError('full-field slope is too weak for stable ratio inference')
    ratio=below/whole
    if not 0<ratio<1:
        raise ValueError('rotation fraction outside interior support; check phase branch/physics')
    u=brentq(lambda x:glaser_rotation_fraction(x,cutoff)-ratio,-cutoff,cutoff)
    g=1/(1+cutoff**2)
    derivative=-(1/(1+u*u)-g)/(2*(np.arctan(cutoff)-g*cutoff))
    if abs(derivative)<=1e-12:
        raise ValueError('rotation split is unidentifiable near a field-support endpoint')
    ratio_gradient=np.array([1/whole,-below/whole**2])
    gradient=-ratio_gradient/derivative  # normalized height is -u
    variance=float(gradient@cov@gradient)
    sigma=np.sqrt(max(variance,0.))
    return dict(normalized_height_offset=float(-u),sigma_normalized_height=float(sigma),
                rotation_fraction=float(ratio),gradient=gradient.tolist(),
                linearization_resolves_support=bool(3*sigma<cutoff-abs(u)),
                width_separately_required=True,cutoff=float(cutoff),
                model='cutoff_subtracted_axisymmetric_constant_energy',
                coverage_calibrated=False,phase_branch_validated=False,
                full_field_response_validated=False)


def projected_null_ratio(responses, response_covariance, *, nuisance_basis=None,
                         metric_covariance=None, model_bias=None, min_snr=5., rcond=1e-10):
    if not np.isfinite(min_snr) or min_snr<=0 or not 0<rcond<1:
        raise ValueError("positive SNR and rank threshold between zero and one required")
    R=np.asarray(responses,float)
    if R.ndim!=2 or R.shape[1]!=2 or len(R)==0 or not np.all(np.isfinite(R)):
        raise ValueError('finite responses with two columns required')
    n=len(R);cov=_covariance(response_covariance,2*n)
    metric=np.eye(n) if metric_covariance is None else _covariance(metric_covariance,n)
    L=np.linalg.cholesky(metric);W=np.linalg.solve(L,np.eye(n))
    N=np.zeros((n,0)) if nuisance_basis is None else np.asarray(nuisance_basis,float)
    if N.ndim!=2 or N.shape[0]!=n or not np.all(np.isfinite(N)):
        raise ValueError('finite nuisance basis with matching observations required')
    U,s,_=np.linalg.svd(W@N,full_matrices=False)
    rank=int(np.count_nonzero(s>rcond*s[0])) if len(s) else 0
    P=np.eye(n)-U[:,:rank]@U[:,:rank].T
    transform=P@W;metric_projected=transform.T@transform
    a,b=R[:,0],R[:,1];den=float(b@metric_projected@b)
    if den<=np.finfo(float).eps*max(float(np.sum((W@R)**2)),1e-300):
        raise ValueError('null ratio unidentifiable after nuisance projection')
    numerator=float(a@metric_projected@b);ratio=-numerator/den
    gradient_a=-metric_projected@b/den
    gradient_b=-metric_projected@a/den+2*numerator*(metric_projected@b)/den**2
    gradient=np.r_[gradient_a,gradient_b]
    denominator_sd=np.sqrt(max(float(b@metric_projected@cov[n:,n:]@metric_projected@b),0.))
    snr=den/denominator_sd if denominator_sd else np.inf
    if snr<min_snr:raise ValueError('second response is too weak for stable null-ratio inference')
    sigma=np.sqrt(max(float(gradient@cov@gradient),0.))
    residual=transform@(a+ratio*b)
    C=transform@(cov[:n,:n]+ratio*(cov[:n,n:]+cov[n:,:n])+ratio**2*cov[n:,n:])@transform.T
    eigen=np.linalg.eigvalsh(C);cov_rank=int(np.count_nonzero(eigen>rcond*max(eigen[-1],1e-300)))
    dof=max(cov_rank-1,0)
    statistic=float(residual@np.linalg.pinv(C,rcond=rcond)@residual)
    bias=None
    if model_bias is not None:
        v=np.asarray(model_bias,float)
        if v.shape!=(2*n,) or not np.all(np.isfinite(v)):raise ValueError('model bias must match stacked responses')
        bias=float(gradient@v)
    return dict(command_ratio=float(ratio),sigma_ratio=float(sigma),
                gradient=gradient.tolist(),projected_residual=residual.tolist(),
                approximate_chi2=statistic,approximate_dof=dof,
                approximate_p_value=float(chi2.sf(statistic,dof)) if dof else None,
                nuisance_rank=rank,response_singular_values=np.linalg.svd(transform@R,compute_uv=False).tolist(),
                denominator_snr=float(snr) if np.isfinite(snr) else None,denominator_noise_zero=bool(denominator_sd==0),first_order_model_bias=bias,
                physical_interpretation='measured-coordinate null only; specimen pivot/zero angle/heights need independent transport constraints',
                map_error_cancellation_assumed=False,coverage_calibrated=False)
