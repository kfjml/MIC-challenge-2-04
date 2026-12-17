import numpy as np


def require_matched_flat(science_meta, flat_meta):
    if science_meta.get('specimen_in') is not True or flat_meta.get('specimen_in') is not False:
        raise ValueError('science must contain specimen and flat must be blank')
    if not science_meta.get('frame_id') or not flat_meta.get('frame_id') or science_meta['frame_id']==flat_meta.get('frame_id'):
        raise ValueError('distinct recorded frame identities required')
    for key in ('lens','lens_directions','deflector','ht_offset_V','binning','pixel_size_m'):
        if key not in science_meta or key not in flat_meta or science_meta[key]!=flat_meta[key]:
            raise ValueError(f'flat mismatch or missing metadata: {key}')
    for meta in (science_meta,flat_meta):
        if any(not isinstance(meta[k],dict) for k in ('lens','lens_directions','deflector')):
            raise ValueError('explicit optical dictionaries required')
        if set(meta['lens'])!=set(meta['lens_directions']) or any(v not in (-1,0,1) for v in meta['lens_directions'].values()):
            raise ValueError('known lens approach states required')
        if not np.isfinite(meta.get('electrons',np.nan)) or meta['electrons']<=0:
            raise ValueError('finite positive public dose required')


def flat_field(science, flat, science_variance, flat_variance, *, science_meta,
               flat_meta, registration_shift_px, registration_sigma_px,
               science_bad_mask=None, flat_bad_mask=None, min_flat_snr=5.,
               max_registration_px=.25, science_saturation=None, flat_saturation=None):
    require_matched_flat(science_meta,flat_meta)
    a,b,va,vb=[np.asarray(x,float) for x in (science,flat,science_variance,flat_variance)]
    if a.ndim!=2 or min(a.shape)<2 or any(x.shape!=a.shape for x in (b,va,vb)):
        raise ValueError('matching 2D image and variance arrays required')
    shift=np.asarray(registration_shift_px,float)
    if shift.shape!=(2,) or not np.isfinite(shift).all() or not np.isfinite(registration_sigma_px) or registration_sigma_px<0:
        raise ValueError('finite independently assessed registration required')
    if max_registration_px<=0 or min_flat_snr<=0 or not np.isfinite([max_registration_px,min_flat_snr]).all():
        raise ValueError('positive finite guard thresholds required')
    if np.linalg.norm(shift)>max_registration_px or registration_sigma_px>max_registration_px:
        raise ValueError('flat/science registration uncertainty exceeds guard')
    valid=np.isfinite(a)&np.isfinite(b)&np.isfinite(va)&np.isfinite(vb)&(a>=0)&(b>0)&(va>=0)&(vb>=0)
    valid &= b >= min_flat_snr*np.sqrt(np.maximum(vb,0))
    for mask in (science_bad_mask,flat_bad_mask):
        if mask is not None:
            mask=np.asarray(mask,bool)
            if mask.shape!=a.shape:raise ValueError('bad-pixel mask shape mismatch')
            valid &= ~mask
    for data,limit in ((a,science_saturation),(b,flat_saturation)):
        if limit is not None:
            if not np.isfinite(limit) or limit<=0:raise ValueError('positive finite saturation threshold required')
            valid &= data<limit


    safe=np.where(np.isfinite(b),b,0.)
    gy,gx=np.gradient(safe)
    reg_var=(gx*gx+gy*gy)*registration_sigma_px**2+(gx*shift[0]+gy*shift[1])**2
    scale=flat_meta['electrons']/science_meta['electrons']
    corrected=np.full(a.shape,np.nan);variance=np.full(a.shape,np.nan)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        corrected[valid]=scale*a[valid]/b[valid]
        variance[valid]=scale**2*(va[valid]/b[valid]**2+a[valid]**2*(vb[valid]+reg_var[valid])/b[valid]**4)
    valid &= np.isfinite(corrected)&np.isfinite(variance)
    corrected[~valid]=np.nan;variance[~valid]=np.nan
    return dict(image=corrected,variance=variance,valid_mask=valid,
                metadata=dict(method='dose_normalized_matched_flat_delta_variance',
                              exact_under_blur=False,full_covariance=False,
                              valid_pixels=int(valid.sum()),bragg_subtracted=False,
                              registration_is_external=True))


def fit_distortion_map(points, centers, variance, *, degree=2, robust_iterations=5):
    points,centers,variance=[np.asarray(x,float) for x in (points,centers,variance)]
    if points.ndim!=2 or points.shape[1]!=2 or centers.shape!=points.shape or variance.shape!=points.shape:
        raise ValueError('Nx2 correspondences and marginal variances required')
    if degree not in (1,2,3) or type(robust_iterations) is not int or robust_iterations<0:
        raise ValueError('degree 1–3 and nonnegative robust iteration count required')
    if not all(np.isfinite(x).all() for x in (points,centers,variance)) or np.any(variance<=0):
        raise ValueError('finite coordinates and positive variances required')
    powers=[(i,d-i) for d in range(degree+1) for i in range(d+1)]
    if len(points)<len(powers)+2:raise ValueError('insufficient independent cells')
    origin=points.mean(axis=0);scale=np.ptp(points,axis=0)/2
    if np.any(scale==0):raise ValueError('degenerate coordinate span')
    q=(points-origin)/scale;design=np.column_stack([q[:,0]**i*q[:,1]**j for i,j in powers])
    coeff=[];conditions=[]
    for axis in range(2):
        weight=1/np.sqrt(variance[:,axis]);robust=np.ones(len(points))
        for iteration in range(robust_iterations+1):
            effective=weight*np.sqrt(robust);matrix=design*effective[:,None]
            c,_,rank,s=np.linalg.lstsq(matrix,centers[:,axis]*effective,rcond=None)
            condition=float(s[0]/s[-1]) if s[-1]>0 else float('inf')
            if rank!=len(powers) or condition>1e8:raise ValueError('rank-deficient or ill-conditioned map')
            residual=(design@c-centers[:,axis])*weight
            robust=np.minimum(1.,1.345/np.maximum(np.abs(residual),1e-12))
        coeff.append(c);conditions.append(condition)
    return dict(origin=origin,scale=scale,powers=powers,coefficients=np.array(coeff).T,
                condition=conditions,degree=degree,uncertainty_calibrated=False)


def predict_distortion_map(fit,points):
    q=(np.asarray(points,float)-fit['origin'])/fit['scale']
    design=np.column_stack([q[:,0]**i*q[:,1]**j for i,j in fit['powers']])
    return design@fit['coefficients']


def smooth_flat_illumination(flat,variance,*,sigma_px,bad_mask=None,min_support=.99):
    from scipy.ndimage import convolve1d
    flat,variance=np.asarray(flat,float),np.asarray(variance,float)
    if flat.ndim!=2 or variance.shape!=flat.shape or not np.isfinite(sigma_px) or sigma_px<=0:
        raise ValueError('matching images and positive finite smoothing scale required')
    if not np.isfinite(min_support) or not 0<min_support<=1:raise ValueError('support must lie in (0,1]')
    good=np.isfinite(flat)&np.isfinite(variance)&(flat>=0)&(variance>=0)
    if bad_mask is not None:
        bad_mask=np.asarray(bad_mask,bool)
        if bad_mask.shape!=flat.shape:raise ValueError('bad mask shape mismatch')
        good &= ~bad_mask
    radius=max(1,int(np.ceil(4*sigma_px)));grid=np.arange(-radius,radius+1)
    kernel=np.exp(-.5*(grid/sigma_px)**2);kernel/=kernel.sum()
    def conv(image,k):return convolve1d(convolve1d(image,k,axis=0,mode='constant',cval=0.),k,axis=1,mode='constant',cval=0.)
    support=conv(good.astype(float),kernel)
    value=conv(np.where(good,flat,0.),kernel)
    var=conv(np.where(good,variance,0.),kernel**2)
    valid=support>=min_support
    value=np.divide(value,support,out=np.full_like(value,np.nan),where=valid)
    var=np.divide(var,support**2,out=np.full_like(var,np.nan),where=valid)
    return dict(image=value,variance=var,valid_mask=valid,support=support,
                metadata=dict(sigma_px=float(sigma_px),cross_pixel_covariance=True,
                              full_covariance_propagated=False,slow_illumination_assumed=True))
