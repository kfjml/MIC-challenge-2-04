import numpy as np

def gun_symmetry_checks(predict,spec,values,lens_names,*,pixel_size=28e-6,half_camera=.014336,amplitude=1.):
    if not np.isfinite(amplitude) or amplitude<=0:raise ValueError('positive finite command amplitude required')
    commands=[(0.,0.),(amplitude,0.),(-amplitude,0.),(0.,amplitude),(0.,-amplitude)]
    settings=[dict(lens={name:0. for name in lens_names},deflector={'gun_deflector':xy},down=[]) for xy in commands]
    result=np.asarray(predict(spec,np.atleast_2d(values),settings,px=np.full(5,pixel_size),half=np.full(5,half_camera)),float)
    if result.shape!=(1,5,3) or not np.all(np.isfinite(result)):raise ValueError('predictor must return finite[1,5,3] moments')
    a=result[0];origin=a[0,:2];plus=a[1,:2]-origin;quarter=a[3,:2]-origin
    expected=np.array([-plus[1],plus[0]])
    return dict(zero_lens_zero_command_center_px=(origin/pixel_size).tolist(),
        x_odd_closure_px=((a[1,:2]+a[2,:2]-2*origin)/pixel_size).tolist(),
        y_odd_closure_px=((a[3,:2]+a[4,:2]-2*origin)/pixel_size).tolist(),
        quarter_rotation_disagreement_px=((quarter-expected)/pixel_size).tolist(),
        quarter_radius_log_difference=float(a[3,2]-a[1,2]),
        inversion_radius_log_difference=float(a[2,2]-a[1,2]),
        warning='Axisymmetric zero-lens model and square detector symmetry only; nonzero discrepancies require step/domain convergence checks, not automatic parameter correction.')

def mixed_pose_phase_closure(rows,moments):
    """Axis-calibrated additivity diagnostic; explicit common half-integer winding."""
    target=[(1.,1.),(1.5,.5),(.5,.5)]
    def wrap(theta):return .5*np.angle(np.exp(2j*theta))
    pose={};amplitude={}
    for row,v in zip(rows,moments):
        lens=row['setting']['lens'];key=(lens['c1_lens'],lens['c2_lens']);cmd=complex(*row['setting']['deflector']['gun_deflector']);response=complex(*v[:2])/cmd
        if not np.isfinite(response) or abs(response)<1e-300:raise ValueError("finite nonzero centroid response required")
        pose.setdefault(key,[]).append(response);amplitude.setdefault(key,[]).append(abs(response)/row['px'])
    phase={key:.5*np.angle(np.mean([np.exp(2j*np.angle(x)) for x in values])) for key,values in pose.items()}
    base=phase[(0.,0.)];s1=wrap(phase[(1.,0.)]-base);s2=wrap(phase[(0.,1.)]-base);result=[]
    for a,b in target:
        predicted=base+a*s1+b*s2

        differences=[float(np.degrees(wrap(phase[a,b]-predicted-parity*np.pi*(a%1)))) for parity in [0,1]]
        result.append(dict(pose=[a,b],closure_deg_by_shared_parity=differences,
            minimum_abs_closure_deg=min(map(abs,differences)),min_response_px_per_command=min(amplitude[a,b])))
    pair_closure={str(k):float(np.degrees(wrap(np.angle(v[0])-np.angle(v[1])))) for k,v in pose.items() if len(v)==2}
    return dict(mixed=result,orthogonal_pair_phase_disagreement_deg=pair_closure,
        common_parity_rms_deg=[float(np.sqrt(np.mean([r['closure_deg_by_shared_parity'][p]**2 for r in result]))) for p in [0,1]])

def mixed_phase_covariance(rows,moments,centroid_covariances,step=1e-8):
    moments=np.asarray(moments,float);covariances=np.asarray(centroid_covariances,float)
    if moments.shape!=(len(rows),3) or covariances.shape!=(len(rows),2,2) or not np.all(np.isfinite(covariances)):
        raise ValueError('finite per-frame 2x2 covariance required')
    if step<=0 or not np.isfinite(step):raise ValueError('positive finite step required')
    if not np.allclose(covariances,covariances.transpose(0,2,1)) or np.min(np.linalg.eigvalsh(covariances))< -1e-20:
        raise ValueError('symmetric positive semidefinite covariance required')
    J=np.empty((3,2*len(rows)))
    for i in range(len(rows)):
        for axis in range(2):
            plus=moments.copy();minus=moments.copy();plus[i,axis]+=step;minus[i,axis]-=step
            p=np.array([v['closure_deg_by_shared_parity'][0] for v in mixed_pose_phase_closure(rows,plus)['mixed']])
            q=np.array([v['closure_deg_by_shared_parity'][0] for v in mixed_pose_phase_closure(rows,minus)['mixed']])
            J[:,2*i+axis]=((p-q+90)%180-90)/(2*step)
    C=sum(J[:,2*i:2*i+2]@covariances[i]@J[:,2*i:2*i+2].T for i in range(len(rows)))
    return dict(covariance_deg2=C.tolist(),sampling_sigma_deg=np.sqrt(np.maximum(np.diag(C),0)).tolist(),
                jacobian_deg_per_m=J.tolist(),shared_reference_covariance_included=True,
                limitation='Delta-method independent-frame sampling covariance; excludes model mismatch, drift and branch uncertainty.')

def raw_gun_image_statistics(image,pixel_size,electrons,max_simulated_electrons):
    img=np.asarray(image,float)
    if img.ndim!=2 or img.shape[0]!=img.shape[1] or not np.all(np.isfinite(img)) or np.any(img<0):
        return dict(status='unassessed',reason='invalid_nonnegative_square_image')
    if not all(np.isfinite(v) and v>0 for v in [pixel_size,electrons,max_simulated_electrons]):
        return dict(status='unassessed',reason='invalid_scale_or_dose')
    rr,cc=np.nonzero(img);weights=img[rr,cc];total=float(weights.sum())
    effective=total/max(electrons/max_simulated_electrons,1.)
    if effective<=1:return dict(status='unassessed',reason='insufficient_effective_samples',effective_samples=effective)
    half=img.shape[0]*pixel_size/2
    points=np.c_[(cc+.5)*pixel_size-half,half-(rr+.5)*pixel_size]
    mean=weights@points/total;centered=points-mean;spatial=(centered.T*weights)@centered/total
    if np.trace(spatial)<=0:return dict(status='unassessed',reason='unresolved_spatial_extent',effective_samples=effective)
    eigen=np.linalg.eigvalsh(spatial)
    return dict(status='available',raw_moments=[*map(float,mean),float(.5*np.log(2*np.trace(spatial)))],
        spatial_covariance_m2=spatial.tolist(),
        centroid_covariance_m2=(spatial*(1/(effective-1)+1/(total-1))).tolist(),
        mc_centroid_covariance_m2=(spatial/(effective-1)).tolist(),
        assumed_detector_poisson_covariance_m2=(spatial/(total-1)).tolist(),
        effective_samples=effective,capture_fraction=total/electrons,
        ellipse_eigenvalue_ratio=float(eigen[-1]/eigen[0]) if eigen[0]>0 else None,
        sampling_model='conservative_mc_plus_assumed_detector_poisson_resampling',
        limitation='MC and assumed second detector-resampling components added without integer-dose special cases; conservative if resampling absent. Conditions on clipped/binned pixels, excludes drift/model error, not calibrated.')

def gun_consistency_diagnostic(rows):
    """Continuous no-fit-change mixed-pose diagnostic, never a rejection rule."""
    output=dict(physical_consistency_status='unassessed',affects_fit=False,acquisition_requests=0,
        model_discrepancy_limit=None,threshold=None,
        limitation='Phase additivity is approximate; sampling-standardized discrepancies are NOT calibrated physical significance. Both shared winding parities retained; no frame rejected.')
    selected=[];moments=[];covariances=[];frames=[];keys=set();all_covariance=True
    for row in rows:
        if row.get('kind')!='s1_gun':continue
        setting=row.get('setting',{});lens=setting.get('lens',{})
        if setting.get('down') or any(v!=0 for n,v in lens.items() if n not in ['c1_lens','c2_lens']):continue
        commands=setting.get('deflector',{});command=commands.get('gun_deflector')
        if not command or any(any(v) for n,v in commands.items() if n!='gun_deflector'):continue
        key=(lens.get('c1_lens',0.),lens.get('c2_lens',0.),tuple(command))
        if key in keys:return dict(output,measurement_status='unassessed',reason='duplicate_pose_requires_explicit_selection')
        keys.add(key);sampling=row.get('gun_sampling',{})
        value=sampling.get('raw_moments') if sampling.get('status')=='available' else row.get('blank')
        if value is None:return dict(output,measurement_status='unassessed',reason='missing_or_unresolved_centroid')
        selected.append(row);moments.append(value)
        covariance=sampling.get('centroid_covariance_m2') if sampling.get('status')=='available' else None
        if covariance is None:all_covariance=False
        covariances.append(covariance)
        frames.append(dict(frame_id=row.get('frame_id'),archived_fit_centroid_rejected=row.get('blank') is None,
            empirical_sampling_available=covariance is not None,ellipse_eigenvalue_ratio=sampling.get('ellipse_eigenvalue_ratio'),
            capture_fraction=sampling.get('capture_fraction')))
    try:
        feature=mixed_pose_phase_closure(selected,moments)
    except (ValueError,KeyError,ZeroDivisionError,TypeError) as error:
        return dict(output,measurement_status='unassessed',reason='missing_or_invalid_required_pose',detail=str(error))
    output.update(measurement_status='continuous_only',phase=feature,frames=frames)
    if all_covariance:
        try:
            covariance=mixed_phase_covariance(selected,moments,covariances)
            output['sampling']=covariance
            sigma=np.asarray(covariance['sampling_sigma_deg'])
            output['sampling_standardized_closure_by_parity']=[
                [float(r['closure_deg_by_shared_parity'][p]/sd) if sd>0 else None for r,sd in zip(feature['mixed'],sigma)] for p in [0,1]]
        except ValueError as error:output['sampling']=dict(status='unassessed',reason=str(error))
    else:output['sampling']=dict(status='unassessed',reason='empirical_per_frame_covariance_not_recorded')
    return output
