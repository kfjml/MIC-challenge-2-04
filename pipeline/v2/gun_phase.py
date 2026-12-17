import cmath
import math


def wrap_degrees(angle, period=360.):
    return (angle + period/2) % period - period/2


def orthogonal_pair(xrow, yrow, min_response=1e-15):
    out = dict(complete_pair=False, valid=False, reason='missing_command',
               response_real=None, response_imag=None, response_amplitude=None,
               phase_deg=None, x_amplitude=None, y_amplitude=None,
               unequal_amplitudes=None, radius_log_difference=None,
               capture_min=None, nonlinear_verified=False)
    if xrow is None or yrow is None:
        return out
    out['complete_pair'] = True
    sx,sy=xrow['setting'],yrow['setting']
    extra_x={k:v for k,v in sx.get('deflector',{}).items() if k!='gun_deflector'}
    extra_y={k:v for k,v in sy.get('deflector',{}).items() if k!='gun_deflector'}
    if sx['lens']!=sy['lens'] or sx.get('down',[])!=sy.get('down',[]) or extra_x!=extra_y:
        out['reason']='mismatched_optical_settings';return out
    qx=complex(*xrow['setting']['deflector']['gun_deflector'])
    qy=complex(*yrow['setting']['deflector']['gun_deflector'])
    out.update(x_amplitude=abs(qx),y_amplitude=abs(qy),unequal_amplitudes=not math.isclose(abs(qx),abs(qy),rel_tol=1e-12))
    if not all(math.isfinite(v) for v in (qx.real,qx.imag,qy.real,qy.imag)) or qx.real==0 or qx.imag!=0 or qy.real!=0 or qy.imag==0:
        out['reason']='not_orthogonal_axes';return out

    bx,by=xrow.get('blank'),yrow.get('blank')
    if bx is None or by is None:
        out['reason']='missing_or_rejected_centroid';return out
    if not all(math.isfinite(float(v)) for v in (*bx[:2],*by[:2])):
        out['reason']='nonfinite_centroid';return out
    h=(complex(*bx[:2])-complex(*by[:2]))/(qx-qy)
    if abs(h)<=min_response:
        out['reason']='vanishing_response';return out
    out.update(valid=True,reason='affine_assumption_only',response_real=h.real,response_imag=h.imag,
               response_amplitude=abs(h),phase_deg=math.degrees(cmath.phase(h)))
    if len(bx)>2 and len(by)>2:
        out['radius_log_difference']=float(bx[2]-by[2])
    captures=[r.get('capture') for r in (xrow,yrow)]
    if all(v is not None and math.isfinite(float(v)) for v in captures):out['capture_min']=min(captures)
    return out


def relative_phase(feature, reference):
    if not feature['valid'] or not reference['valid']:return None
    a=complex(feature['response_real'],feature['response_imag'])
    b=complex(reference['response_real'],reference['response_imag'])
    return wrap_degrees(math.degrees(cmath.phase(a/b)))


def rectangular_closure(features):
    keys=((0.,0.),(1.,0.),(0.,1.),(1.,1.))
    if any(k not in features or not features[k]['valid'] for k in keys):
        return dict(closure_available=False,closure_deg=None,closure_mod180_deg=None)
    p=[features[k]['phase_deg'] for k in keys]
    angle=p[3]-p[1]-p[2]+p[0]
    return dict(closure_available=True,closure_deg=wrap_degrees(angle),closure_mod180_deg=wrap_degrees(angle,180.))


def isolated_pairs(rows):
    groups={}
    for row in rows:
        if row.get('kind')!='s1_gun':continue
        setting=row['setting'];lens=setting['lens']
        if setting.get('down') or any(v!=0 for n,v in lens.items() if n not in ('c1_lens','c2_lens')):continue
        if any(any(v) for n,v in setting.get('deflector',{}).items() if n!='gun_deflector'):continue
        q=setting.get('deflector',{}).get('gun_deflector',[0,0])
        axis='x' if q[0]!=0 and q[1]==0 else 'y' if q[0]==0 and q[1]!=0 else None
        if axis is None:continue
        key=(float(lens['c1_lens']),float(lens['c2_lens']))
        groups.setdefault(key,{'x':[],'y':[]})[axis].append(row)
    result={}
    for key,axes in groups.items():
        duplicate=any(len(v)>1 for v in axes.values())
        f=orthogonal_pair(axes['x'][0] if axes['x'] else None,axes['y'][0] if axes['y'] else None)
        f['duplicate_axis']=duplicate
        if duplicate:f.update(valid=False,reason='duplicate_axis_requires_selection')
        f['frame_x']=axes['x'][0].get('frame_id') if axes['x'] else None
        f['frame_y']=axes['y'][0].get('frame_id') if axes['y'] else None
        result[key]=f
    return result
