import numpy as np


def cubic_grating_cells(spec,X,settings,points_list,area_quad=True,ld=40.,*,bragg_fraction=0.):
    if not area_quad:
        raise ValueError('Experimental cubic-cell adapter requires area_quad=True')
    if not np.isfinite(bragg_fraction) or not 0<=bragg_fraction<=1:
        raise ValueError('Bragg mixture fraction must be finite in [0,1]')
    if len(settings)!=len(points_list) or not settings:
        raise ValueError('Nonempty matched settings/point lists required')
    if any(any(st.get('deflector',{}).get('gun_deflector',(0.,0.))) for st in settings):
        raise ValueError('Cubic illumination adapter not validated for active gun commands')
    from pipeline.v2 import level1
    X=np.atleast_2d(np.asarray(X,float))
    result=level1.grating_cells_from_spec(spec,X,settings,points_list,
                    default_lens=1.,bragg_frac=float(bragg_fraction),ld=float(ld),df=.2,hmax=4e-3)
    out=np.zeros((len(X),len(settings),max(len(p) for p in points_list),2))
    for i,(pred,pts) in enumerate(zip(result,points_list)):
        pred=np.asarray(pred)
        if pred.shape!=(len(X),len(pts),2) or not np.isfinite(pred).all():
            raise ValueError('Nonfinite or malformed cubic grating prediction')
        out[:,i,:len(pts)]=pred
    return out
