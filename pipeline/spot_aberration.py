"""Finite-ray correction to the camera moments of a displaced aperture image."""
import numba as nb
import numpy as np
import fastpred
import fastsim as fs


def supported(setting):


    lens = setting["lens"]
    return (any(any(xy) for xy in setting["deflector"].values())
            and all(lens.get(n,1.)==0 for n in ("mini_condenser","objective_lens","c3_lens"))
            and not any(setting["deflector"].get("gun_deflector",(0,0)))
            and any(lens.get(n,1.)>0 for n in ("diffraction_lens","intermediate_lens",
                                                 "projector_lens_1","projector_lens_2")))


@nb.njit(parallel=True,cache=True)
def _rays(lenses,c2,cm,maps,z,radius,source_sigma):
    rays=np.empty((len(lenses),8,4))
    for j in nb.prange(len(lenses)):
        planes=np.array([fs.Z0,z[j],fs.ZSPEC])
        g=np.empty((3,2,2))
        fs._propagate(lenses[j],c2[j],planes,g)
        spec_ap=fs._lab_nb(lenses[j],cm[j],g,planes,fs.ZSPEC,z[j])
        source_spec=maps[j,16:32].reshape(4,4)
        source_ap=spec_ap@source_spec
        aperture=np.linalg.solve(source_ap[:2,2:].T.copy(),source_spec[:,2:].T.copy()).T
        source=source_spec[:,:2]-aperture@source_ap[:2,:2]
        directions=np.column_stack((aperture*radius,2*source_sigma*source))
        for axis in range(4):
            rays[j,2*axis]=maps[j,34:38]+directions[:,axis]
            rays[j,2*axis+1]=maps[j,34:38]-directions[:,axis]
    return rays


def _encode(spec,X,settings):
    import l1
    enc=l1.encode_batch(spec,X,settings)
    n,m=len(X),len(settings)
    lens=enc[0].reshape(n,m,fs.NL,5)
    ap=fs.D['apertures']['c2_aperture']
    z=np.full((n,m),ap['z'])
    for j,(name,key,*_) in enumerate(spec):
        if key=='hysteresis':
            lens[:,:,fs.LENSES.index(name),2]*=1+X[:,j,None]*np.array([-1 if name in st['down'] else 1 for st in settings])
        if name=='c2_aperture':
            z[:]=X[:,j,None]*.001
    return enc,z.ravel()


def _trace(enc,z,include_linear=True):
    import column_fit as cf
    ap=fs.D["apertures"]["c2_aperture"]
    maps=np.empty((len(z),42));fs._run_batch_nb(*enc,maps)
    args=(*enc[:3],maps,z.ravel(),ap['diameter']/2,fs.D['source_size_fwhm']/2.3548)
    linear=cf._blank_features(*args) if include_linear else None
    rays=_rays(*args)
    projected=np.empty((len(rays),8,2))
    fastpred.predict_batch(*enc,rays,np.full(len(rays),8),3,40.,.08,projected)
    centres=projected.mean(axis=1)
    r2=2*np.square(projected-centres[:,None]).sum(axis=2).mean(axis=1)
    finite=np.column_stack((centres,.5*np.log(r2)))
    return linear,finite

def moments(spec,X,settings):
    enc,z=_encode(spec,X,settings)
    return tuple(m.reshape(len(X),len(settings),3) for m in _trace(enc,z))


def predict_unique(spec,X,settings):
    """Reuse identical jobs across sparse finite differences in the joint solver."""
    encodings=[]
    heights=[]
    indices=[]
    count=0
    for st in settings:
        live=[j for j,(n,k,*_) in enumerate(spec) if n=="c2_aperture" or
              (n in fs.LENSES and st["lens"].get(n,1.)!=0) or
              (n in fs.DEFLECTORS and any(st["deflector"].get(n,(0,0))))]
        _,ix,inv=np.unique(X[:,live],axis=0,return_index=True,return_inverse=True)
        enc,z=_encode(spec,X[ix],[st])
        encodings.append(enc)
        heights.append(z)
        indices.append(count+inv)
        count+=len(ix)
    arrays=tuple(np.concatenate(group) for group in zip(*encodings))
    _,finite=_trace(arrays,np.concatenate(heights),include_linear=False)
    return finite[np.stack(indices,axis=1)]
