import numpy as np
from scipy import ndimage

from render import D_CRYSTAL, wavelength

from pipeline.v2.instrument_profile import PROFILE

ANGLE = wavelength(PROFILE.ht_kv * 1e3) / D_CRYSTAL


def angular_transfer(maps):
    """Camera displacement (m, represented as x+iy) for one Au {200} reflection."""
    transfer = maps[..., :16].reshape(*maps.shape[:-1], 4, 4)
    return ANGLE * (transfer[..., 0, 2] + 1j * transfer[..., 1, 2])


def measure(image, px):
    image = np.asarray(image)
    smooth = ndimage.gaussian_filter(image.astype(float), 1.5)
    labels, count = ndimage.label(smooth > max(.08, smooth.max()*.003))
    if count < 5:
        raise ValueError("fewer than five isolated components")
    flux = np.bincount(labels.ravel(), weights=image.ravel(), minlength=count+1)
    ids = np.argsort(flux[1:])[-5:][::-1] + 1
    if flux[ids].sum() < .90*image.sum() or min(flux[ids[1:]]) < .02*image.sum():
        raise ValueError("incomplete or fragmented diffraction pattern")

    selected=np.zeros(count+1,dtype=np.int32)
    selected[ids]=np.arange(1,6)
    mask=selected[labels]
    distance,indices=ndimage.distance_transform_edt(mask==0,return_indices=True)
    mask=np.where(distance<=5,mask[tuple(indices)],0)
    if any(np.any(a) for a in (mask[0],mask[-1],mask[:,0],mask[:,-1])):
        raise ValueError("diffraction spot at detector edge")
    centres=np.asarray(ndimage.center_of_mass(image,mask,np.arange(1,6)))
    arms=(centres[1:,1]-centres[0,1])-1j*(centres[1:,0]-centres[0,0])
    length=np.abs(arms)
    phasor=np.mean((arms/length)**4)
    phase=np.angle(phasor)/4
    quadrants=np.rint((np.angle(arms)-phase)/(np.pi/2)).astype(int)%4
    if (len(set(quadrants))!=4 or abs(phasor)<.95 or length.std()>.05*length.mean()
            or np.abs(arms.mean())>.04*length.mean()):
        raise ValueError("four reflections fail symmetry check")
    return dict(length_m=float(np.mean(length)*px),angle_mod_quarter=float(phase),
                arm_scatter_px=float(length.std()),separation_px=float(length.mean()))


def residual(response, obs, px):

    length=np.maximum(abs(response),1e-20)
    measured=obs["length_m"]
    sigma=np.hypot(.2*px/measured, .006)
    angle=np.angle(np.exp(4j*(np.angle(response)-obs["angle_mod_quarter"])))/4
    return np.column_stack((np.log(length/measured), angle))/sigma


def collect(col, level, settings, paired=True, record_current=False):
    from column_fit import camera_image, set_optics, moment
    rows=[]
    for st in settings:
        set_optics(col,level,st["lens"],st["down"])
        for inserted in ((False,True) if paired else (True,)):
            col.set_specimen(inserted)
            snap=camera_image(col,2e-4 if inserted else 2e-5,4,st)
            row=dict(setting=st,blank=None,cells=None,isolated=True)
            rows.append(row)
            if snap is None:
                row["rejected"]="no usable rays"
                continue
            image,px=snap["image"],snap["pixel_size_m"]
            row["px"]=px
            try:
                if inserted:
                    row["bragg"]=measure(image,px)
                else:
                    fraction=float(image.sum()/max(snap["electrons"],1.))
                    row.update(capture=fraction,half=len(image)*px/2,detected=float(image.sum()))
                    if record_current and snap.get("beam_current_A", 0) > 0:
                        row["beam_current_A"] = float(snap["beam_current_A"])
                    if fraction>.95:
                        row["blank"]=moment(image,px).tolist()
            except ValueError as exc:
                row["rejected"]=str(exc)
    return rows


def finite_transfer(enc, jobs):
    """Trace one finite Au scattering angle in centered, rotationally symmetric optics."""
    import fastpred
    import fastsim as fs
    lens=enc[0][jobs].copy()
    if np.any(enc[6][jobs]) or np.any(enc[7][jobs]) or np.any(enc[3][jobs]):
        raise ValueError("the angular transfer model requires centered optics and nominal HT")

    inactive=(lens[:,:,2]==0) | (lens[:,:,0]+(lens[:,:,4]+1)*lens[:,:,1] < fs.ZSPEC)
    lens[inactive]=0.

    lens[:,:,1]=np.where(inactive,1.,lens[:,:,1])
    _, ix, inv=np.unique(lens.reshape(len(lens),-1),axis=0,return_index=True,return_inverse=True)
    rays=np.zeros((len(ix),1,4))
    rays[:,0,2]=ANGLE
    out=np.empty((len(ix),1,2))
    fastpred.predict_batch(lens[ix],*(a[jobs][ix] for a in enc[1:]),rays,
                           np.ones(len(ix),dtype=int),3,40.,.08,out)
    return (out[:,0,0]+1j*out[:,0,1])[inv]
