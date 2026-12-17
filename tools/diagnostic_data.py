"""Public measurement extraction and conditional-flow inference without scoring."""
import hashlib
import json
from time import monotonic
from pathlib import Path
import numpy as np
from pipeline.v2 import level3 as l3
from pipeline.v2.measurements import CameraFrame
from tools.diagnostic_protocol import OUT, ROOT, SEEDS, BUDGETS, LENSES, frames, digest
from em_agent.contracts import (Action, ObservationLog, ObservationFrame, extract_patches_deterministic,
                               PARAM_NAMES, sample_z_prior)
from experimental.neural_start import checkpoint_path


def extract(seed, dest=OUT):
    folder=dest/'observations'/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    rows=[]
    arrays=[]
    for i,(r,img) in enumerate(frames(seed,dest)):
        started=monotonic()
        cmd,snap=r['command'],r['metadata']
        fr=CameraFrame.from_snapshot(dict(snap,image=img))
        st={k:cmd[k] for k in ('lens','deflector','down')}
        kind={'gun':'s1_gun','coupled':'s1_defl','sweep':'s0_curr',
              'isolated':'s1_tilted' if cmd['deflector'] else 's1_axial','bragg':'bragg'}[cmd['group']]
        if cmd['group']=='sweep' and cmd['down']:
            kind='s0_curr_dn'
        row=dict(frame_id=f'frame_{i:06}', kind=kind, setting=st, blank=None,
                 bragg=None, cells=None, px=fr.pixel_m, beam_current_A=snap['beam_current_A'],
                 label=cmd['label'],group=cmd['group'],rejected=None)
        if cmd['specimen']:
            try:
                row['bragg']=fr.diffraction()
            except ValueError as exc:
                row['rejected']=str(exc)
        else:
            row.update(fr.blank())
            if row['blank'] is not None:
                row['blank']=row['blank'].tolist()
                row['use_radius']=bool(np.exp(row['blank'][2])/fr.pixel_m>=1.5)
            else:
                row['rejected']='Insufficient detector capture or no valid moment'
        row['feature_seconds']=monotonic()-started
        t=monotonic()
        arrays.append(extract_patches_deterministic(img,pixel_size_m=fr.pixel_m))
        row['patch_seconds']=monotonic()-t
        rows.append(row)
    np.savez_compressed(folder/'features.npz',*[np.stack(group) for group in zip(*arrays)])
    raw=json.dumps(rows,allow_nan=False,default=lambda v:v.item())
    (folder/'rows.json').write_text(raw)
    (folder/'frozen.json').write_text(json.dumps({key:digest(folder/key) for key in ['features.npz','rows.json']}))
    print(seed, 'accepted',sum(r['blank'] is not None for r in rows),'blanks',
          sum(r['bragg'] is not None for r in rows),'Bragg',flush=True)


def observations(seed, n, dest=OUT):
    folder=dest/'observations'/str(seed)
    freeze=json.loads((folder/'frozen.json').read_text())
    if not all(digest(folder/k)==v for k,v in freeze.items()):
        raise ValueError('Observation checksum mismatch')
    rows=json.loads((folder/'rows.json').read_text())[:n]
    manifest=json.loads((dest/'capture'/str(seed)/'manifest.json').read_text())
    public=manifest['frames'][:n]
    obs=ObservationLog.for_level('L3')
    with np.load(folder/'features.npz',allow_pickle=False) as data:
        features=[data[f'arr_{i}'][:n] for i in range(3)]
    for i,(row,v) in enumerate(zip(rows,public,strict=True)):
        c,m=v['command'],v['metadata']
        assert row['label']==c['label'] and row['frame_id']==f'frame_{i:06}'
        if row['blank'] is not None:
            row['blank']=np.asarray(row['blank'])
        act=Action(c['lens'],c['deflector'],c['specimen'],c['exposure_s'],4,0.,tuple(c['down']))
        obs.frames.append(ObservationFrame(row['frame_id'],act,np.asarray(v['directions'],np.int8),
                          m['beam_current_A'],m['electrons'],m['pixel_size_m'],*[a[i] for a in features]))
    obs.acquisitions = len(obs.frames)
    assert len(obs.frames)==n
    return rows,public,obs


def infer(runner, obs, seed, samples=256, reweight=True):
    """Run Round-1b once. Its wrapper applies the ESS rule and resamples."""
    t=monotonic()
    b=runner.infer(obs,n_samples=samples,n_steps=32,reweight_oracle_prior=reweight,seed=seed)
    adjusted=b.samples
    if adjusted.shape!=(samples,52) or not np.isfinite(adjusted).all():
        raise ValueError("Invalid posterior samples")
    m=b.metadata
    data=dict(samples=samples,seed=seed,steps=32,reweight_requested=reweight,
              reweight_applied=bool(m['reweight_oracle_prior'] and not m['importance_fallback']),
              effective_sample_size=float(m['importance_ess']),
              wrapper_reweight=m['reweight_oracle_prior'],mean=b.z_mean.tolist(),sd=b.z_sd.tolist(),
              median=np.median(adjusted,axis=0).tolist(),checkpoint=m['checkpoint'])
    chosen=[np.asarray(data['median'])]
    for draw in adjusted:
        if all(not np.array_equal(draw,old) for old in chosen):
            chosen.append(draw)
            if len(chosen)==8:break
    if len(chosen)!=8:
        raise ValueError('Need eight distinct network starts')
    data['starts']=np.array(chosen).tolist()
    data['seconds']=monotonic()-t
    return data


def model():
    from em_agent.tools.neural_eyes import NeuralEyes
    return NeuralEyes(checkpoint_path(ROOT/'round1b.pt'),'cpu')


def prepare(seed, runner, dest=OUT, budgets=(64,32,40)):
    assert seed in SEEDS
    if not budgets or not set(budgets).issubset(BUDGETS):
        raise ValueError('Invalid acquisition budget')
    if not (dest/'observations'/str(seed)/'frozen.json').exists():
        extract(seed,dest)
    folder=dest/'round1b_initial'/str(seed)
    folder.mkdir(parents=True,exist_ok=False)
    for n in budgets:
        rows,public,obs=observations(seed,n,dest)
        result=infer(runner,obs,seed)
        result.update(level='L3',n=n,seed=seed,frame_hashes=[v['image_sha256'] for v in public],
                      current_probe_frames=0,bragg_count=sum(v['command']['specimen'] for v in public),
                      network_preprocess_s=sum(r['patch_seconds'] for r in rows),
                      physics_preprocess_s=sum(r['feature_seconds'] for r in rows),
                      acquisition_s=sum(v['seconds'] for v in public))
        # One prior-normalized nominal vector and seven independent truncated prior draws.
        t=monotonic()
        result['random']=sample_z_prior(np.random.default_rng([314159,seed]),7,widened=False).tolist()
        result['prior_sampling_s']=monotonic()-t
        path=folder/f'{n}.json'
        path.write_text(json.dumps(result,allow_nan=False))
        print('Neural proposal',seed,n,round(result['seconds'],3),'s, ESS',result['effective_sample_size'],
              'prior weighting',result['reweight_applied'],flush=True)
    (folder/'frozen.json').write_text(json.dumps({n:digest(folder/f'{n}.json') for n in budgets}))


if __name__=='__main__':
    import sys
    prepare(int(sys.argv[1]),model())
