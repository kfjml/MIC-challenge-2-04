"""Fixed-observation L3 fits. No reference parameters or scores are available here."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import json
from pathlib import Path
from time import monotonic, process_time

import numpy as np
from tools.diagnostic_protocol import OUT, SEEDS, BUDGETS, LENSES, digest
from tools.diagnostic_data import observations
from tools.diagnostic_batch import packed_jobs
from pipeline.v2 import level3 as l3
from pipeline.v2.common import honest_posterior_1d
from em_agent.contracts import PARAM_NAMES
# The study identifies the original trained state, also distributed as an
# inference-only export. Both archive digests are in results/round1b_model.json.
from experimental.neural_start import ROUND1B_ORIGINAL_SHA256 as ROUND1B_SHA256

# Each value gives the candidate labels in deterministic tie order and the
# maximum number of nonlinear function evaluations per joint fit.
ARMS = {
    'nominal': (('nominal',), 35),
    'causal': (('causal',), 35),
    'hybrid1': (('flow0',), 35),
    'random8': (('nominal',) + tuple(f'prior{i}' for i in range(1,8)), 28),
    'hybrid8': (tuple(f'flow{i}' for i in range(8)), 28),
    'hybrid4': (tuple(f'flow{i}' for i in range(4)), 30),
}
SINGLE = ('nominal','hybrid1','causal')
MULTI = ('random8','hybrid8','hybrid4')


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, allow_nan=False, separators=(',',':')))
    tmp.replace(path)


@lru_cache(maxsize=1)
def public_spec():
    # Nominal design, names of the free coordinates and the posted prior scales.
    spec = l3.l3_param_spec(l3.ColumnOracle('L3', SEEDS[0]))
    assert tuple(f'{s[0]}.{s[1]}' for s in spec)==PARAM_NAMES
    return spec


def load_data(seed, n, base=OUT):
    if seed not in SEEDS or n not in BUDGETS:
        raise ValueError('Development sequences only')
    folder = base/'round1b_initial'/str(seed)
    path = folder/f'{n}.json'
    ck = digest(path)
    if json.loads((folder/'frozen.json').read_text())[str(n)]!=ck:
        raise ValueError('Posterior file changed')
    proposal = json.loads(path.read_text())
    rows, public, _ = observations(seed, n, base)
    if (proposal['seed']!=seed or proposal['n']!=n or proposal['checkpoint']!='round1b.pt'
            or proposal['frame_hashes']!=[v['image_sha256'] for v in public]
            or proposal['samples']!=256 or proposal['steps']!=32
            or not proposal['reweight_requested']):
        raise ValueError('Input does not match the fixed study design')
    by = {r['label']:r for r in rows}
    pairs = [(by[f'u{i}'],by[f'u{i+2}'],lens)
             for i,lens in zip((1,4,7),LENSES[:3]) if f'u{i+2}' in by]
    assert all(lens in down['setting']['down'] and not up['setting']['down']
               for up,down,lens in pairs)
    return rows, pairs, proposal, ck


def fit_one(spec, rows, pairs, proposal, name, cap, packed=True):
    start, cpu = monotonic(), process_time()
    z = np.zeros(52)
    if name.startswith('flow'):
        z = np.array(proposal['starts'][int(name[4:])], dtype=float)
    elif name.startswith('prior'):
        z = np.array(proposal['random'][int(name[5:])-1], dtype=float)
    elif name == 'causal':
        s0 = [r for r in rows if r['group']=='sweep']
        s1 = [r for r in rows if r['group'] in ('gun','coupled','isolated')]
        z = l3._causal_stage1_init(spec,s0,s1,pairs,z,l3.NoiseConfigL3())
    elif name != 'nominal':
        raise ValueError(name)
    lo, hi = (np.array([s[j] for s in spec]) for j in (4,5))
    if z.shape!=(52,) or not np.isfinite(z).all():
        raise ValueError('Bad start')
    with packed_jobs() if packed else nullcontext():
        f = l3.fit_joint_l3(spec,rows,curr_pairs=pairs,z_init=np.clip(z,lo+1e-6,hi-1e-6),
                            robust=False,max_nfev=cap,hyst_prior_reg=.1,reuse_jacobians=True)
    mean, sd = zip(*(honest_posterior_1d(v,c,g,a,b) for v,c,g,a,b in
                     zip(f['z'],f['cov_z'].diagonal(),f['grad_z'],lo,hi,strict=True)))
    res, diag = f['fit'], f['numerical_diagnostics']
    if (not np.isfinite(res.cost) or not np.isfinite([mean,sd]).all()
            or np.min(sd)<=0 or res.status<0):
        raise FloatingPointError('Invalid fit')
    return dict(name=name,cap=cap,mean=mean,sd=sd,mode=f['z'].tolist(),
                cost=float(res.cost),nfev=int(res.nfev),status=int(res.status),
                chi2=float(f['chi2_red']),stationary=bool(diag['locally_stationary']),
                step_change=float(diag['jacobian_relative_step_difference']),
                condition=float(np.linalg.cond(res.jac)),
                rank=int(np.linalg.matrix_rank(res.jac[:-len(spec)])),
                seconds=monotonic()-start,cpu_s=process_time()-cpu)


def select(fits, names, cap):
    options=[fits[f'{name}-{cap}'] for name in names]
    valid=[r for r in options if 'error' not in r]
    return min(valid,key=lambda r:r['cost']) if valid else None


def predict(job):
    seed,n,arms,base=job
    base=Path(base)
    rows,pairs,p,ck=load_data(seed,n,base)
    spec=public_spec()
    folder=base/'predictions'/str(seed)
    target=folder/f'{n}.json'
    data=dict(seed=seed,n=n,posterior_sha256=ck,weights=ROUND1B_SHA256,
              observations_sha256=digest(base/'observations'/str(seed)/'frozen.json'),
              fits={},selected={})
    if target.exists():
        prev=json.loads(target.read_text())
        if any(data[k]!=prev[k] for k in data if k not in ('fits','selected')):
            raise ValueError('Cannot mix stages with different observations')
        data=prev
    fits=data['fits']
    started=monotonic()
    for arm in arms:
        names,cap=ARMS[arm]
        for name in names:
            key=f'{name}-{cap}'
            if key in fits:
                continue
            # A converged trajectory is identical when the cap is increased
            # or when the lower cap still leaves at least one unused evaluation.
            prev=next((v for v in fits.values() if v['name']==name and
                       v.get('status',0)>0 and v['nfev']<min(v['cap'],cap)),None)
            if prev:
                result=dict(prev,cap=cap,reused=prev.get('reused',prev['cap']))
            else:
                t=monotonic()
                try:
                    result=fit_one(spec,rows,pairs,p,name,cap)
                except (FloatingPointError,np.linalg.LinAlgError,OverflowError) as e:
                    result=dict(name=name,cap=cap,error=type(e).__name__,seconds=monotonic()-t)
            fits[key]=result
            save(target,data)
        chosen=select(fits,names,cap)
        data['selected'][arm]=None if chosen is None else chosen['name']
        save(target,data)
    print(f'{seed} {n} {",".join(arms)} {monotonic()-started:.1f}s',flush=True)
    return digest(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    parser.add_argument('--frames',type=int,nargs='+',choices=BUDGETS,default=BUDGETS)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--base',type=Path,default=OUT)
    args=parser.parse_args()
    jobs=[(s,n,SINGLE+MULTI,args.base) for s in args.seeds for n in args.frames]
    if len(jobs)!=len(set(jobs)):
        raise ValueError('Duplicate jobs')
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(predict,jobs))
