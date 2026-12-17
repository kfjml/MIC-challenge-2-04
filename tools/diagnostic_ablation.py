"""One-factor checks on development seed 801. Historical files are optional lab inputs."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from tools.diagnostic_protocol import OUT, ROOT, digest
from tools.diagnostic_data import observations, model
from tools.diagnostic_fit import load_data, public_spec, packed_jobs, save, l3, honest_posterior_1d
from tools.frame_budget import prefix, neural_inputs, format_fit, merge_start
from tools.start_comparison import raw_network
from pipeline.v2.validation import validate_submission

OLD='0cfc5ffb8c59acbf4be5881fe09df1e290ada1157e0a9e72e749c47ab0484657'
SEED,N=801,64


def predict(folder,previous,archive):
    from em_agent.tools.neural_eyes import NeuralEyes
    spec=public_spec()
    rows,pairs,p,_=load_data(SEED,N)
    scan=observations(SEED,N)[2]
    first,_,frames,path=prefix(archive,SEED,N)
    prior=neural_inputs(first,frames,path)
    assert len(prior.frames)==len(scan.frames)==N and digest(previous)==OLD
    _,indices=l3.stage0_current_settings()
    first_pairs=[(first[i],first[j],lens) for i,j,lens in indices
                 if first[i]['beam_current_A'] is not None and first[j]['beam_current_A'] is not None]
    new=model()
    systems={'previous':NeuralEyes(previous,'cpu'),'round1b':new}
    results=[]
    def record(protocol,network,config,fit,start,cap,bars,sub,**more):
        row=dict(protocol=protocol,network=network,inference=config,fit=fit,start=start,
                 max_nfev=cap,uncertainty=bars,**more)
        results.append(dict(row=row,submission=sub))
        print(protocol,network,config,start,cap,bars,flush=True)
    for protocol,obs in [('adaptive_prefix',prior),('diagnostic',scan)]:
        for network,m in systems.items():
            for config,k,seed,rew in [('old',128,42,False),('fixed_seed',128,801,False),
                                     ('larger_sample',256,801,False),('requested',256,801,True)]:
                if rew and network=='previous':continue
                b=m.infer(obs,n_samples=k,n_steps=32,reweight_oracle_prior=rew,seed=seed)
                sub=raw_network(spec,b,SEED,N)
                record(protocol,network,config,'network','none',0,'sample',sub)
                if protocol=='diagnostic' and network=='round1b' and rew:
                    np.testing.assert_array_equal(b.z_mean,p['mean'])
                    np.testing.assert_array_equal(np.median(b.samples,axis=0),p['median'])
    z0=np.zeros(52)
    median=np.array(p['median'])
    part=merge_start(spec,z0,median)
    assert np.count_nonzero(part)==21
    lo,hi=(np.array([s[j] for s in spec]) for j in (4,5))
    for label,z,limit in [('nominal',z0,35),('nominal',z0,40),('median52',median,35),
                          ('mean52',np.array(p['mean']),35),('median21',part,35),('median52',median,40),
                          ('prefix',z0,35)]:
        r,c=(first,first_pairs) if label=='prefix' else (rows,pairs)
        with packed_jobs():
            f=l3.fit_joint_l3(spec,r,curr_pairs=c,z_init=np.clip(z,lo+1e-6,hi-1e-6),robust=False,
                              max_nfev=limit,hyst_prior_reg=.1,reuse_jacobians=True)
        for width in (1.,1.5,'production'):
            if width=='production':
                sub=format_fit(spec,f,SEED,N)
            else:
                mu,sd=zip(*(honest_posterior_1d(v,t,g,a,b,z_scale=width) for v,t,g,a,b in zip(
                    f['z'],f['cov_z'].diagonal(),f['grad_z'],lo,hi,strict=True)))
                sub=raw_network(spec,SimpleNamespace(z_mean=mu,z_sd=sd),SEED,N)
            network='none' if label in ('prefix','nominal') else 'round1b'
            record('adaptive_prefix' if label=='prefix' else 'diagnostic', network,
                   'requested' if network=='round1b' else 'none','joint',
                   'nominal' if label=='prefix' else label,limit,width,sub,
                   cost=float(f['fit'].cost),nfev=int(f['fit'].nfev),
                   jacobian_condition=float(np.linalg.cond(f['fit'].jac)),
                   step_change=float(f['numerical_diagnostics']['jacobian_relative_step_difference']))
    file=folder/'ablation_predictions.json'
    save(file,results)
    save(folder/'ablation_hash.json',{'sha256':digest(file)})


def evaluate(folder):
    from tem_twin3.column_oracle.score import score
    file=folder/'ablation_predictions.json'
    assert digest(file)==json.loads((folder/'ablation_hash.json').read_text())['sha256']
    col=l3.ColumnOracle('L3',SEED)
    rows=[]
    for case in json.loads(file.read_text()):
        sub=case['submission']
        validate_submission(sub,col.hidden_parameters(),level='L3',seed=SEED)
        r=score(sub,col.truth(),col.nominal())
        rows.append(dict(seed=SEED,frames=N,**case['row'],total=r['total'],accuracy=r['accuracy'],interval=r['interval']))
    with (ROOT/'results/ablation801.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['predict','score'])
    parser.add_argument('--previous',type=Path)
    parser.add_argument('--archive',type=Path,default=ROOT/'runs/dev84/cases/L3')
    args=parser.parse_args()
    if args.stage=='predict':
        if args.previous is None:parser.error('The archived direct model is required for this comparison')
        predict(OUT,args.previous,args.archive)
    else:
        evaluate(OUT)
