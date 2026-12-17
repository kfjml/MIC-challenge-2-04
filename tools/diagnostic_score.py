"""Freeze fixed-budget predictions before any access to development reference values."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import numpy as np
from tools.diagnostic_protocol import OUT, ROOT, SEEDS, BUDGETS, digest
from tools.diagnostic_fit import ARMS, SINGLE, load_data, public_spec, select, save, ROUND1B_SHA256
from tools.start_comparison import raw_network
from pipeline.v2 import level3 as l3
from pipeline.v2.validation import validate_submission

METHODS = ('nominal','random8','causal','network','hybrid1','hybrid4','hybrid8')


def freeze_case(base, seed, n, methods):
    path = base/'predictions'/str(seed)/f'{n}.json'
    raw = json.loads(path.read_text())
    rows,_,p,ck = load_data(seed,n,base)
    if (raw['seed']!=seed or raw['n']!=n or raw['posterior_sha256']!=ck
        or raw['weights']!=ROUND1B_SHA256 or raw['observations_sha256']!=digest(
            base/'observations'/str(seed)/'frozen.json')):
        raise ValueError('Changed observation or prediction identity')
    manifest = json.loads((base/'capture'/str(seed)/'manifest.json').read_text())
    actual = manifest['frames'][:n]
    units = sum(r['metadata']['cost'] for r in actual)
    assert len(actual)==n and units==n/2 and actual[-1]['metadata']['budget_used']==units
    result = []
    for method in methods:
        nn = method.startswith('hybrid') or method=='network'
        seconds = p['seconds']+p['network_preprocess_s'] if nn else 0
        if method=='random8':
            seconds += p['prior_sampling_s']
        if method=='network':
            fit = p
            trials = []
        else:
            names,cap=ARMS[method]
            trials=[raw['fits'][f'{name}-{cap}'] for name in names]
            if any(r['cap']!=cap or r['name']!=name or r.get('nfev',0)>cap
                   for r,name in zip(trials,names,strict=True)):
                raise ValueError('Mismatched candidate set')
            fit=select(raw['fits'],names,cap)
            if raw['selected'][method]!=(fit['name'] if fit else None):
                raise ValueError('Candidate was not selected by fit cost')
            seconds+=sum(r['seconds'] for r in trials)+p['physics_preprocess_s']
        row=dict(seed=seed,frames=n,method=method,units=units,blanks=n-p['bragg_count'],
                 bragg=p['bragg_count'],usable_spots=sum(r['blank'] is not None for r in rows),
                 usable_bragg=sum(r['bragg'] is not None for r in rows),
                 acquisition_s=p['acquisition_s'],solve_s=seconds,
                 starts=len(trials),failed_starts=sum('error' in r for r in trials),
                 cap_starts=sum(r.get('status')==0 for r in trials),failed=int(fit is None),
                 selected=fit.get('name','network') if fit else '',
                 at_cap=int(fit is not None and fit.get('status')==0),
                 nfev=sum(r.get('nfev',0) for r in trials),cost=fit.get('cost') if fit else None,
                 stationary=fit.get('stationary') if fit else None,
                 jacobian_condition=fit.get('condition') if fit else None,
                 jacobian_step_change=fit.get('step_change') if fit else None,
                 rank=fit.get('rank') if fit else None,
                 reweighted=p['reweight_applied'] if nn else None,posterior_sha256=ck,
                 prediction_sha256=digest(path))
        result.append(dict(info=row,mean=fit['mean'] if fit else None,sd=fit['sd'] if fit else None))
    return dict(seed=seed,frames=n,weights=raw['weights'],images=p['frame_hashes'],predictions=result)


def freeze(base, folder, seeds=SEEDS, budgets=BUDGETS, methods=METHODS):
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'diagnostic_predictions.json.gz'
    cases=[freeze_case(base,s,n,methods) for s in seeds for n in budgets]
    data=json.dumps(cases,allow_nan=False,separators=(',',':')).encode()
    file.write_bytes(gzip.compress(data,compresslevel=5,mtime=0))
    manifest=dict(seeds=seeds,budgets=budgets,methods=methods,archive_sha256=digest(file),
                  sources={name:digest(ROOT/name) for name in [
                    'tools/diagnostic_protocol.py','tools/diagnostic_data.py','tools/diagnostic_fit.py',
                    'tools/diagnostic_score.py','tools/diagnostic_batch.py','pipeline/v2/level3.py',
                    'em_agent/contracts.py','em_agent/tools/neural_eyes.py',
                    'EDMORE/vendor/talos-twin/tem_twin3/column_oracle/score.py']})
    save(folder/'diagnostic_freeze.json',manifest)


def evaluate(folder):
    from tem_twin3.column_oracle.score import score
    file=folder/'diagnostic_predictions.json.gz'
    manifest=json.loads((folder/'diagnostic_freeze.json').read_text())
    assert digest(file)==manifest['archive_sha256']
    for name,h in manifest['sources'].items():
        if digest(ROOT/name)!=h:
            raise ValueError('Study code changed since freeze '+name)
    cases=json.loads(gzip.decompress(file.read_bytes()))
    assert [(r['seed'],r['frames']) for r in cases]==[
        (seed,n) for seed in manifest['seeds'] for n in manifest['budgets']]
    spec=public_spec()
    rows=[]
    for seed in manifest['seeds']:
        col=l3.ColumnOracle('L3',seed)
        assert spec==l3.l3_param_spec(col)
        truth,nominal=col.truth(),col.nominal()
        for case in [r for r in cases if r['seed']==seed]:
            n=case['frames']
            assert case['weights']==ROUND1B_SHA256 and len(case['images'])==n
            assert [r['info']['method'] for r in case['predictions']]==manifest['methods']
            for record in case['predictions']:
                row=record['info']
                assert row['seed']==seed and row['frames']==n
                if row['failed']:
                    rows.append(dict(**row,total=0.,accuracy=0.,interval=0.,coverage=0.))
                    continue
                belief=SimpleNamespace(z_mean=record['mean'],z_sd=record['sd'])
                sub=raw_network(spec,belief,seed,n)
                validate_submission(sub,col.hidden_parameters(),level='L3',seed=seed)
                r=score(sub,truth,nominal)
                assert len(r['rows'])==52
                covered=[]
                for v in r['rows']:
                    name,key=v['parameter'].rsplit('.',1)
                    covered.append(abs(v['error'])<=2*sub['estimates'][name][key][1])
                rows.append(dict(**row,total=r['total'],accuracy=r['accuracy'],interval=r['interval'],
                                 coverage=mean(covered)))
    with (folder/'diagnostic_scores.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for n in manifest['budgets']:
        print(n,[(k,round(mean(r['total'] for r in rows if r['frames']==n and r['method']==k),5))
                 for k in manifest['methods']],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('freeze','score'))
    parser.add_argument('--base',type=Path,default=OUT)
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    if args.stage=='freeze':
        freeze(args.base,args.output)
    else:
        evaluate(args.output)
