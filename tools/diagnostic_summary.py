"""Summarize development predictions and paired differences, resampling seeds."""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from statistics import median,mean
import numpy as np
from tools.benchmark_summary import interval, paired, cohort, DEV, OUT

METHODS=('nominal','random8','causal','network','hybrid1','hybrid4','hybrid8')
BUDGETS=(32,40,64)


def describe(rows):
    a=[float(r['total']) for r in rows]
    if not all(0 <= score <= 1 for score in a):
        raise ValueError('Score outside [0, 1]')
    low=a.index(min(a))
    d=dict(n=len(a),score=mean(a),median=median(a),worst=a[low],
           worst_seed=int(rows[low]['seed']),ci95=interval(a),
           below_0_7=sum(score < .7 for score in a))
    for k in ('accuracy','interval','coverage','acquisition_s','solve_s',
              'usable_spots','usable_bragg','units'):
        d[k]=mean(float(r[k]) for r in rows)
    for k in ('failed','failed_starts','starts','cap_starts','at_cap'):
        d[k]=sum(int(r[k]) for r in rows)
    d['reweight_cases']=sum(r['reweighted']=='True' for r in rows)
    d['nonstationary']=sum(r['stationary']=='False' for r in rows)
    return d


def compare(first,second,seeds):
    a=np.asarray([float(r['total']) for r in first])
    b=np.asarray([float(r['total']) for r in second])
    d=b-a
    idx=int(np.argmax(d))
    stats=paired(a,b)
    if not -1 <= d.min() <= stats['median'] <= d.max() <= 1:
        raise ValueError('Median outside the observed paired differences')
    return dict(**stats,min_delta=float(d.min()),max_delta=float(d.max()),
                within_1e_4=int(np.sum(abs(d)<1e-4)),
                above_1e_4=int(np.sum(d>1e-4)),below_minus_1e_4=int(np.sum(d< -1e-4)),
                largest_gain_seed=seeds[idx],without_largest_gain=float(np.delete(d,idx).mean()),
                min_leave_one_out=float(min((d.sum()-d)/(len(d)-1))),
                max_leave_one_out=float(max((d.sum()-d)/(len(d)-1))))


def summarize(rows, seeds=DEV, budgets=BUDGETS, methods=METHODS):
    if len(rows)!=len(seeds)*len(budgets)*len(methods):
        raise ValueError('Incomplete study')
    tables={}
    scores=[]
    differences=[]
    for n in budgets:
        for method in methods:
            group=cohort([r for r in rows if int(r['frames'])==n and r['method']==method],seeds)
            for r in group:
                if int(r['blanks'])+int(r['bragg'])!=n or float(r['units'])!=n/2:
                    raise ValueError('Inconsistent actual frame accounting')
                if abs(float(r['total'])-.6*float(r['accuracy'])-.4*float(r['interval']))>1e-12:
                    raise ValueError('Score components disagree')
            tables[n,method]=group
            scores.append(dict(frames=n,method=method,**describe(group)))
        for i in range(len(seeds)):
            if len({tables[n,m][i]['posterior_sha256'] for m in methods})!=1:
                raise ValueError('Different inputs in matched comparison')
    for n in budgets:
        for m in ('hybrid1','hybrid4','hybrid8','network'):
            if m not in methods:continue
            for b in ('nominal','causal','random8'):
                if b not in methods:continue
                for other in sorted(set((n,max(budgets)))):
                    differences.append(dict(base_frames=other,base=b,frames=n,method=m,
                         **compare(tables[other,b],tables[n,m],seeds)))
    fit_groups={}
    for cap,label in [(1,'at_cap'),(0,'below_cap')]:
        values=[float(r['total']) for r in rows if r['method']!='network' and int(r['at_cap'])==cap]
        fit_groups[label]=dict(n=len(values),score=mean(values) if values else None)
    return dict(scores=scores,differences=differences,selected_fits=fit_groups)


def summarize_csv(folder=OUT):
    with (folder/'diagnostic_scores.csv').open() as stream:
        return summarize(list(csv.DictReader(stream)))


def write_summary(folder=OUT):
    data=summarize_csv(folder)
    for key in ('scores','differences'):
        rows=[]
        for r in data[key]:
            a,b=r['ci95']
            d={k:v for k,v in r.items() if k!='ci95'}
            rows.append(dict(**d,ci_low=a,ci_high=b))
        name='summary' if key=='scores' else 'paired'
        with (folder/f'diagnostic_{name}.csv').open('w',newline='') as stream:
            out=csv.DictWriter(stream,fieldnames=rows[0],lineterminator='\n')
            out.writeheader()
            # Keep the shortest round-trip decimal digits, without exponents that
            # spreadsheet imports or text previews can separate from the mantissa.
            for row in rows:
                out.writerow({k:format(Decimal(str(v)), 'f') if isinstance(v,float) else v
                              for k,v in row.items()})
    print(json.dumps(data,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=OUT)
    write_summary(parser.parse_args().folder)
