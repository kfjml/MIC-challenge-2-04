"""Summarize concentration of paired gains and how often the fit hits the limit."""
import csv
import json
from statistics import median, mean

from tools.benchmark_summary import OUT, DEV, cohort, paired


def inspect(rows, n, method, count, baseline, tolerance=0.0):
    def group(frames, arm):
        return cohort([r for r in rows if int(r['frames'])==frames and r['method']==arm], DEV)
    a, b = group(count,baseline), group(n,method)
    if n==count and any(x['posterior_sha256']!=y['posterior_sha256'] for x,y in zip(a,b)):
        raise ValueError('Mismatched observations')
    d = [float(y['total'])-float(x['total']) for x,y in zip(a,b)]
    summary = paired([x['total'] for x in a], [y['total'] for y in b])
    def subset(index):
        if not index:
            return dict(n=0)
        return dict(n=len(index), seeds=[DEV[i] for i in index],
                    mean=mean(d[i] for i in index), median=median(d[i] for i in index),
                    physics_at_limit=sum(int(a[i]['at_cap']) for i in index),
                    hybrid_at_limit=sum(int(b[i]['at_cap']) for i in index),
                    physics_nonstationary=sum(a[i]['stationary']=='False' for i in index),
                    hybrid_nonstationary=sum(b[i]['stationary']=='False' for i in index))
    win = subset([i for i,v in enumerate(d) if v>tolerance])
    tie = subset([i for i,v in enumerate(d) if abs(v)<=tolerance])
    loss = subset([i for i,v in enumerate(d) if v< -tolerance])
    assert win['n']+tie['n']+loss['n']==len(DEV)
    return dict(frames=n,method=method,base_frames=count,base=baseline,tolerance=tolerance,
                mean=summary['delta'],ci95=summary['ci95'],median=summary['median'],
                higher=win,similar=tie,lower=loss)


def summarize(rows):
    return dict(half_staged=inspect(rows,32,'hybrid1',64,'causal'),
                half_eight=inspect(rows,32,'hybrid8',64,'random8'),
                same_eight=[inspect(rows,n,'hybrid8',n,'random8',.0001) for n in (32,40,64)],
                same_single=[inspect(rows,n,'hybrid1',n,'causal',.0001) for n in (32,40,64)])


if __name__=='__main__':
    with (OUT/'diagnostic_scores.csv').open() as stream:
        data=summarize(list(csv.DictReader(stream)))
    (OUT/'diagnostic_reliability.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
