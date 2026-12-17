"""Reproduce the scores and paired differences from the packaged per-seed tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
DEV = tuple(range(801,829))
TEST = tuple(range(865,877))


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def cohort(rows, seeds):
    group = sorted(rows, key=lambda x:int(x['seed']))
    if tuple(int(row['seed']) for row in group) != seeds:
        raise ValueError("A complete set of distinct seeds is required")
    return group


def interval(x):
    """Fixed-seed percentile interval for the mean. Input is one value per seed."""
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Finite, one-dimensional seed measurements are required")
    indices = np.random.default_rng(42).integers(0, len(a), (20_000, len(a)))
    return np.percentile(a[indices].mean(axis=1), (2.5, 97.5)).tolist()


def scores(rows, seeds=TEST, *, withhold=False):
    group = cohort(rows, seeds)
    submitted = [r['status']=='completed' and not (withhold and r.get('fallback')) for r in group]
    values = np.array([float(r['total']) if ok else 0. for ok,r in zip(submitted,group)])
    if np.any((values < 0) | (values > 1)):
        raise ValueError("Score outside the challenge scale")
    return dict(n=len(group), submitted=sum(submitted), score=float(values.mean()),
                ci95=interval(values), worst=float(values.min()),
                worst_seeds=[int(r['seed']) for r,v in zip(group,values) if v==values.min()],
                frames=float(np.mean([int(r['images']) for r in group])),
                coverage=float(np.mean([float(r['coverage_2sigma']) for r in group])) if all(submitted) else None)


def paired(physics, assisted):
    a,b = np.array(physics,float),np.array(assisted,float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Pair by seed before computing differences")
    d = b-a
    return dict(n=len(a), physics=float(a.mean()), hybrid=float(b.mean()),
                delta=float(d.mean()), median=float(np.median(d)), ci95=interval(d),
                wins=int(sum(d>0)), ties=int(sum(d==0)), losses=int(sum(d<0)))


def budget_comparison():
    rows = read(OUT/'frame_budget.csv')
    tests = []
    for n in sorted(set(int(r['frames']) for r in rows)):
        group = cohort([r for r in rows if int(r['frames'])==n], DEV)
        if any(int(r['blanks'])+20!=n or r['hybrid']!=r[r['selected']] for r in group):
            raise ValueError("Inconsistent exposure count or start selection")
        phys = [r['physics'] for r in group]
        tests.append(dict(frames=n, blanks=n-20,
                          **paired(phys, [r['hybrid'] for r in group]),
                          forced_network_start=paired(phys, [r['network_start'] for r in group]),
                          physics_coverage=float(np.mean([float(r['physics_coverage']) for r in group])),
                          hybrid_coverage=float(np.mean([float(r['hybrid_coverage']) for r in group]))))
    return tests


def direct_starts():
    """Compare one joint refinement from all nominal or all network values."""
    rows = read(OUT/'start_comparison.csv')
    if len(rows) != 2 * len(DEV):
        raise ValueError("Both direct-fit budgets are required")
    tests = []
    for count in (40, 64):
        group = cohort([r for r in rows if int(r['frames'])==count], DEV)
        tests.append(dict(frames=count,
                          **paired([r['nominal'] for r in group], [r['hybrid1'] for r in group]),
                          network=float(np.mean([float(r['direct']) for r in group]))))
    return tests


def summary():
    new = read(OUT/'holdout.csv')
    old = read(OUT/'holdout_previous.csv')
    dev = read(OUT/'development.csv')
    prior = read(OUT/'prior.csv')
    runs = {level:scores([r for r in new if r['level']==level]) for level in ('L1','L2','L3')}
    runs['prior'] = scores(prior)
    runs['old'] = scores([r for r in old if r['level']=='L3'])
    p = cohort(read(OUT/'prefix.csv'), DEV[:8])
    m = np.array([float(r['nominal_mae']) for r in p])
    n = np.array([float(r['network_mae']) for r in p])
    init = dict(n=len(p), nominal=float(m.mean()), network=float(n.mean()),
                delta=float((n-m).mean()), ci95=interval(n-m), improved=int(sum(n<m)))
    from tools.diagnostic_summary import summarize_csv
    return dict(diagnostics=summarize_csv(),fallback_count=sum(bool(r.get("fallback")) for r in new if r["level"]=="L3"),holdout=runs, development=scores(dev, DEV), without_fallback=scores(dev, DEV, withhold=True),
                budgets=budget_comparison(), direct_starts=direct_starts(), prefix_mae=init,
                transfer=json.loads((OUT/'transfer.json').read_text()))


if __name__ == '__main__':
    text = json.dumps(summary(), indent=2, allow_nan=False)
    (OUT/'summary.json').write_text(text+'\n')
    print(text)
