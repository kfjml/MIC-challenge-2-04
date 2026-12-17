"""L3 initialization ablation on fixed acquisition prefixes.

This independent study uses *all* camera arrays including the 20 current probes.
Unlike frame_budget, the fit starts directly at a 52-parameter vector, without
a causal prefit. Select each restart by physical objective before scoring.
"""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from tools.frame_budget import SEEDS, ROOT, format_fit, l3, model, neural_inputs, prefix
from tools.benchmark_summary import paired
from pipeline.v2.validation import validate_submission

BUDGETS = (40, 64)


def raw_network(spec, belief, seed, n):
    """Report unrefined network moments in the same physical units as the fits."""
    est, labels = {}, {}
    for (name, key, centre, prior, *_), z, sd in zip(spec, belief.z_mean, belief.z_sd, strict=True):
        est.setdefault(name, {})[key] = [float(centre + prior*z), float(prior*sd)]
        labels[f'{name}.{key}'] = 'well' if sd < .1 else 'coarse' if sd < .5 else 'not'
    return dict(team='budget', level='L3', seed=seed, acquisitions=n,
                estimates=est, identifiability=labels)


def fit_starts(rows, spec, seed, candidates):
    _, pairs = l3.stage0_current_settings()
    currents = [(rows[i], rows[j], lens) for i, j, lens in pairs
                if rows[i]['beam_current_A'] is not None and rows[j]['beam_current_A'] is not None]
    lower, upper = [np.array([s[j] for s in spec]) for j in (4, 5)]
    out = {}
    for label, point in candidates.items():
        initial = np.clip(point, lower+1e-6, upper-1e-6)
        fit = l3.fit_joint_l3(spec, rows, curr_pairs=currents, z_init=initial,
                              robust=False, noise=l3.NoiseConfigL3(), max_nfev=40,
                              multistart_obj=False, multistart_p1=False, hyst_prior_reg=.1)
        out[label] = dict(cost=float(fit['fit'].cost), nfev=int(fit['fit'].nfev),
                          submission=format_fit(spec, fit, seed, len(rows)))
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predict(job):
    archive, base, n, seed, stage = job
    t = monotonic()
    rows, _, frames, folder = prefix(archive, seed, n)
    oracle = l3.ColumnOracle('L3', seed)
    spec = l3.l3_param_spec(oracle)
    if stage == 'single':
        log = neural_inputs(rows, frames, folder)
        assert len(log.frames) == n
        belief = model().infer(log, n_samples=128, n_steps=32, reweight_oracle_prior=False, seed=42)
        from em_agent.contracts import PARAM_NAMES, sample_z_prior
        assert tuple(f'{s[0]}.{s[1]}' for s in spec) == PARAM_NAMES
        prior = sample_z_prior(np.random.default_rng([42, seed]), 8, widened=False)
        pending = {f'random_{i}': z.tolist() for i, z in enumerate(prior)}
        pending.update({f'flow_{i+1}': z.tolist() for i, z in enumerate(belief.samples[:3])})
        fits = fit_starts(rows, spec, seed, dict(nominal=np.zeros(len(spec)), flow_0=belief.z_mean))
        fits['direct'] = dict(submission=raw_network(spec, belief, seed, n))
        data = dict(seed=seed, n=n, fits=fits, pending=pending,
                    frames=[f['sha256'] for f in frames.values()])
    else:
        data = verify(base, n, seed, 'single')
        if data['frames'] != [f['sha256'] for f in frames.values()]:
            raise ValueError('Different frames between stages')
        fits = fit_starts(rows, spec, seed, data.pop('pending'))
        data['fits'].update(fits)
    for result in data['fits'].values():
        validate_submission(result['submission'], oracle.hidden_parameters(), level='L3', seed=seed)
    path = base/str(n)/stage/f'{seed}.json'
    path.write_text(json.dumps(data, allow_nan=False))
    print(f'{stage} {n} frames, {seed} in {monotonic()-t:.1f}s', flush=True)
    return sha(path)


def verify(base, n, seed, stage):
    folder = base/str(n)/stage
    path = folder/f'{seed}.json'
    manifest = json.loads((folder/'frozen.json').read_text())
    if manifest[str(seed)] != sha(path):
        raise ValueError('Prediction changed')
    case = json.loads(path.read_text())
    if (case['seed'],case['n'])!=(seed,n) or len(case['frames'])!=n:
        raise ValueError('Prediction identity mismatch')
    return case


def select(fits, stage):
    def best(names):
        return min(names, key=lambda a: fits[a]['cost'])
    chosen = dict(nominal='nominal', direct='direct', hybrid1='flow_0',
                  nominal_or_hybrid=best(['nominal', 'flow_0']))
    if stage == 'multi':
        chosen.update(random8=best([f'random_{i}' for i in range(8)]),
                      hybrid4=best([f'flow_{i}' for i in range(4)]))
    return chosen


def evaluate(base, n, stage):
    from tem_twin3.column_oracle.score import score
    rows = []
    cases = [verify(base, n, seed, stage) for seed in SEEDS]
    for case in cases:
        fits = case['fits']
        chosen = select(fits, stage)
        seed = case['seed']
        oracle = l3.ColumnOracle('L3', seed)
        row = dict(seed=seed, frames=n)
        for k, label in chosen.items():
            sub = fits[label]['submission']
            validate_submission(sub, oracle.hidden_parameters(), level='L3', seed=seed)
            if sub['acquisitions'] != n:
                raise ValueError('Mismatched frame count')
            row[k] = score(sub, oracle.truth(), oracle.nominal())['total']
            row[k+'_start'] = label
        rows.append(row)
    with (base/str(n)/stage/'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for arm in chosen:
        print(n, arm, f"{np.mean([r[arm] for r in rows]):.6f}", flush=True)
    for arm in (['nominal','random8'] if stage=='multi' else ['nominal']):
        a, b = [np.array([r[k] for r in rows]) for k in (arm, 'hybrid1')]
        print(n, arm, 'vs single hybrid', paired(a, b), 'ties within 0.0001',
              sum(abs(b-a)<1e-4), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['single','multi'])
    parser.add_argument('--archive', type=Path, default=ROOT/'runs/dev84/cases/L3')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/start-comparison')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--frames', type=int, nargs='+', choices=BUDGETS, default=BUDGETS)
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for n in args.frames:
            folder = args.output/str(n)/args.stage
            if not args.evaluate_only:
                try:
                    folder.mkdir(parents=True, exist_ok=False)
                except FileExistsError:
                    # Different budgets may run in independent processes. A single
                    # owner writes each freeze. Never overwrite another batch.
                    if len(args.frames) == 1:
                        raise
                    print(f'Skipping existing {folder}. Use --evaluate-only to verify a completed batch.', flush=True)
                    continue
                jobs = [(args.archive, args.output, n, seed, args.stage) for seed in SEEDS]
                freeze = dict(zip(SEEDS, pool.map(predict, jobs), strict=True))
                (folder/'frozen.json').write_text(json.dumps(freeze, indent=2))
            evaluate(args.output, n, args.stage)


if __name__ == '__main__':
    main()
