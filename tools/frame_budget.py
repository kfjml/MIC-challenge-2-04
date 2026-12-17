"""Paired, acquisition-capped L3 replays on development cases 801–828.

The first 20 exposures are current probes. Every additional exposure is a
specimen-out image. Both fits see the same prefix including the current data.
The neural proposal reads only the blank subset. No later fit, acquisition or
truth is used to choose a start. The public log contains one row per setting.
Run as python -m tools.frame_budget predict, then ... evaluate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np

from pipeline.v2 import L3_Z_SCALE
from pipeline.v2 import level3 as l3
from pipeline.v2.posterior_summary import submission_posterior
from pipeline.v2.validation import validate_submission
from experimental.neural_start import checkpoint_path, merge_start

SEEDS = tuple(range(801, 829))
BUDGETS = (32, 52, 64, 84)
ROOT = Path(__file__).resolve().parents[1]


def prefix(archive, seed, limit):
    """Read only the first-stage observation records, never their fitted anchors."""
    if seed not in SEEDS or not 21 <= limit <= 86:
        raise ValueError("Restricted to L3 development prefixes of 21 to 86 exposures")
    log, = (archive / str(seed) / 'submission.replay').glob('*/events.jsonl')
    frames = {}
    search = None
    with log.open() as stream:
        for event in map(json.loads, stream):
            if event['event'] == 'frame' and len(frames) < limit:
                frames[event['frame_id']] = event
            if event.get('stage') == 'stage0_search':
                search = event['search']
            if event.get('stage') == 'stage1_fit':
                rows = event['rows'][:limit]
                break
        else:
            raise ValueError("Missing first-stage data")
    expected = [f'frame_{i:06}' for i in range(limit)]
    if not search or not search['current_gate_passed'] or list(frames) != expected or [
            r['frame_id'] for r in rows] != expected:
        raise ValueError("Missing or reordered public acquisitions")
    if any(not r['kind'].startswith('s0_') for r in rows[:20]) or any(
            not r['kind'].startswith('s1_') for r in rows[20:]):
        raise ValueError("Unexpected current/blank boundary")
    z0 = np.zeros(52)
    z0[search['upstream_columns']] = search['selected']['z_sub']
    for row in rows[20:]:
        if row['blank'] is not None:
            row['blank'] = np.asarray(row['blank'], float)
    return rows, z0, frames, log.parent


@lru_cache(maxsize=1)
def model():
    from em_agent.tools.neural_eyes import NeuralEyes
    return NeuralEyes(checkpoint_path(ROOT / 'round1b.pt'), 'cpu')


def neural_inputs(rows, frames, folder):
    from em_agent.contracts import (Action, LENSES_ALL, ObservationFrame, ObservationLog,
                                    extract_patches_deterministic)
    log = ObservationLog.for_level('L3')
    for row in rows:
        rec = frames[row['frame_id']]
        path = folder / (row['frame_id'] + '.npz')
        if rec['file'] != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != rec['sha256']:
            raise ValueError(f"Image checksum failed for {path.name}")
        st, m = row['setting'], rec['metadata']
        if m['binning'] != (16 if row['kind'].startswith('s0_') else 4):
            raise ValueError("Unexpected binning")
        with np.load(path, allow_pickle=False) as data:
            features = extract_patches_deterministic(data['image'].astype(float), pixel_size_m=m['pixel_size_m'])
        action = Action(st['lens'], st['deflector'], False, m['exposure_s'], m['binning'], approach_down=tuple(st['down']))
        dirs = np.array([-1 if n in st['down'] or not st['lens'][n] else 1 for n in LENSES_ALL], dtype=np.int8)
        log.frames.append(ObservationFrame(row['frame_id'], action, dirs, m['beam_current_A'],
                                           m['electrons'], m['pixel_size_m'], *features))
    return log


def format_fit(spec, fit, seed, n):
    post = submission_posterior(spec, fit, z_scale=L3_Z_SCALE)
    return dict(team='budget', level='L3', seed=seed, acquisitions=n, estimates=post['estimates'],
                identifiability=post['identifiability'])


def predict(job):
    archive, output, seed, budgets = job
    start = monotonic()
    rows, z0, frames, folder = prefix(archive, seed, max(budgets))
    oracle = l3.ColumnOracle('L3', seed)
    spec = l3.l3_param_spec(oracle)
    hidden = oracle.hidden_parameters()
    s0 = rows[:20]
    _, pairs = l3.stage0_current_settings()
    currents = [(s0[i], s0[j], lens) for i, j, lens in pairs
                if s0[i]['beam_current_A'] is not None and s0[j]['beam_current_A'] is not None]
    noise = l3.NoiseConfigL3()
    log = neural_inputs(rows[20:], frames, folder)
    results = []
    for n in budgets:
        blanks = rows[20:n]
        context = log.slice_prefix(n-20)
        if len(context.frames) != n-20:
            raise ValueError("Wrong network input length")
        prior = l3._causal_stage1_init(spec, s0, blanks, currents, z0, noise)
        belief = model().infer(context, n_samples=128, n_steps=32, reweight_oracle_prior=False, seed=42)
        alternative = merge_start(spec, prior, belief.z_mean)
        estimates, costs = {}, {}
        for arm, init in [('physics', prior), ('network_start', alternative)]:
            fit = l3.fit_joint_l3(spec, s0+blanks, curr_pairs=currents, z_init=init, noise=noise,
                                 robust=False, max_nfev=40, multistart_obj=False, multistart_p1=False,
                                 hyst_prior_reg=.1)
            sub = format_fit(spec, fit, seed, n)
            validate_submission(sub, hidden, level='L3', seed=seed)
            estimates[arm] = sub
            costs[arm] = float(fit['fit'].cost)
        selected = 'network_start' if costs['network_start'] < costs['physics'] else 'physics'
        results.append(dict(seed=seed, frames=n, costs=costs, selected=selected, submissions=estimates))
        print(f'{seed} {n} frames, {selected} selected, {monotonic()-start:.1f}s elapsed', flush=True)
    raw = json.dumps(results, allow_nan=False)
    (output / f'{seed}.json').write_text(raw)
    return hashlib.sha256(raw.encode()).hexdigest()


def evaluate(output):
    from tem_twin3.column_oracle.score import score
    plan = json.loads((output / 'frozen.json').read_text())
    rows = []
    for seed in SEEDS:
        raw = (output / f'{seed}.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != plan['sha256'][str(seed)]:
            raise ValueError('Frozen prediction changed')
        oracle = l3.ColumnOracle('L3', seed)
        cases = json.loads(raw)
        if [c['frames'] for c in cases] != plan['budgets']:
            raise ValueError('Incorrect budgets')
        for c in cases:
            row = dict(seed=seed, frames=c['frames'], blanks=c['frames']-20, selected=c['selected'])
            for arm, sub in c['submissions'].items():
                validate_submission(sub, oracle.hidden_parameters(), level='L3', seed=seed)
                r = score(sub, oracle.truth(), oracle.nominal())
                row[arm] = r['total']
                row[arm+'_coverage'] = np.mean([abs(v['error']) <= 2*sub['estimates'][name][key][1]
                                               for v in r['rows'] for name,key in [v['parameter'].rsplit('.',1)]])
            row['hybrid'] = row[c['selected']]
            row['hybrid_coverage'] = row[c['selected']+'_coverage']
            rows.append(row)
    with (output / 'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for n in plan['budgets']:
        group = [r for r in rows if r['frames']==n]
        a,b,c = (np.array([r[k] for r in group]) for k in ('physics','network_start','hybrid'))
        draws = np.random.default_rng(42).integers(0,len(group),(20000,len(group)))
        print(n, 'physics',a.mean(),'network start',b.mean(),'hybrid',c.mean(),flush=True)
        for diff in (b-a, c-a):
            print('change',diff.mean(),'CI',np.quantile(diff[draws].mean(1),[.025,.975]),
                  'wins',sum(diff>0),'ties',sum(diff==0),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['predict','evaluate'])
    parser.add_argument('--max-frames', type=int, nargs='+', default=BUDGETS)
    parser.add_argument('--archive',type=Path,default=ROOT/'runs/dev84/cases/L3')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/frame-budget')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.action == 'evaluate':
        evaluate(args.output)
        return
    budgets = sorted(set(args.max_frames))
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.archive, args.output, seed, budgets) for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        hashes = dict(zip(SEEDS, pool.map(predict, jobs), strict=True))
    (args.output/'frozen.json').write_text(json.dumps(dict(budgets=budgets,sha256=hashes),indent=2))


if __name__ == '__main__':
    main()
