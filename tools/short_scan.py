"""Run one short Level 3 diagnostic calibration on a local development twin.

Only the requested number of frames are acquired. The optional replay mode
copies just that prefix of a saved public recording into the new run.
"""
import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

from tools.diagnostic_protocol import BUDGETS, SEEDS, capture, sequence
from tools.diagnostic_data import model, prepare
from tools.diagnostic_fit import ARMS, predict, public_spec, save, select
from tools.start_comparison import raw_network
from pipeline.v2.validation import validate_submission


def replay(folder, seed, count, dest):
    sequence(count)
    src = folder / 'capture' / str(seed)
    manifest = json.loads((src / 'manifest.json').read_text())
    if manifest['level'] != 'L3' or manifest['seed'] != seed or len(manifest['frames']) < count:
        raise ValueError('Recording does not cover this seed and budget')
    target = dest / 'capture' / str(seed)
    target.mkdir(parents=True, exist_ok=False)
    subset = manifest['frames'][:count]
    for i, record in enumerate(subset):
        name = f'{i:02}.npz'
        if record['file'] != name:
            raise ValueError('Invalid frame index')
        shutil.copyfile(src / name, target / name)
    # The feature extractor checks the command, file and pixel hashes before use.
    save(target / 'manifest.json', dict(level='L3',seed=seed,frames=subset,
                                       replay=True, wall_s=sum(r['seconds'] for r in subset)))


def run(seed, count, method, folder, recording=None):
    if seed not in SEEDS or count not in BUDGETS or method not in (*ARMS, 'network'):
        raise ValueError('Unknown development case')
    folder.mkdir(parents=True, exist_ok=False)
    if recording is None:
        capture(seed, folder, count)
    else:
        replay(recording, seed, count, folder)
    # Prepare the same observation bundle for every arm as in the paired study.
    # Physics-only fits use no network values. The shared proposal is retained
    # to make it possible to run other arms later on exactly these observations.
    prepare(seed, model(), folder, budgets=(count,))
    if method == 'network':
        result = json.loads((folder/'round1b_initial'/str(seed)/f'{count}.json').read_text())
    else:
        predict((seed, count, (method,), folder))
        record = json.loads((folder/'predictions'/str(seed)/f'{count}.json').read_text())
        result = select(record['fits'], *ARMS[method])
        if result is None:
            raise RuntimeError('No valid candidate. Inspect the fit log in the output directory.')
    spec = public_spec()
    schema = {}
    for element, key, *_ in spec:
        schema.setdefault(element, []).append(key)
    belief = SimpleNamespace(z_mean=result['mean'], z_sd=result['sd'])
    sub = raw_network(spec, belief, seed, count)
    validate_submission(sub, schema, level='L3', seed=seed)
    save(folder/'submission.json', sub)
    print(f'{method}, {count} frames, {len(sub["identifiability"])} parameters, {folder / "submission.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', choices=SEEDS, type=int, required=True)
    parser.add_argument('--frames', choices=BUDGETS, type=int, required=True)
    parser.add_argument('--method', choices=(*ARMS,'network'), default='hybrid1')
    parser.add_argument('--out', type=Path, required=True, help='new directory for observations and predictions')
    parser.add_argument('--replay', type=Path, help='optional directory containing capture/<seed>')
    args = parser.parse_args()
    run(args.seed, args.frames, args.method, args.out, args.replay)
