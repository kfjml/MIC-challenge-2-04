"""Evaluate saved public stage-one frames before looking up practice scores."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from em_agent.contracts import CENTRE_52, PARAM_NAMES, PRIOR_SIGMA_52
from experimental.neural_start import capture, infer, LENSES


def predict(case, count):
    frames = []
    for row in json.loads((case / 'frames.json').read_text())[:count]:
        key = row['frame_id']
        meta = row['metadata']
        with np.load(case / (key + '.npz')) as file:
            capture(frames, row['setting'], dict(meta, image=file['image']), meta['exposure_s'])
    if len(frames) != count:
        raise ValueError('Insufficient blank frames')
    with tempfile.TemporaryDirectory() as work:
        data = Path(work) / 'frames.npz'
        output = Path(work) / 'mean.npy'
        np.savez(data, *map(np.asarray, zip(*frames)))
        infer('round1b.pt', data, output)
        return np.load(output)


if __name__ == '__main__':
    selected = [i for i, name in enumerate(PARAM_NAMES)
                if name.split('.')[0] in LENSES and name.split('.')[1] in ('gain','half_width_mm','z_mm')]
    if len(selected) != 3 * len(LENSES):
        raise ValueError("Missing selected lens parameters in the checkpoint schema")
    for folder in sys.argv[1:]:
        case = Path(folder)
        estimate = CENTRE_52 + PRIOR_SIGMA_52 * predict(case, 32)
        truth = json.loads((case / 'reference.json').read_text())
        target = np.array([truth[name] for name in PARAM_NAMES])
        errors = np.abs((np.stack([CENTRE_52, estimate]) - target) / PRIOR_SIGMA_52)
        print('MAE', case.name, *errors[:, selected].mean(axis=1), flush=True)
