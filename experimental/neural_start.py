"""Experimental L3 initialization from public stage-1 blank frames only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROUND1B_ORIGINAL_SHA256 = "7146b8dd12f9180d564532e77fbaa46118356046890ed0912766f8ef863e64f4"
ROUND1B_SHA256 = "672c4d61c44082665a242179ba62a84fc4b5203ab920447cc99be44dd7202bec"
LENSES = {"c3_lens", "mini_condenser", "objective_lens", "diffraction_lens",
          "intermediate_lens", "projector_lens_1", "projector_lens_2"}


def checkpoint_path(path):
    path = Path(path).expanduser().resolve(strict=True)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != ROUND1B_SHA256:
        raise ValueError("Expected the pinned Neural Eyes Round-1b checkpoint")
    return path


def capture(frames, setting, snap, exposure):
    from em_agent.contracts import extract_patches_deterministic
    px = float(snap["pixel_size_m"])
    features = extract_patches_deterministic(np.asarray(snap["image"], float), pixel_size_m=px)
    meta = [setting, exposure, px, snap.get("beam_current_A"), float(snap["electrons"])]
    frames.append((json.dumps(meta, allow_nan=False), *features))


def merge_start(spec, base, mean):
    from em_agent.contracts import PARAM_NAMES, CENTRE_52, PRIOR_SIGMA_52
    if tuple(f"{s[0]}.{s[1]}" for s in spec) != PARAM_NAMES:
        raise ValueError("Unexpected L3 parameter order")
    for idx, ref in ((2, CENTRE_52), (3, PRIOR_SIGMA_52)):
        if not np.allclose([s[idx] for s in spec], ref, rtol=1e-7, atol=1e-10):
            raise ValueError("Incompatible L3 parameter scaling")
    if mean.shape != (len(spec),) or not np.isfinite(mean).all():
        raise ValueError("Invalid Neural Eyes posterior mean")
    proposal = base.copy()
    for j, (name, key, _, _, lo, hi, _) in enumerate(spec):
        if name in LENSES and key in ("gain", "half_width_mm", "z_mm"):
            proposal[j] = np.clip(mean[j], lo, hi)
    return proposal


def propose(frames, spec, base, checkpoint):
    if not frames:
        raise ValueError("No stage-1 frames for Neural Eyes")
    with tempfile.TemporaryDirectory() as work:
        data = Path(work) / "frames.npz"
        output = Path(work) / "mean.npy"
        np.savez(data, *[np.asarray(items) for items in zip(*frames)])
        subprocess.run([os.environ.get("EM_NEURAL_PYTHON", sys.executable),
                        "-m", "experimental.neural_start", str(checkpoint), str(data), str(output)],
                       cwd=Path(__file__).resolve().parents[1], check=True)
        return merge_start(spec, base, np.load(output, allow_pickle=False))


def infer(checkpoint, data, output):
    from em_agent.contracts import Action, ObservationFrame, ObservationLog, LENSES_ALL
    from em_agent.tools.neural_eyes import NeuralEyes
    log = ObservationLog.for_level("L3")
    with np.load(data, allow_pickle=False) as arrays:
        for i, (meta, image, patches, patch_meta) in enumerate(zip(
                *(arrays[f"arr_{j}"] for j in range(4)), strict=True)):
            st, exposure, px, current, electrons = json.loads(meta)
            action = Action(st["lens"], st["deflector"], False, exposure, 4,
                            approach_down=tuple(st["down"]))
            dirs = np.array([-1 if n in st["down"] or not st["lens"][n] else 1
                             for n in LENSES_ALL], dtype=np.int8)
            log.frames.append(ObservationFrame(str(i), action, dirs, current, electrons,
                                               px, image, patches, patch_meta))
    model = NeuralEyes(checkpoint_path(checkpoint), "cpu")
    belief = model.infer(log, n_samples=128, n_steps=32, reweight_oracle_prior=False, seed=42)
    print("Neural Eyes inference", belief.metadata, flush=True)
    np.save(output, belief.z_mean)


if __name__ == "__main__":
    infer(*sys.argv[1:])
