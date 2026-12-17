"""Export camera lengths, magnifications and exposure totals from public replays only."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
LENSES = ("objective_lens", "diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")


def magnification(cells):
    sample, detector = np.asarray(cells, float)
    if len(sample) < 3 or np.linalg.matrix_rank(sample - sample.mean(axis=0)) < 2:
        raise ValueError("Need a 2D lattice of matched cells")
    return float(np.sqrt(np.var(detector, axis=0).sum() / np.var(sample, axis=0).sum()))


def export(name, rows):
    with (OUT/name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def events(folder):
    log, = (folder/"submission.replay").glob("*/events.jsonl")
    return log, [json.loads(line) for line in log.open()]


def exposures():
    output = []
    with (OUT/"holdout.csv").open() as src:
        for record in csv.DictReader(src):
            level, seed = record["level"], record["seed"]
            base = "revision/holdout" if level == "L3" else "holdout-865-876"
            folder = ROOT/"runs"/base/"cases"/level/seed
            assert hashlib.sha256((folder/"submission.json").read_bytes()).hexdigest() == record["submission_sha256"]
            log, rows = events(folder)
            times = [r["metadata"]["exposure_s"] for r in rows if r["event"] == "frame"]
            assert len(times) == int(record["images"]) and min(times) > 0
            output.append(dict(level=level, seed=seed, frames=len(times), exposure_s=round(sum(times), 9),
                               events_sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
    export("exposure.csv", output)


def calibration():
    from pipeline.v2 import level3
    from emtwin.RaySim import wavelength
    profile = level3.PROFILE
    wave = wavelength(1000 * profile.ht_kv)
    diffraction, images = [], []
    for seed in (801, 805):
        folder = ROOT/"runs/revision/dev/cases/L3"/str(seed)
        log, rows = events(folder)
        frames = {r["frame_id"]:r for r in rows if r["event"] == "frame"}
        prior = next(r for r in rows if r.get("stage") == "stage1_fit")
        accepted = next(r["rows"] for r in rows if r.get("stage") == "final_after_pruning")
        spots = [r for r in accepted if r.get("bragg")]
        assert len(prior["rows"]) == 86 and all(not r.get("bragg") for r in prior["rows"])
        assert all(prior["sequence"] < frames[r["frame_id"]]["sequence"] for r in spots)
        # Read parameter names only. The optical vector is frozen before inserting the specimen.
        keys = profile.parameter_keys(json.loads((folder/"submission.json").read_text())["estimates"])
        after = next(r for r in rows if r.get("stage") == "stage15_fit")
        # Sensitivity of the pre-Au prediction to the two axial projector coordinates.
        # The second vector uses the fitted z positions after including diffraction.
        # This is an in-sample diagnostic and never contributes to the scale bar.
        before = np.array(prior["anchor"])
        z_only = before.copy()
        for lens in ("projector_lens_1", "projector_lens_2"):
            i = keys.index((lens, "z_mm"))
            z_only[i] = after["anchor"][i]
        arms, z_arms = level3.bragg_smooth_from_spec(
            keys, np.vstack([before, z_only]), [r["setting"] for r in spots])
        def description(r):
            f = frames[r["frame_id"]]
            assert hashlib.sha256((log.parent/f["file"]).read_bytes()).hexdigest() == f["sha256"]
            return dict(seed=seed, frame=int(r["frame_id"].split("_")[1]),
                        **{k:r["setting"]["lens"][k] for k in LENSES},
                        pixel_m=f["metadata"]["pixel_size_m"], sha256=f["sha256"])
        for r, arm, z_arm in zip(spots, arms, z_arms, strict=True):
            radius = r["bragg"]["length_m"]
            diffraction.append(dict(**description(r), radius_m=radius, pre_Au_radius_m=abs(arm),
                                    azimuth_rad=r["bragg"]["angle_mod_quarter"],
                                    wavelength_m=wave, d_m=profile.crystal_d_m,
                                    effective_length_m=radius * profile.crystal_d_m / wave,
                                    pre_Au_length_m=abs(arm) * profile.crystal_d_m / wave,
                                    delta_length_pct=100 * (radius / abs(arm) - 1),
                                    projector_z_only_length_m=abs(z_arm) * profile.crystal_d_m / wave,
                                    pre_Au_px_per_inv_nm=abs(arm)/r["px"] * profile.crystal_d_m*1e9))
        for r in accepted:
            if r.get("cells") and r["kind"] == "grat_und":
                mag = magnification(r["cells"])
                images.append(dict(**description(r), cells=len(r["cells"][0]), magnification=mag,
                                   sample_nm_per_px=1e9*r["px"]/mag))
    export("camera_lengths.csv", diffraction)
    export("magnification.csv", images)


if __name__ == "__main__":
    calibration()
    exposures()
