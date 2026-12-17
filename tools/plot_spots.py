"""Reproduce the L3 development diagnostic from the bundled numerical series.

    python tools/plot_spots.py                     # Matplotlib, NumPy, optional Lato
    python tools/plot_spots.py --extract runs/dev84  # rebuild the series, then render separately

Run python tools/one_pager.py to rebuild the one-page summary and two-page report.

Only extraction requires the solver environment and local development archive.
It checks recorded frames against the acquisition log, runs the forward model
at the frozen estimate and joins previously scored errors for the lower panel.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
DATA = OUT / "spot_data.json"
TITLE = "Spot fit and parameter errors"
LENSES = {
    "mini_condenser": "Mini",
    "objective_lens": "Obj",
    "diffraction_lens": "Diff",
    "intermediate_lens": "Int",
    "projector_lens_1": "P1",
    "projector_lens_2": "P2",
}
ELEMENTS = {
    "c1_lens": "Condenser 1", "c2_lens": "Condenser 2", "c3_lens": "Condenser 3",
    "mini_condenser": "Mini-condenser", "objective_lens": "Objective",
    "diffraction_lens": "Diffraction", "intermediate_lens": "Intermediate",
    "projector_lens_1": "Projector 1", "projector_lens_2": "Projector 2",
    "gun_deflector": "Gun deflector", "beam_deflector_upper": "Upper beam deflector",
    "beam_deflector_lower": "Lower beam deflector", "image_deflector_upper": "Upper image deflector",
    "image_deflector_lower": "Lower image deflector", "c2_aperture": "C2 aperture",
}
COLUMNS = {"z_mm": "Axial position", "gain": "Gain", "half_width_mm": "Half-width",
           "hysteresis": "Hysteresis", "rotation_deg": "Rotation"}


def extract(archive: Path):
    sys.path.insert(0, str(ROOT))
    from pipeline.v2.level3 import spot_moments_smooth_from_spec
    from pipeline.column_fit import moment

    case = archive / "cases/L3/805"
    run = json.loads((case / "submission.run.json").read_text())
    config = run["configuration"]
    raw = (case / "submission.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (digest != run["submission_sha256"] or config["z_scale"] != 1
            or config["l3_neural_checkpoint"] or int(config["seed"]) != 805):
        raise ValueError("Expected the frozen physics-only baseline at scale 1.0")
    submission = json.loads(raw)
    with (archive / "scores.csv").open() as stream:
        scores = [r for r in csv.DictReader(stream) if r["level"] == "L3"]
    if min(scores, key=lambda row: float(row["total"]))["seed"] != "805":
        raise ValueError("Seed 805 must be the lowest scoring development case")
    (log,) = (case / "submission.replay").glob("*/events.jsonl")
    events = [json.loads(line) for line in log.read_text().splitlines()]
    frames = {e["frame_id"]: e for e in events if e["event"] == "frame"}
    (fit,) = [e for e in events if e.get("stage") == "final_after_pruning"]
    rows = {r["frame_id"]: r for r in fit["rows"] if r["kind"] == "s1_tilted"}
    shots, settings, half = [], [], []
    for lens in LENSES:
        for drive in (0.45, 0.80):
            name = f"frame_{58 + len(shots):06d}"
            r, frame = rows[name], frames[name]
            active = {k: v for k, v in r["setting"]["lens"].items() if v}
            if active != {"c1_lens": 1, "c2_lens": 1, lens: drive} or r["rejections"]:
                raise ValueError(f"Unexpected lens sweep at {name}")
            path = log.parent / frame["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != frame["sha256"]:
                raise ValueError(f"Frame checksum failed for {name}")
            px = frame["metadata"]["pixel_size_m"]
            with np.load(path) as captured:
                measured = moment(captured["image"], px)
            np.testing.assert_allclose(measured[:2], r["blank"][:2], rtol=0, atol=1e-12)
            shots.append(dict(frame=name, sha256=frame["sha256"], lens=lens, excitation=drive,
                              measured_xy_m=list(measured[:2]), pixel_m=px))
            settings.append(r["setting"])
            half.append(r["half"])

    estimates = submission["estimates"]
    spec = [(el, k) for el, params in estimates.items() for k in params]
    x = np.array([estimates[el][k][0] for el, k in spec])
    pred = spot_moments_smooth_from_spec(spec, x, settings, px=[s["pixel_m"] for s in shots], half=half)[0]
    for shot, xy in zip(shots, pred):
        shot["predicted_xy_m"] = xy[:2].tolist()

    with (archive / "parameter_errors.csv").open() as stream:
        errors = {
            r["parameter"]: dict(error_prior=float(r["error_prior"]), covered=bool(int(r["covered"])),
                                 identifiability=submission["identifiability"][r["parameter"]])
            for r in csv.DictReader(stream) if r["level"] == "L3" and r["seed"] == "805"
        }
    if len(errors) != 52 or set(errors) != set(submission["identifiability"]):
        raise ValueError("Incomplete scored parameters")
    data = dict(level="L3", seed=805, z_scale=1.0, l3_cases=len(scores), submission_sha256=digest,
                shots=shots, parameters=errors)
    DATA.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def render(data):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.font_manager import fontManager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Lato", "DejaVu Sans"],
                         "pdf.fonttype": 42, "axes.unicode_minus": True})
    # DejaVu Sans has wider bold glyphs. Keep both heading columns separate.
    heading_scale = 1 if any(font.name == "Lato" for font in fontManager.ttflist) else .90
    navy, text, muted, line = "#0A1422", "#132D44", "#425D73", "#CBD9E3"
    teal, rust, aqua = "#067677", "#B24B1D", "#64DFD7"
    codes = {"well": (teal, "o"), "coarse": ("#BC5A12", "D"), "not": ("#723D95", "s")}
    w, h = 595.2, 841.92
    fig = Figure(figsize=(w / 72, h / 72), facecolor="#F4F8FA")

    def label(x, y, s, size=10, color=text, bold=False, align="left"):
        size = size * heading_scale if size >= 15 else size
        fig.text(x / w, 1 - y / h, s, fontsize=size, color=color, ha=align, va="center",
                 fontweight="bold" if bold else "normal")

    def box(x, y, width, height, color):
        fig.add_artist(Rectangle((x / w, 1 - (y + height) / h), width / w, height / h,
                                 transform=fig.transFigure, fc=color, ec="none", zorder=-1))

    def marker(x, y, shape, color, size=4.5, fill=True):
        fig.add_artist(Line2D([x / w], [1 - y / h], transform=fig.transFigure, ls="",
                              marker=shape, ms=size, mec=color, mew=1, mfc=color if fill else "white"))

    # Two frames per lens at fixed excitation levels. Lines only join related shots.
    shots, params = data["shots"], data["parameters"]
    pixels = np.array([s["pixel_m"] for s in shots])
    obs = np.array([s["measured_xy_m"] for s in shots])
    pred = np.array([s["predicted_xy_m"] for s in shots])
    residual = (pred - obs) / pixels[:, None]
    rms = np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))
    covered = sum(p["covered"] for p in params.values())
    downstream = [params[lens + ".z_mm"] for lens in list(LENSES)[2:]]
    axial = [-p["error_prior"] for p in downstream]
    if min(axial) <= 0 or any(p["identifiability"] != "well" for p in downstream):
        raise ValueError("Check the downstream interpretation against these data")
    np.testing.assert_allclose(pixels, pixels[0])
    box(0, 0, w, 87, navy)
    label(33, 25, "MICROSCOPY  /  2.4     +     TEM", 11.5, aqua, True)
    label(33, 57, TITLE, 23, "white", True)
    label(562, 26, f'{data["level"]}    /    SEED {data["seed"]}', 11, aqua, True, "right")
    label(562, 48, "Development baseline", 10.5, "white", True, "right")
    label(562, 63, f'Physics only    ·    σ scale ×{data["z_scale"]:.1f}', 10, "white", False, "right")

    label(33, 110, "A", 15, teal, True)
    label(54, 110, "Camera spot centres", 15, text, True)
    marker(294, 110, "o", text, 5, False)
    label(302, 110, "Measured", 9.5)
    marker(365, 110, "_", text, 12)
    marker(365, 110, ".", text, 3)
    label(376, 110, "Predicted", 9.5)
    for x, name, color in [(450, "x axis", teal), (514, "y axis", rust)]:
        box(x, 108.5, 11, 3, color)
        label(x + 15, 110, name, 9.5, color, True)

    for index, (left, title) in enumerate([(59, "Position (mm)"), (339, "Predicted − measured (binned pixels)")]):
        label(left, 137, title, 10.5, text, True)
        ax = fig.add_axes([left / w, 1 - 278 / h, 223 / w, 127 / h], facecolor="white")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlim(-0.5, 5.5)
        ax.set_xticks(range(6), list(LENSES.values()))
        ax.set_yticks([-10, -5, 0, 5] if not index else [-0.4, -0.2, 0, 0.2, 0.4])
        ax.set_ylim((-11, 5) if not index else (-0.5, 0.5))
        ax.tick_params(length=0, pad=5, labelsize=9, colors=muted)
        for i in [1, 3, 5]:
            ax.axvspan(i - 0.5, i + 0.5, color="#EAF1F5", lw=0)
        ax.grid(axis="y", color=line, lw=.5)
        ax.axhline(0, color="#8EA6B5", lw=.9)
        for i in range(6):
            pair = slice(2 * i, 2 * i + 2)
            loc = [i - 0.21, i + 0.21]
            for j, color in enumerate([teal, rust]):
                y = residual[pair, j] if index else pred[pair, j] * 1000
                ax.plot(loc, y, ".-", lw=1.35, ms=6 if index else 3.5, color=color, zorder=4)
                if not index:
                    ax.plot(loc, obs[pair, j] * 1000, "o", ms=6.6, mfc="white", mec=color, mew=1.2, zorder=3)
    label(33, 311, "Each pair shows one lens at 0.45 and 0.80 excitation, with C1 and C2 fixed at 1.00. The model uses", 10)
    label(33, 325, f"the submitted estimates. These 12 frames were used in the fit. The RMS distance is {rms:.2f} binned pixels", 10)
    label(33, 339, f"({pixels[0] * 1e6:.0f} µm per pixel). The largest single-axis residual is {abs(residual).max():.2f} pixels.", 10)

    box(33, 355, 529, .8, line)
    label(33, 376, "B", 15, teal, True)
    label(54, 376, "Errors in prior standard deviations", 15, text, True)
    label(33, 399, "Estimate minus reference, divided by the prior σ", 10)
    label(33, 415, "Each column uses the same scale from −1.1 to +1.1.", 9.5, muted)
    label(347, 377, "Submitted identifiability", 10.5, text, True)
    for x, (color, shape), name in zip(
            (350, 412, 479), codes.values(), ("Well", "Coarse", "Not identified")):
        marker(x, 399, shape, color, 4)
        label(x + 7, 399, name, 9.5, color, True)

    # Common small-multiple axes, with signed numerical labels beside each segment.
    y0, row_h, width = 453, 16.3, 81
    for i, element in enumerate(ELEMENTS):
        y = y0 + row_h * i
        if not i % 2:
            box(33, y - row_h / 2, 529, row_h, "white")
        if i in (9, 14):
            box(33, y - row_h / 2, 529, .7, line)
        label(38, y, ELEMENTS[element], 9.4)
    drawn = set()
    for col, (key, title) in enumerate(COLUMNS.items()):
        origin = 157 + col * width
        centre = origin + 23
        label(origin + width / 2, y0 - 20, title, 9.4, text, True, "center")
        for i, element in enumerate(ELEMENTS):
            y = y0 + row_h * i
            field = "gain_mT_per_unit" if key == "gain" and "deflector" in element else key
            name = f"{element}.{field}"
            if name not in params:
                continue
            drawn.add(name)
            item = params[name]
            value = item["error_prior"]
            color, shape = codes[item["identifiability"]]
            dx = value * 18
            box(centre - .35, y - row_h / 2, .7, row_h, "#AFC3CF")
            box(centre + min(0, dx), y - .85, abs(dx), 1.7, color)
            marker(centre + dx, y, shape, color, 3.5)
            number = f"{value:+.2f}".replace("-", "−") if abs(value) >= .005 else "0.00"
            label(origin + 73, y, number, 9.4, color, abs(value) > .70, "right")
    if drawn != params.keys():
        raise ValueError(f"Unplotted parameters: {params.keys() - drawn}")

    box(33, 705, 529, 79, "#DFEFF0")
    label(44, 722, f"{covered} of {len(params)} reference values fall within the reported ±2σ intervals", 12, teal, True)
    label(44, 742, "Small spot residuals coexist with substantial errors in axial position. The fit places the diffraction,", 10)
    label(44, 756, f"intermediate and both projector lenses {min(axial):.2f} to {max(axial):.2f} prior σ below their reference positions,", 10)
    label(44, 770, "although it labels all four positions as well identified.", 10)
    label(33, 803, f'This case had the lowest total score among {data["l3_cases"]} L3 development seeds.', 9.5, muted)
    label(33, 818, "Physics only    /    Development archive    /    Frames 58–69    /    Original uncertainties", 8.7, muted)
    label(562, 818, "Supplement   1 / 1", 8.7, muted, True, "right")
    fig.savefig(OUT / "spot_fit.pdf", metadata={"Title": TITLE, "CreationDate": None})
    fig.savefig(OUT / "spot_fit.png", dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extract", type=Path, help="rebuild plot data from a local dev84 archive")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.extract:
        extract(args.extract)
    else:
        render(json.loads(DATA.read_text()))


if __name__ == "__main__":
    main()
