"""Draw the two README schematics in the style of tools/report.py.

Run with the plotting environment in figures/requirements.txt:
    python tools/readme_figures.py
Writes figures/overview.png, figures/measurement_map.png, figures/beam_shift_readme.png and
figures/score_frames_readme.png. Uses no simulator output, only packaged figures and results.
The stage-to-parameter map restates the Metrology table in docs/details.md (L3, seed 801).
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / "mpl"))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.font_manager import fontManager

INK, NAVY, STEEL = "#102941", "#091A2C", "#415D72"
TEAL, MINT, RUST = "#006E69", "#65E3D0", "#AF481D"
LINE, PALE, GREEN = "#C7D6DF", "#F0F5F7", "#E1F4F0"
WHITE, GOLD = "#FFFFFF", "#B8860B"
FONT = "Lato" if any(f.name == "Lato" for f in fontManager.ttflist) else "DejaVu Sans"
mpl.rcParams.update({"font.family": FONT, "axes.unicode_minus": True})


class Canvas:
    """Drawing in points from the top left, like tools/report.py."""
    def __init__(self, w, h, bg=PALE):
        self.fig = Figure(figsize=(w / 72, h / 72), facecolor=bg)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
        self.ax.axis("off")

    def text(self, x, y, s, size=11, c=INK, bold=False, align="left", va="center"):
        self.ax.text(x, y, s, color=c, fontsize=size, ha=align, va=va,
                     weight="bold" if bold else "normal", zorder=8, linespacing=1.25)

    def box(self, x, y, w, h, face=WHITE, edge=LINE, lw=1.0, round_=True):
        style = "round,pad=0,rounding_size=6" if round_ else "square,pad=0"
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=face, ec=edge, lw=lw, zorder=2))

    def line(self, pts, c=STEEL, lw=1.4, ls="-"):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, c=c, lw=lw, ls=ls, solid_capstyle="round", zorder=3)

    def arrow(self, a, b, c=STEEL, lw=1.6):
        self.ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=c, lw=lw,
                                          shrinkA=0, shrinkB=0, zorder=4))

    def save(self, name):
        path = FIG / name
        self.fig.savefig(path, dpi=200, facecolor=self.fig.get_facecolor())
        print(path.relative_to(ROOT))


def overview():
    """Known controls -> column with hidden parameters -> simulated frames -> fit loop."""
    c = Canvas(900, 430)
    # Column 1: known controls.
    c.text(20, 44, "1  Known controls", 14, TEAL, True)
    c.box(20, 64, 200, 190)
    for i, s in enumerate(["Lens excitations", "Approach direction\n    (from above or below)",
                           "Deflector kicks", "Specimen: none, Au\n    or grating", "Beam current readback"]):
        c.text(32, 88 + 37 * i, "•  " + s, 11)

    # Column 2: the column with hidden parameters.
    x0 = 420
    c.text(250, 44, "2  Column with hidden parameters", 14, TEAL, True)
    c.line([(x0, 70), (x0, 318)], "#859DAD", 1.0, "--")
    lenses = [(84, "Condensers"), (120, "Mini-condenser"), (176, "Objective"),
              (232, "Diffraction, interm."), (266, "Projectors")]
    for y, name in lenses:
        c.ax.add_patch(Ellipse((x0, y), 52, 15, fc="#C4DEE8", ec=INK, lw=1.1, zorder=3))
        c.text(x0 + 36, y, name, 10.5, STEEL)
    for y in (101, 140, 204):
        c.ax.add_patch(Rectangle((x0 - 18, y - 3), 36, 6, fc=RUST, ec="none", zorder=3))
    c.text(x0 + 36, 140, "Deflectors", 10.5, RUST)
    # Specimen plane inside the objective, and the two physical rulers.
    c.ax.add_patch(Rectangle((x0 - 32, 173), 64, 5, fc=GOLD, ec="none", zorder=4))
    for k, (head, body) in enumerate([("Au {200}", "d = 0.2039 nm"), ("Cross grating", "pitch 463 nm")]):
        y = 150 + 58 * k
        c.box(250, y, 100, 48, GREEN, TEAL)
        c.text(300, y + 15, head, 11, TEAL, True, "center")
        c.text(300, y + 34, body, 10, INK, align="center")
        c.arrow((350, y + 24), (x0 - 34, 176), TEAL, 1.2)
    c.text(300, 272, "physical rulers\nat the specimen", 9.5, STEEL, align="center", va="top")
    c.ax.add_patch(Rectangle((x0 - 38, 298), 76, 10, fc=INK, ec="none", zorder=3))
    c.text(x0, 322, "Detector (simulated)", 10.5, INK, True, "center")
    c.box(250, 346, 330, 64, WHITE, RUST, 1.2)
    c.text(415, 364, "Hidden at Level 3: 52 values", 11.5, RUST, True, "center")
    c.text(415, 390, "lens gain, field width, axial position, hysteresis;\n"
                     "deflector gain, rotation, position; C2 aperture", 9.5, STEEL, align="center")
    c.arrow((220, 120), (x0 - 30, 120))

    # Column 3: the fit loop.
    x1 = 620
    c.text(x1, 44, "3  Fit loop", 14, TEAL, True)
    steps = [("Measure", "centroids, radii, Bragg spots,\ngrating pitch, current ratios", INK),
             ("Ray-trace", "the same settings\nin the model column", RUST),
             ("Fit", "bounded least squares\nwith priors", TEAL)]
    for i, (head, body, col) in enumerate(steps):
        y = 64 + 80 * i
        c.box(x1, y, 250, 62)
        c.text(x1 + 14, y + 17, head, 12.5, col, True)
        c.text(x1 + 14, y + 42, body, 10, STEEL)
        if i:
            c.arrow((x1 + 125, y - 18), (x1 + 125, y))
    # Detector frames go to Measure.
    c.line([(x0 + 40, 303), (600, 303), (600, 95)], STEEL, 1.6)
    c.arrow((600, 95), (x1, 95))
    # Fit chooses the next tilt and feeds back to the controls.
    c.line([(x1 + 250, 254), (890, 254), (890, 14), (190, 14), (190, 56)], TEAL, 1.6)
    c.arrow((190, 56), (190, 64), TEAL)
    c.text(880, 26, "choose the next tilt", 10.5, TEAL, True, "right")
    c.box(x1, 300, 250, 110, GREEN, TEAL, 1.2)
    c.text(x1 + 14, 320, "Output", 12.5, TEAL, True)
    c.text(x1 + 14, 360, "estimate ± 1σ for each\nhidden value; flag values\nthe data cannot identify",
           10.5, INK)
    c.arrow((x1 + 125, 286), (x1 + 125, 300), TEAL)
    c.save("overview.png")


# Rows restate the README Metrology table. Columns are the 52 Level 3 parameters grouped by type:
# 9 lenses x (gain, field width, axial position, hysteresis), 5 deflectors x (gain, rotation, axial
# position) and the condenser 2 aperture height.
COLS = [("Lens", "gain"), ("Lens", "field width"), ("Lens", "axial\nposition"), ("Lens", "hysteresis"),
        ("Deflector", "gain"), ("Deflector", "rotation"), ("Deflector", "axial\nposition"),
        ("C2", "aperture\nheight")]
ROWS = [  # stage, frames, specimen, observable, {column index: note}
    ("Current", 20, "out", "current ratios", {0: "C1, C2", 3: "", 7: ""}),
    ("Beam", 66, "out", "spot centroid, radius", {0: "", 1: "", 2: "", 4: "", 5: ""}),
    ("Diffraction", 13, "Au {200}", "Bragg radius, angle", {0: "projection", 1: "projection", 2: "projection"}),
    ("Tilt", 10, "out", "centroid shifts", {6: "+ lens coupling"}),
    ("Imaging", 21, "Au, grating", "focus, grating pitch", {0: "via magnification", 2: "axial geometry"}),
    ("Reversal", 10, "out or grating", "displacement", {3: ""}),
]


def measurement_map():
    c = Canvas(900, 470, WHITE)
    left, top, cw, rh = 300, 122, 72, 46
    c.text(20, 24, "Which measurement constrains which parameter group", 15, INK, True)
    c.text(20, 48, "Level 3, seed 801, 140 frames. Dot: the stage constrains that group. "
               "Small notes give detail.", 10.5, STEEL)
    for j, (group, name) in enumerate(COLS):
        x = left + cw * j + cw / 2
        col = TEAL if group == "Lens" else RUST if group == "Deflector" else INK
        c.text(x, top - 24, f"{group}\n{name}", 10, col, True, "center")
    c.line([(left, top), (left + cw * len(COLS), top)], LINE, 1)
    for i, (stage, frames, spec, obs, marks) in enumerate(ROWS):
        y = top + rh * i + rh / 2
        if i % 2 == 0:
            c.ax.add_patch(Rectangle((20, y - rh / 2), left - 20 + cw * len(COLS), rh, fc=PALE, ec="none", zorder=1))
        c.text(30, y - 8, stage, 12, INK, True)
        c.text(30, y + 10, f"{obs}  ·  specimen {spec}", 9.5, STEEL)
        c.text(left - 14, y, f"{frames}", 12, TEAL, True, "right")
        for j, note in marks.items():
            x = left + cw * j + cw / 2
            c.ax.plot([x], [y - (5 if note else 0)], "o", ms=10, color=TEAL if j < 4 else RUST if j < 7 else INK,
                      zorder=6)
            if note:
                c.text(x, y + 12, note, 9, STEEL, align="center")
    c.text(left - 14, top - 14, "frames", 9.5, STEEL, align="right")
    yb = top + rh * len(ROWS) + 18
    c.text(20, yb, "Physical rulers:  Au {200} fixes the angular scale (camera length).  "
                   "The 463 nm grating fixes the length scale (magnification).", 10.5, INK)
    c.text(20, yb + 22, "Current ratios cancel a common gain.  "
                        "Opposite approach directions separate hysteresis from gain.", 10.5, INK)
    c.save("measurement_map.png")


def beam_shift_tagged():
    """Add a 'simulated' tag to each detector panel of figures/beam_shift.png (made by tools/report.py)."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.open(FIG / "beam_shift.png").convert("RGBA")
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(next(f.fname for f in fontManager.ttflist if f.name == FONT), 26)
    for right in (413, 823, 1232, 1642):           # right edges of the four panels, in pixels
        text = "SIMULATED"
        w = draw.textlength(text, font=font)
        draw.rectangle((right - w - 22, 22, right - 6, 58), fill=(9, 26, 44, 230))
        draw.text((right - w - 14, 26), text, font=font, fill=MINT)
    img.save(FIG / "beam_shift_readme.png")
    print("figures/beam_shift_readme.png")


def score_frames_ci():
    """Mean score with 95% seed-bootstrap intervals, from results/summary.json."""
    import json
    rows = json.loads((ROOT / "results/summary.json").read_text())["diagnostics"]["scores"]
    fig = Figure(figsize=(9, 3.6), facecolor=WHITE)
    ax = fig.add_axes([0.08, 0.16, 0.62, 0.68])
    for method, label, col, mk, dx in (("hybrid8", "Hybrid: network start + physics fit", TEAL, "o", -0.5),
                                       ("random8", "Physics only: design + prior starts", RUST, "s", 0.5)):
        pts = sorted((r["frames"], r["score"], *r["ci95"]) for r in rows if r["method"] == method)
        x = [p[0] + dx for p in pts]
        y = [p[1] for p in pts]
        err = [[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]]
        ax.errorbar(x, y, yerr=err, color=col, marker=mk, ms=7, lw=2, capsize=4)
        ax.text(66, y[-1], label, color=col, fontsize=11, weight="bold", va="center")
    ax.set_xticks([32, 40, 64])
    ax.set_xlim(28, 66)
    ax.set_ylim(0.6, 0.95)
    ax.set_xlabel("Camera frames per column", fontsize=11, color=INK)
    ax.set_ylabel("Mean score", fontsize=11, color=INK)
    ax.grid(axis="y", color=LINE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=STEEL, labelsize=10)
    fig.text(0.08, 0.93, "Short-scan study, Level 3, simulated  ·  28 development seeds  ·  8 starts each  ·  "
             "bars: 95% interval", fontsize=11, color=INK, weight="bold")
    fig.savefig(FIG / "score_frames_readme.png", dpi=200, facecolor=WHITE)
    print("figures/score_frames_readme.png")


if __name__ == "__main__":
    overview()
    measurement_map()
    beam_shift_tagged()
    score_frames_ci()
