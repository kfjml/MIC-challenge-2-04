# Perturb · Ray-trace · Invert: calibrating a simulated 300 kV TEM column

We recover up to 52 hidden lens and deflector parameters of a simulated transmission electron microscope (TEM), each with an uncertainty. We change known controls, measure the beam on the detector and fit a ray-traced model of the column to those measurements.

[Two-page report (PDF)](MIC-challenge-2-04_Report.pdf) · [Video, about 2 min (MP4)](MIC-challenge-2-04_Video.mp4) ([captions](MIC-challenge-2-04_Video.srt)) · [Test it yourself](#test-it-yourself) · [Limits](#limits) · [Technical details](docs/details.md)

Challenge 2.04, Machine Learning for Microscopy Hackathon 3. Everything below comes from the challenge's digital twin, a simulator of a Titan-type 300 kV column. Nothing has been tested on a real microscope.

## The problem

A TEM's lenses and deflectors never match their design exactly. Each lens has a true strength (gain), a field width and an axial position. Its field also depends on whether the current reached the setting from above or below. This memory effect is called **hysteresis**. The twin models it simply: one small fractional field offset whose sign depends only on the last approach direction. If these values are unknown, alignments are off, the camera length and magnification calibrations are wrong, and beam shifts land in the wrong place.

The challenge hides these values in a simulated column. A solver may send commands, read the beam current and record detector images. Each detector image is one **frame**. The solver must return an estimate and a standard deviation for every hidden value. There are three **levels**:

- **Level 1:** projection system, 18 hidden values.
- **Level 2:** adds objective, C3 lens, mini-condenser and beam deflectors, 33 values.
- **Level 3:** adds C1, C2, the C2 aperture height, the gun deflector and lens hysteresis, 52 values.

<img src="figures/Titan-3217.png" width="420" alt="Rendered cross-section of the simulated Titan 3217 column with axial positions down to 1610 mm: Schottky source, gun lens, accelerator, gun deflector, condensers C1 to C3 with the 70 µm C2 aperture, beam deflectors, mini-condenser, objective lens with specimen near 900 mm, image deflectors, diffraction, intermediate and projector lenses P1 and P2, and the 4096 by 4096 pixel camera at 1610 mm.">

*The simulated column. Level 1 covers the lenses and deflectors below the objective. Level 3 covers C1 down to the last projector, plus the gun deflector and the C2 aperture. The gun lens and accelerator are never hidden. This is a rendering, not a photograph.*

Each **seed** is an integer that selects one random column, so one seed gives one fixed set of hidden values. The **prior** is the design value plus the expected spread, given to every solver before it measures anything.

The core difficulty is that the parameters are not independent. A stronger lens and a lens moved along the axis can shift the beam on the detector by nearly the same amount. One image cannot tell them apart. The solver must choose measurements that respond differently to each cause, and it must report a wide interval when the data cannot separate two causes.

## How it works

![Schematic. Known controls (lens excitations, approach direction, deflector excitations, specimen choice, beam current) go into a column with hidden lens and deflector parameters. Gold {200} diffraction and a 463 nm cross grating sit at the specimen plane as physical rulers. Simulated detector frames go to a fit loop: measure, ray-trace the same settings, fit with bounded least squares and priors, then choose the next tilt. The output is an estimate and a standard deviation for each hidden value.](figures/overview.png)

*Known commands go in and simulated detector frames come out. The fit compares each frame with a ray trace of the same settings. Two physical rulers at the specimen fix the absolute scales.*

1. **Normalize the beam current.** Ramp condensers C1 and C2 from both directions and take ratios of the beam current. Ratios cancel a common gain. This constrains the condenser strengths, the C2 aperture height and part of the hysteresis.
2. **Move one lens or deflector at a time.** Record the spot centroid and radius on the detector with the specimen out. This constrains combinations of each lens's gain, field width and axial position, and each deflector's gain and rotation. Later stages separate the combinations.
3. **Use gold diffraction as an angle ruler.** The Au {200} lattice spacing d = 0.2039 nm fixes the Bragg angle. The spot radius R on the detector then gives the camera length L ≈ R·d/λ (small-angle approximation), where λ = 1.969 pm is the electron wavelength at 300 kV. Thirteen settings of the objective and projection lenses together constrain the projection lenses ([Bragg and Bragg 1913](https://doi.org/10.1098/rspa.1913.0040)).
4. **Use a cross grating as a length ruler.** The grating has a 463 nm pitch. The detector pitch divided by the specimen pitch gives the magnification. With a focus sweep this constrains the axial geometry.
5. **Reverse the approach direction.** Reach the same excitation from above and from below. The difference in beam position isolates hysteresis from gain.

After each block, a joint fit compares every measurement with a relativistic ray trace of the same settings. Each residual (measured minus predicted value) is divided by its uncertainty. [Bounded least squares](https://epubs.siam.org/doi/10.1137/0806023) with the prior as a penalty gives the estimates, and the local curvature gives their standard deviations. At Level 3 these are then multiplied by 1.5 (see [Limits](#limits)). The solver then picks the next beam tilt that most reduces the predicted uncertainty. The default solver uses no neural network.

![Table of the six acquisition stages against eight parameter groups. Current (20 frames) constrains lens gain of C1 and C2, lens hysteresis and C2 aperture height. Beam (66) constrains lens gain, field width and axial position, and deflector gain and rotation. Diffraction on Au {200} (13) constrains gain, field width and axial position of the projection lenses. Tilt (10) constrains deflector axial position, with lens coupling noted. Imaging on Au and the grating (21) constrains lens gain via magnification, and lens axial geometry. Reversal (10) constrains hysteresis.](figures/measurement_map.png)

*Every parameter group is constrained by at least one stage. Each lens group gets two or more stages. Deflector and aperture groups rely on one. Frame counts are for Level 3, seed 801. Rows and frame counts restate the [Metrology table](docs/details.md#metrology). The diffraction dots follow the Bragg-only sensitivity analysis in [experimental/README.md](experimental/README.md#bragg-sensitivity).*

![Four simulated detector frames, each tagged SIMULATED. Seed 805: a beam spot with the objective lens at 0.45 and at 0.80, with a measured centroid shift of 5.882 mm against 5.885 mm predicted, 10 mm scale bars. Seed 805: a gold {200} diffraction pattern with four marked spots and a 3 per nm scale bar. Seed 801: a cross grating at 937 times magnification with a 2 µm scale bar.](figures/beam_shift_readme.png)

*All four frames are simulated. "Drive" is the objective lens excitation. Between the first two frames the beam moved 5.882 mm on the detector, and the ray trace predicted 5.885 mm. "Pre-Au model" means the diffraction scale bar comes from the fit made before any gold frame was used.*

## Results

**Reserved seeds 865 to 876**, 12 per level. We chose not to look at these seeds during development, and the solver refuses to read their true values. The bundled simulator itself would allow it, as for every seed below 1000, so this separation is a team rule enforced in our code. The official scorer gives each parameter an accuracy and an interval quality, both measured against the prior spread, and combines them as 0.6 × accuracy + 0.4 × interval quality. **Coverage** is the share of true values that fall within ±2 reported standard deviations. A well-calibrated solver covers about 95%. High coverage alone is easy: reporting only the prior covers 95.8% to 97.9%. Read coverage together with the score. The scorer charges an error beyond ±2σ ten times more per unit than interval width, so narrow but wrong intervals cost the most.

| Level · hidden values | Seeds | Prior only (no images), mean score | Mean frames | Mean score | 95% interval | Worst (seed) | Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 · 18 | 12 | 0.4106 [0.387, 0.430] | 65.3 | **0.9886** | [0.988, 0.990] | 0.984 (873) | 99.5% |
| 2 · 33 | 12 | 0.4193 [0.402, 0.438] | 97.4 | **0.9603** | [0.955, 0.965] | 0.944 (867) | 98.7% |
| 3 · 52, rerun | 12 | 0.4240 [0.410, 0.438] | 134.6 | **0.9301** | [0.908, 0.948] | 0.845 (865) | 94.9% |
| 3 · 52, earlier run | 9 of 12 files | 0.4240 [0.410, 0.438] | 135.9 | 0.7118 | [0.473, 0.946] | 0.000 (865, 872, 875) | n/a |

A score of 1 means every value is exact with an interval of zero width. A parameter earns zero accuracy once its error reaches one prior standard deviation. **Prior only** means handing in the public design values and prior widths without taking a single image. It scores 0.41 to 0.42 at every level. On the same seeds our solver reaches 0.93 to 0.99. Read the Level 3 rerun with the caveat under [Limits](#limits): it reuses the same reserved seeds after a fix.

Sources: [results/holdout.csv](results/holdout.csv), [results/holdout_previous.csv](results/holdout_previous.csv), [results/prior_all_levels.csv](results/prior_all_levels.csv). The prior-only column comes from `python -m tools.prior_baseline` ([script](tools/prior_baseline.py)), which writes the solver's own prior-only file and scores it with the official scorer. Its Level 3 rows are identical to the earlier recorded [results/prior.csv](results/prior.csv). The 95% intervals resample the 12 seeds 20,000 times. Mean camera integration time per seed was 0.392 s, 0.258 s and 0.680 s at Levels 1, 2 and 3 ([results/exposure.csv](results/exposure.csv)). That excludes settling, readout and computation.

**Development seeds.** On 28 development seeds (801 to 828), the same Level 3 solver averaged 0.9083 [0.885, 0.929], worst 0.771 (seed 805), with 86.2% coverage ([results/development.csv](results/development.csv)). These seeds were used to develop and tune the solver, so this is not an independent test. Coverage there was below the 95% target.

## What machine learning adds

This is a separate study. Its protocol, seeds and frame budget differ from the main results, so its numbers cannot be compared with the table above. The default `solve.py` uses no neural network.

**Question.** With only 32 frames, does a trained network give the physics fit a better starting point? We trained a [conditional flow model](https://arxiv.org/abs/2210.02747) to propose all 52 Level 3 values from the frames. A **hybrid** fit starts the same physics fit from those proposals. A physics-only fit starts from the design values and random prior draws.

**Setup.** 28 development seeds, the same 32 frames for every method, eight starts per method, and the same cap on residual evaluations: 28 per start with eight starts. One evaluation tests one trial set of 52 values against all recorded signals.

| Frames | Physics, 8 starts | Hybrid, 8 starts | Network alone |
|---:|---:|---:|---:|
| 32 | 0.7222 | **0.8613** | 0.4319 |
| 40 | 0.7453 | 0.8689 | 0.4686 |
| 64 | 0.7488 | 0.8812 | 0.5427 |

![Mean score against camera frames at 32, 40 and 64 frames, with 95% interval bars. Hybrid: 0.861, 0.869, 0.881. Physics only: 0.722, 0.745, 0.749, with wider intervals.](figures/score_frames_readme.png)

*At every frame budget the hybrid scores higher on average, and its 95% interval is narrower. The network alone (table) is worse than either.*

- At 32 frames the hybrid raised the mean by +0.139 (paired 95% interval [+0.061, +0.219]). Scores below 0.70 (our choice of cutoff, not a challenge threshold) fell from 11 of 28 seeds to 1 of 28.
- The gain is concentrated on a few seeds. On 12 of 28 seeds the two methods differ by at most 0.0001, and the median paired difference is about zero. The hybrid scored higher on 19 seeds and lower on 9. It mainly avoids large failures.
- The network alone scores 0.43. It is useful only as a starting point for the physics fit.
- 171 of 504 selected fits (6 fitted methods × 28 seeds × 3 frame budgets) stopped at the evaluation cap. At 64 frames, in all 9 cases where the hybrid improved on physics, the physics fit had stopped at the cap. The study therefore measures performance at a fixed compute budget, not after full convergence.
- The checkpoint has no record of its training seeds, so overlap with seeds 801 to 828 is unknown.

Full tables and controls are in [experimental/README.md](experimental/README.md) and [docs/details.md](docs/details.md#short-scans).

## Test it yourself

All three tiers start from the published files and need Python 3.13. They check the pipeline and the table arithmetic. They do not repeat the full benchmark of 36 reserved-seed runs, 28 development seeds and 588 short-scan cases. The benchmark numbers above come from those recorded runs, stored per seed in [results/](results/) with source hashes in [results/source_manifest.json](results/source_manifest.json).

**Get the code and set up Python**

```sh
git clone https://github.com/kfjml/MIC-challenge-2-04.git
cd MIC-challenge-2-04
```

To test exactly the submitted version, run `git checkout` with the commit linked on the submission page. You can also download that commit as a ZIP from GitHub.

Linux or macOS:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

All later commands are the same on every platform. Run them from the project folder with the environment active.

### Tier 1: recompute the published tables (no simulation)

```sh
python -m tools.benchmark_summary
```

- **What it proves:** the results table and the short-scan contrasts follow from the saved per-seed scores, including the 20,000-resample intervals.
- **Expected output:** JSON printed to the screen and written to `results/summary.json`. The file should be unchanged. Check it with `git diff --stat results/summary.json`, which should print nothing. Look for `"L3"` → `"score": 0.9300602681260579` and `"prior"` → `"score": 0.423989479834862`.
- **Measured:** 8 s.

### Tier 2: solve one Level 1 column and score it

```sh
python solve.py --level L1 --seed 801 --team reviewer --out runs/l1-801.json
python -c "import pipeline.v2.solve; from tem_twin3.column_oracle.score import main; main(['runs/l1-801.json'])"
```

- **What it proves:** the solver runs end to end on the local twin, meaning the challenge simulator running inside the same Python process, with no server. The official scorer bundled with the challenge then accepts and scores its output. Seed 801 is a development seed, so this shows that the pipeline runs, not that it generalizes. In the second command, `import pipeline.v2.solve` only puts the bundled simulator on the Python path. `main([...])` is the official scorer's own command-line entry point.
- **Expected output:** the solver prints its progress and writes `runs/l1-801.json` plus a `.run.json` record and a `.replay/` folder. The solver's last line reads `[v2 L1 seed=801] written runs/l1-801.json | acquisitions=65 | ... | identifiability: well=18, coarse=0, not=0`. The scorer prints one row per parameter and ends with `score 0.987  (accuracy 0.990, interval 0.983)`. Seed 801 is not a reserved seed, so this number is not part of the results table.
- **Measured:** solve 12.6 min wall time (631 s reported by the solver, the rest is startup and one-time compilation), peak memory 2.1 GB. Scoring 2.6 min on a fresh install. Later scoring runs were much faster (14 s for Level 3).

### Tier 3 (optional): a Level 3 run and the 32-frame hybrid demo

```sh
python solve.py --level L3 --seed 801 --team reviewer --out runs/l3-801.json
python -c "import pipeline.v2.solve; from tem_twin3.column_oracle.score import main; main(['runs/l3-801.json'])"
```

The hybrid demo needs PyTorch 2.8.0 in the same environment and the 59 MB checkpoint `round1b.pt` that ships with the code. We installed the CPU build with `python -m pip install torch==2.8.0 --extra-index-url https://download.pytorch.org/whl/cpu`. We set one thread per library, as in the original study (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1`):

```sh
python -m tools.short_scan --seed 801 --frames 32 --method hybrid1 --out runs/short-801
```

- **What it proves:** the optional neural path runs from the published files. It captures 32 frames, the network proposes a start, and one physics fit refines it.
- **Expected output:** progress lines `Capture 801 8/32 ...` up to `32/32`, then `Neural proposal ...` and `hybrid1, 32 frames, 52 parameters, runs/short-801/submission.json`. Scoring that file with the scorer command above gives `score 0.903  (accuracy 0.917, interval 0.881)`. The recorded value for this case is 0.9029 ([results/diagnostic_scores.csv](results/diagnostic_scores.csv)).
- **Measured (hybrid demo):** 11.8 min wall time (8.8 min capture, 12 s network, 81 s fit), peak memory 1.5 GB. Scoring 2.8 min.
- **Level 3 solve:** the solver ends with `acquisitions=140 | ... | identifiability: well=38, coarse=13, not=1`, and the scorer gives `score 0.870  (accuracy 0.887, interval 0.844)`. The recorded development result for seed 801 is 0.8725 ([results/development.csv](results/development.csv)). The rerun is close but not identical. We have not traced the cause. Measured: 27 min wall time, peak memory 3.2 GB. Scoring 14 s.

### Unit tests

```sh
python -m unittest discover -s tests
```

Expected: `Ran 64 tests` and `OK (skipped=1)`. The skipped test is a full Level 1 run over HTTP. Enable it with the environment variable `TEM_HTTP_SMOKE=1`. Measured: 2 min.

**Where we tested.** Linux (Debian 12, AMD Ryzen 9 7900X, 24 threads), Python 3.13.18, a new virtual environment with `requirements.txt`, in a clean copy of the published files. Windows and macOS were not tested.

**Troubleshooting**

- Lines such as `WARNING: RuntimeError during reconstruction. Using public priors only.` during the unit tests are expected. Those tests force the prior-only recovery on purpose.
- Many `NumbaPerformanceWarning` lines during a solve are harmless.
- The first run of any command can sit silent for a few minutes while Python compiles and caches the simulator, and with PyTorch even `--help` took about 2 minutes. Later runs start faster.

## Limits

- **Simulation only.** Everything here is simulated. Nothing has been tested on a real microscope.
- **Shared physics model.** The solver uses the same ray model as the twin that generates the data. The scores therefore do not measure robustness to model error. We did not test a different field shape. One related check: widening four projection lens fields by 5% raised the median gold spot error from 0.175 to 24.2 binned pixels (one binned pixel is 4 × 4 sensor pixels, 56 µm on the detector) before refitting ([results/sensitivity.json](results/sensitivity.json)). This shows how sensitive the gold spots are. It cannot show how well a refit would compensate.
- **Simple hysteresis.** The twin's hysteresis is one offset that depends only on the last approach direction. Real lenses depend on their whole excitation history, which is why microscopes cycle (normalize) their lenses.
- **Level 3 reuses its reserved seeds.** The Level 3 score of 0.9301 comes from rerunning the same 12 reserved seeds after we revised the fallback. The fallback is what the solver does when its interval checks fail. The earlier version wrote no file. The revised version writes finite estimates with widened intervals. The earlier run averaged 0.7118, with three missing files counted as zero, and 0.9491 over the nine files it produced ([results/holdout_previous.csv](results/holdout_previous.csv)). The rerun measures recovery on known cases, not performance on fresh columns. Levels 1 and 2 were not rerun.
- **Widened intervals on three seeds.** In the rerun, the fallback fired on seeds 865, 872 and 875 ([results/holdout.csv](results/holdout.csv), columns `fallback` and `affected`). On 865 the cause was a case the code does not handle (more than three lenses approached from one direction only), and 12 values were widened, including 6 lens gains. On 872 an unresolved numerical or bound check widened 2 values. On 875 other parameters at their bounds widened 3 values. We kept the finite estimates, set the affected widths to at least the prior width and flagged those values as unidentifiable, meaning the data could not pin them down.
- **Width factor.** The Level 3 standard deviations are multiplied by 1.5, chosen on seeds 801 to 814. On seeds 815 to 828 coverage rose from 82.4% to 91.6%, but the score gain was +0.0015 [−0.0029, +0.0062], which is weak evidence.
- **Small residuals do not prove correct values.** On development seed 805, spot residuals were 0.22 binned pixels, yet only 17 of 52 true values fell within ±2σ of the original, unwidened intervals. The axial positions of the diffraction, intermediate and both projector lenses were all off in the same direction, by 0.74 to 1.04 prior standard deviations (about 1.5 to 2.1 mm). The solver still labeled all four as well identified. The data did not resolve a common axial shift of these lenses ([figures/spot_fit.png](figures/spot_fit.png)).
- **Instrument assumptions.** The solver assumes Titan lens roles, an ideal specimen, exact current readback, a known pixel pitch and a centered detector. A different lens layout needs a new gun map (the analytic model of the electron source and gun optics), lens order and scan plan. Hardware transfer needs an independent detector calibration and a check of current repeatability.
- **Prior-only recovery added later.** This is separate from the fallback above. If a fit raises an error, the current entry point writes a prior-only file and flags every value as unidentifiable. This path was added after the recorded benchmarks.
- **Short-scan study.** Training overlap is unknown, 171 of 504 selected fits hit the evaluation cap, and the full adaptive solver was not run at 32 or 64 frames.
- **Timing.** Exposure totals count camera integration only. Wall times come from a shared machine and do not predict hardware latency.

## Future work

Each item answers one limit above.

- **Simulation only →** run the acquisition plan on a real 300 kV TEM with a gold film and a 463 nm cross grating. Compare the fitted camera length and magnification with the instrument's own calibration.
- **Simple hysteresis →** add a history-dependent hysteresis model to the twin, or measure lens cycling on hardware, and check whether the reversal stage still separates hysteresis from gain.
- **Shared physics model →** generate data with an independent field model, for example measured lens field profiles, and fit with ours. The score drop measures sensitivity to model error.
- **Level 3 reuses its reserved seeds →** score the frozen solver once on fresh seeds that no one has looked at.
- **Width factor and coverage →** check coverage per parameter group on fresh seeds. If projection lens positions stay under-covered, add a shared axial error term to their uncertainty ([experimental/README.md](experimental/README.md#width-calibration)).
- **Instrument assumptions →** calibrate pixel pitch, beam center, detector rotation and current repeatability on hardware, then enter them in a new profile.
- **Short-scan study →** retrain the network with a recorded seed manifest, run both solvers to convergence, and find the fewest frames that reach a fixed target score.

## Repository map

| Path | Contents |
|---|---|
| [solve.py](solve.py) | Challenge entry point. Physics only, no neural network. |
| [pipeline/v2/](pipeline/v2/) | Acquisition plans and joint fits for [Level 1](pipeline/v2/level1.py), [2](pipeline/v2/level2.py) and [3](pipeline/v2/level3.py), [image measurements](pipeline/v2/measurements.py), [uncertainties](pipeline/v2/posterior_summary.py). |
| [analytic/](analytic/) | Ray tracing, gun map and design files. |
| [profiles/](profiles/) | Instrument description files (YAML). |
| [results/](results/) | Per-seed scores and every table in this README. |
| [tools/](tools/) | Benchmark summary, short-scan study, report and [figure](tools/readme_figures.py) scripts, submission exporter. |
| [experimental/](experimental/) | Neural initialization study and alternative measurement plans. Not used by `solve.py`. |
| [tests/](tests/) | Unit tests. |
| [EDMORE/](EDMORE/), [MLM3_Challenges/](MLM3_Challenges/) | Bundled challenge simulator and official scorer. Upstream commits are listed in [SOURCES](SOURCES). |
| [docs/details.md](docs/details.md) | Full metrology, calibration tables, short-scan controls, profile fields. |

## Use on another microscope

`--profile PATH.yaml` loads an instrument description before the ray model is built. A profile can inherit from another with `extends:` and override only the changed keys.

```sh
python solve.py --level L1 --seed 801 --profile profiles/titan_p2.yaml --team my-team --out runs/shifted.json
```

[profiles/titan_p2.yaml](profiles/titan_p2.yaml) moves projector P2 by 2 mm along the axis. One Level 1 run on seed 801 scored 0.984 in 66 frames ([results/transfer.json](results/transfer.json)). Both the twin and the fit used the shifted design, so this tests a geometry change within the same column family, not a different microscope. To control a remote twin, add `--url http://HOST:PORT`. The server must already run the matching design. Profile fields and units are listed in [docs/details.md](docs/details.md#profile-fields-and-units).

## License, credits and references

The bundled simulator and scorer come from [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges) and [EDMORE](https://github.com/ben-mengz/EDMORE). Their licenses and notices are in [MLM3_Challenges/LICENSE](MLM3_Challenges/LICENSE), [EDMORE/LICENSE](EDMORE/LICENSE) and the `NOTICE` files next to them. This repository adds no license of its own for our code.

- W. H. Bragg and W. L. Bragg (1913). The reflection of X-rays by crystals. *Proceedings of the Royal Society A* 88, 428. [doi:10.1098/rspa.1913.0040](https://doi.org/10.1098/rspa.1913.0040)
- T. F. Coleman and Y. Li (1996). An interior trust region approach for nonlinear minimization subject to bounds. *SIAM Journal on Optimization* 6, 418. [doi:10.1137/0806023](https://epubs.siam.org/doi/10.1137/0806023)
- Y. Lipman et al. (2023). Flow matching for generative modeling. *International Conference on Learning Representations.* [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
