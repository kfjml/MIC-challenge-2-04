# Technical details

This page keeps the full text of the earlier README. The [main README](../README.md) summarizes it. Nothing here was changed except link paths and one added heading. All numbers trace to files in [results/](../results/).

## Reserved results

[Seeds 865–876](../results/holdout.csv) · 12 trials per level. The [official scorer](../EDMORE/vendor/talos-twin/tem_twin3/column_oracle/score.py) weights accuracy relative to the prior spread at 60% and interval quality at 40%. Wide intervals and errors beyond two standard deviations both cost points. Coverage counts true values inside that range. Each 95% confidence interval resamples seeds 20,000 times.

| Level · unknowns | Files | Mean frames | Mean score | 95% interval | Worst (seed) | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| 1 · 18 | 12/12 | 65.3 | 0.9886 | [0.988, 0.990] | 0.984 (873) | 99.5% |
| 2 · 33 | 12/12 | 97.4 | 0.9603 | [0.955, 0.965] | 0.944 (867) | 98.7% |
| 3 · prior only | 12/12 | 0.0 | 0.4240 | [0.410, 0.438] | 0.385 (874) | 97.9% |
| 3 · earlier | 9/12 | 135.9 | 0.7118 | [0.473, 0.946] | 0.000 (3 seeds) | n/a |
| **3 · 52** | 12/12 | 134.6 | 0.9301 | [0.908, 0.948] | 0.845 (865) | 94.9% |

The [earlier run](../results/holdout_previous.csv) averaged 0.9491 across the nine released Level 3 cases. We count missing files as zero. After testing the fallback on [28 development seeds](../results/development.csv), we reran Level 3 on the same twelve reserved seeds. This measures recovery on known cases. Levels 1 and 2 retain their earlier results. The [prior](../results/prior.csv) uses nominal values and prior widths.

**Uncertainty.** For 865, 872 and 875, numerical checks triggered wider intervals. We retain finite estimates, set affected widths to at least their prior values and flag those quantities as unidentifiable. The Level 3 multiplier of 1.5 was selected on seeds 801–814. Coverage on 815–828 rose from 82.4% to 91.6%. Levels 1 and 2 keep the original widths.

[Exposure totals](../results/exposure.csv) give mean camera integration times of **0.392 s at L1, 0.258 s at L2 and 0.680 s at L3** across the 12 seeds. Instrument settling, detector readout and numerical optimization are excluded.

**Recovery.** The current entry point caches the public parameter names and nominal design before acquisition. If reconstruction raises an exception or fails schema validation, it emits a validated prior-only file and flags every parameter as unidentifiable. The run record identifies `outcome=prior_only`, the exception class and frame count. A manual interrupt, a mismatched server or unavailable initial metadata still stops the run. This recovery path was added after the recorded benchmarks. The prior row above is a separate baseline.

## Short scans

At Level 3 each method sees the same beam and diffraction images for each frame count. With **eight starts on the same 32 frames**, the hybrid improved the mean by **+0.1390** (paired 95% interval [+0.0611, +0.2192]). The worst score rose from 0.3874 (seed 820) to 0.5915 (seed 802). Scores below 0.70 fell from 11/28 to 1/28. We chose 0.70 to describe the lower tail. The challenge sets no pass mark at this score.

| Frames | Physics ×8 | Hybrid ×8 | Nominal | Staged | Network only | Hybrid ×1 | Hybrid ×4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.7222 | 0.8613 | 0.6235 | 0.7112 | 0.4319 | 0.8624 | 0.8624 |
| 40 | 0.7453 | 0.8689 | 0.6310 | 0.7197 | 0.4686 | 0.8683 | 0.8703 |
| 64 | 0.7488 | 0.8812 | 0.6285 | 0.7561 | 0.5427 | 0.8814 | 0.8812 |

![Mean score versus frames for physics and hybrid with eight starts each](../figures/score_frames.png)

**Fewer frames.** With eight starts each, 32 hybrid frames outscored 64 physics frames by +0.1125 on average (95% interval [+0.0302, +0.2015]). For one start, 32 hybrid frames averaged 0.8624 against 0.7561 for 64-frame staged physics, which fits the upstream optics first. One hybrid score fell below 0.70 (worst 0.5951, seed 802), compared with nine staged scores (worst 0.2797, seed 820). Large gains on 11 seeds outweighed losses on 17. The mean paired difference was +0.1064 [+0.0326, +0.1912] and the median was −0.0106.

**Scope.** The full adaptive solver was not run at 32 or 64 frames. Its initial current and beam sequence alone uses 86 frames before diffraction and adaptive tilt selection. Its reserved scores and these short scans use different protocols and seeds. The checkpoint lacks a training seed manifest, so generalization to unseen columns remains unverified.

**Starting points.** With ×8, physics tries the nominal design and seven prior draws. Hybrid tries the posterior median and seven samples from the conditional flow. Each method retains the fit with the lowest penalized cost. All starts share the recorded frames.

**Optimizer limits.** We capped the number of residual evaluations in the [joint fit](../tools/diagnostic_fit.py). Each evaluation tests a trial set of 52 parameters against the recorded signals. We allowed 35 evaluations for one start, 30 per start for four starts and 28 per start for eight starts. Each of six fitted methods contributed one selected fit per seed and frame count (6 × 28 × 3 = 504). Of those, 171 reached the cap before meeting the convergence criteria. We scored all estimates as returned. Capped fits averaged 0.6967 against 0.8298 for the other 333 fits. Pooling methods and budgets cannot isolate the effect of the cap. The 84 network-only predictions bypassed the fit. The [challenge server](../EDMORE/vendor/talos-twin/tem_twin3/column_oracle/server.py) specifies a separate 90-minute time limit per seed, measured from the first request.

The [paired comparisons](../results/diagnostic_paired.csv) subtract the physics score from the hybrid or network score within each seed. The median is taken over those differences. The export includes their minimum and maximum. The [group analysis](../results/diagnostic_reliability.json) shows where the improvements occur.

[All 588 cases](../results/diagnostic_scores.csv) · [Medians, worst cases, coverage and timings](../results/diagnostic_summary.csv) · [Paired 95% intervals](../results/diagnostic_paired.csv) · [Controls and reproduction](../experimental/README.md)

## Run

Use Python 3.13 from the project root. Omit `--url` for the local twin. For a remote run the server must already serve the requested level and seed.

```sh
python -m pip install -r requirements.txt
python solve.py --level L3 --seed 801 --team my-team --out runs/local.json
python solve.py --level L1 --seed 801 --url http://127.0.0.1:8790 --team my-team --out runs/http.json
```

Submit the requested output file. The sibling `.run.json` records settings, source hashes and checks. The `.replay/` folder stores commands, images and observations. Each run counts camera exposures. The [oracle](../EDMORE/vendor/talos-twin/tem_twin3/column_oracle/oracle.py) separately charges acquisition units. A short 4 × 4 binned frame costs half a unit. The challenge entry runs without a neural dependency and reads no reference values.

**Optional weights.** The [59 MB checkpoint](../results/round1b_model.json) `round1b.pt` contains the trained model for the experimental short scans and neural initialization. The default `solve.py` path never loads it. Adaptive physics runs without PyTorch.

For a **32-frame hybrid demonstration**, install PyTorch 2.8.0 in the same environment, then run

```sh
python -m tools.short_scan --seed 801 --frames 32 --method hybrid1 --out runs/short-801
```

## Metrology

Adaptive Level 3 example, seed 801. The number of later measurements depends on the fitted column.

| Stage | Specimen | Controls | Observable | Constraints | Frames |
|---|---|---|---|---|---:|
| Current | Out | Condensers 1 and 2, opposite ramps | Gain-independent current ratios | Condenser strengths, second condenser aperture height, hysteresis | 20 |
| Beam | Out | Single lenses and deflectors | Centroid and radius | Lens gain, field width and position, deflector gain and rotation | 66 |
| Diffraction | Au {200} | Objective and projection lenses | Bragg radius and azimuth | Angular magnification and rotation | 13 |
| Tilt | Out | Beam and image deflectors, coupled lenses | Centroid shifts | Deflector position and lens coupling | 10 |
| Imaging | Au, 463 nm grating | Focus sweep and deflection | Focus crossing, cell pitch and displacement | Magnification and axial geometry | 21 |
| Reversal | Out or grating | Paired approaches to equal excitation | Displacement | Hysteresis separated from gain | 10 |

### Calibration tables

- [Effective camera lengths](../results/camera_lengths.csv) cover 24 configurations from two development columns. The gold {200} radius R gives L ≈ Rd/λ at a lattice spacing d of 0.2039 nm and electron wavelength λ of 1.969 pm. In the illustrated diffraction frame, the reciprocal scale comes from the earlier 86 specimen-out exposures. Its predicted L is 1.634 m. The pattern independently gives 1.630 m. ΔL is 100 × (measured / predicted − 1). In frame 88 the two projector excitations were 0.50 and 1.20. The initial model predicted 0.666 m while the measured length was 0.543 m (−18.57%). Substituting only the two projector axial positions from the subsequent diffraction fit gives 0.543 m. This sensitivity check reuses the data, including frame 88.
- [Magnifications](../results/magnification.csv) cover 18 settings. The 463 nm cross grating has about 2,160 lines/mm. The magnification is the ratio of the root-mean-square distances of matched cells from the centroid on the detector and specimen. The 2 µm bar refers to the specimen plane. The autofocus views use detector distances.
- [Replay analysis](../tools/metrology.py) reads the recorded settings, stage-one fit and accepted measurements. The exported data ship with the submission. Regenerating these CSV files requires the original local replay archives.

## Repository layout

- [Level 1](../pipeline/v2/level1.py), [Level 2](../pipeline/v2/level2.py), [Level 3](../pipeline/v2/level3.py) · Acquisition plans and joint fits. [Measurements](../pipeline/v2/measurements.py) · Image analysis. [Posterior](../pipeline/v2/posterior_summary.py) · Local covariance and bound checks.
- [Short scan](../tools/short_scan.py) · [Diagnostic sequence](../tools/diagnostic_protocol.py) · [Neural proposals](../tools/diagnostic_data.py) · [Matched fits](../tools/diagnostic_fit.py) · [Offline scorer](../tools/diagnostic_score.py).
- [Design](../analytic/design.py) · Profile-specific caches regenerate under `runs/`. [Spot residuals](../figures/spot_fit.png) · Seed 805 had a root mean square error of 0.22 binned pixels. Only 17 of 52 estimates covered the true values within two original standard deviations. [Field sensitivity](../results/sensitivity.json) · Widening four projection fields by 5% increased median gold spot error from 0.175 to 24.230 pixels before refitting.

## Use it on another microscope

`--profile PATH.yaml` selects a profile before importing the ray model. Without that option the CLI uses `MIC_PROFILE` as a basename in `profiles/`, defaulting to [titan_3217](../profiles/titan_3217.yaml). A new process is required to switch instruments. A local run passes the same design to the twin and the fitter. With `--url`, the server must already use the correct design. The CLI cannot change a remote microscope.

```sh
python solve.py --level L1 --seed 801 --profile profiles/titan_p2.yaml --team my-team --out runs/shifted.json
```

[The second profile](../profiles/titan_p2.yaml) points to a copy of the nominal design with one optical change. Projector P2 moves from 1277.3 to 1279.3 mm along z. [One L1 trial](../results/transfer.json) on seed 801 scored **0.984 in 66 frames**. This tests a geometry change within the same column family.

## Extend it

Use `extends: titan_3217.yaml` to inherit a profile from the same directory. Override only changed keys. Nested noise and prior entries merge by name. The cache key includes the parent profile. A new measurement needs an acquisition plan, an observable with units and uncertainty, a forward prediction, and tests for rejection and identifiability. The [measurement code](../pipeline/v2/measurements.py) and [instrument schema](../pipeline/v2/instrument_profile.py) provide the entry points.

## Limits

The solver assumes Titan lens roles, an ideal specimen, exact current readback, known pixel pitch and a centered detector. It shares the twin’s ray model. A different topology needs changes to the gun map, lens order and scan plan. Hardware transfer requires independent calibration of the detector and verification of current repeatability. We have evaluated only simulated columns.

### Profile fields and units

<details>
<summary>Profile fields and units</summary>

| Top-level key | Unit or type | Function |
|---|---|---|
| `name` | string | Instrument identifier. |
| `extends` | optional filename | Inherit from a profile in the same directory. |
| `design_file` | repository-relative path | NeXus YAML for the nominal field and detector geometry. |
| `ht_kv` | kV | Accelerating potential for electron wavelength and design checks. |
| `z_start_m` | m | Axial plane where the analytical gun map joins the ray calculation. |
| `lenses`, `deflectors`, `apertures` | ordered name lists | Optical elements in the design. Lens and deflector order fixes the fit coordinates. |
| `focus_bounds` | command units | Lower and upper autofocus excitation. |
| `hysteresis_bounds` | fraction | Allowed fractional directional gain change. |
| `camera` | string | Named detector plane. |
| `pixels`, `pixel_m` | pixels per side, m per native pixel | Sensor extent and physical pixel pitch. |
| `binnings` | positive integers | Valid pixel grouping factors. The Titan protocol selects its own factors. |
| `max_electrons` | electrons | Simulation sampling cap used for noise estimates. |
| `grating_period_m`, `grating_bar_fraction` | m, fraction | Crossed-grating pitch and opaque bar fraction. |
| `crystal_d_m`, `crystal_scatter_fraction` | m, fraction | Plane spacing and scattering probability of the reference crystal. |
| `priors` | mapping | Parameter scales listed below. |
| `noise` | mapping | L3 observation weights listed below. |

| Nested keys | Unit | Function |
|---|---|---|
| `priors.z_mm`, `priors.rotation_deg` | mm, degrees | Axial position and deflector rotation standard deviations. |
| `priors.half_width_rel`, `priors.deflector_gain_rel` | fraction of nominal | Lens half-width and deflector gain scales. |
| `priors.gain`, `priors.hysteresis` | dimensionless | Lens gain and directional offset scales. |
| `noise.curr_rel`, `noise.curr_pair_rel` | fractional | Current and paired log-current floors. |
| `noise.s1_c_floor_px`, `noise.s1_tilted_c_floor_px`, `noise.s1_gun_c_floor_px` | detector px | Initial axial, tilted and gun-probe centroid floors. |
| `noise.s1_r_floor` | fractional | Log-radius floor. |
| `noise.s2b_c_floor_px`, `noise.hyst_blank_diff_px` | detector px | Adaptive centroid and paired blank-displacement floors. |
| `noise.bragg_rel_floor`, `noise.bragg_px_floor` | fraction, detector px | Relative and absolute Bragg measurement floors. |
| `noise.grat_model_per`, `noise.grat_px_floor` | fraction of projected period, detector px | Grating model and localization error. |
| `noise.grat_corr_power` | exponent | Scales uncertainty with the number of cells measured in one exposure. |
| `noise.grat_diff_px` | detector px | Paired grating displacement floor. |

Profile, design and source hashes determine local cache keys. The profile describes detector and specimen assumptions. It does not reprogram the simulator's specimen or camera.

</details>

<details>
<summary>Verification and reproduction</summary>

```sh
python -m unittest discover -s tests -v
python -m tools.benchmark_summary
```

Build an archive from a committed revision with `python tools/make_submission.py --ref HEAD`. The [file list](../tools/submission_files.txt) determines the public contents. The exporter records the source commit and SHA-256 digests in the archived [manifest](../results/source_manifest.json). For an explicitly uncommitted draft, use `--working-tree`. Its commit field is null.

The two-minute video `MIC-challenge-2-04_Video.mp4` is committed in the project root and listed in the file list, so every archive includes it. The manifest records its SHA-256 digest like any other file. (Updated: earlier versions kept the video out of Git and added it with `--include-video`.)

Set `TEM_HTTP_SMOKE=1` for a complete Level 1 server run on loopback. The [reserved-seed runner](../tools/holdout.py) verifies the ledger, source hashes, image archive and submission before scoring. The development mean with this solver was 0.9083 on 28/28 Level 3 cases. 8 of the nine earlier Level 3 submissions matched the new files byte for byte. An interrupted run on seed 876 was restarted from the same frozen numerical sources. See [source provenance](../results/source_manifest.json) and the [weight verification](../results/round1b_model.json).

In a separate Python 3.11 environment with [plotting dependencies](../figures/requirements.txt) and Lato, run `python tools/report.py` to generate `MIC-challenge-2-04_Report.pdf` and `python tools/plot_spots.py` for the detailed figure.

</details>
