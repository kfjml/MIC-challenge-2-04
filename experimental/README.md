# Neural initialization on short transmission electron microscope scans

A conditional generative model proposes the initial column. The physics solver refines all 52 quantities against the experimental observables. The question is whether a better initial point can compensate for fewer images. All results here describe Level 3 on development seeds 801–828. Training overlap with these seeds is unknown.

- **Matched starts.** At 32 frames with eight starts each, 11 physics scores and one hybrid score were below 0.70. Mean scores were 0.7222 for physics and 0.8613 for hybrid. The worst scores were 0.3874 and 0.5915.
- **One start.** At 32 frames the hybrid averaged 0.8624. Staged physics at 64 frames averaged 0.7561. The paired score difference with a 95% confidence interval was +0.1064 [+0.0326, +0.1912]. The gain after excluding the largest win was +0.0880.
- **Eight starts.** With 32 hybrid and 64 physics frames the difference was +0.1125 [+0.0302, +0.2015]. The lower limit stays above zero.
- **Scope.** These are two specific acquisition budgets. A minimum frame count at a fixed target score and transfer to an unseen microscope remain open. The adaptive submission uses a different acquisition plan with additional grating measurements.

## Where the gain occurs

At half the frames, one neural start beat 64-frame staged physics on 11 of 28 columns by 0.3109 on average. On the other 17 it trailed by 0.0260 on average. The median paired change was -0.0106. The mean advantage comes from avoiding some large score losses.

At 64 frames and eight starts per method, 16 scores differed by at most 0.0001. The hybrid improved 9 cases and lost 3. In 9 of the 9 improvements, the selected physics fit reached the evaluation limit. The benchmark measures performance under a fixed optimization budget. It cannot establish the advantage after both solvers converge. See [per-group diagnostics](../results/diagnostic_reliability.json).

## Reconstruction

The old laboratory notes give aggregate scores and five scores for seed 801. The archived table below distinguishes them from newly measured results. The last two columns concern only seed 801 at 64 frames. Dashes mark missing historical values. No score was used in candidate selection.

| Method | 32 notes | 32 measured | 64 notes | 64 measured | 801 notes | 801 measured |
|---|---:|---:|---:|---:|---:|---:|
| Nominal physics | 0.6915 | 0.6235 | 0.6134 | 0.6285 | 0.526274 | 0.572432 |
| Physics ×8 | 0.7974 | 0.7222 | 0.8255 | 0.7488 | 0.523082 | 0.909297 |
| Staged physics | 0.7474 | 0.7112 | 0.7914 | 0.7561 | — | 0.515271 |
| Network only | 0.7497 | 0.4319 | 0.7674 | 0.5427 | 0.761138 | 0.546723 |
| Hybrid ×1 | 0.8263 | 0.8624 | 0.9083 | 0.8814 | 0.934941 | 0.909296 |
| Hybrid ×4 | 0.8321 | 0.8624 | 0.9086 | 0.8812 | 0.934941 | 0.909297 |
| Hybrid ×8 | — | 0.8613 | — | 0.8812 | — | 0.909297 |

### Discrepancy

The previous network-only mean of 0.4398 came from [64 early exposures of an adaptive scan](../results/start_comparison.csv). That prefix comprised 20 specimen-out current probes at binning 16 and 44 beam images at binning 4. It contained no diffraction patterns. The new network-only mean is 0.5427, still below the historical 0.7674. The exact historical upstream and gun amplitudes, acquisition order, simulator revision, feature processing, solver implementation and uncertainty code were unavailable. Recovered weights alone cannot reproduce those choices. We fixed a [reconstruction](../tools/diagnostic_protocol.py) before comparing outcomes.

[Controlled changes on seed 801](../results/ablation801.csv), each at 64 frames, isolate the following effects.

| Factor | Controlled comparison | Official scores |
|---|---|---|
| A · Protocol | Round-1b, requested sampling, early scan → mixed diagnostic scan | 0.426954 → 0.546723 |
| B · Weights | Same mixed scan, 128 draws, seed 42, previous model → Round-1b | 0.418967 → 0.538161 |
| C · Sampling | Round-1b, mixed scan, 128 draws at seed 42 → 256 at seed 801 → prior correction requested | 0.538161 → 0.539245 → 0.546723 |
| D · Physics | Nominal start, early → mixed scan at 35 evaluations → mixed scan at 40 | 0.709160 → 0.572432 → 0.572442 |
| E · Initialization | Same mixed scan, 35 evaluations, median of all 52 → mean of all 52 → median of 21 lens coordinates | 0.909296 → 0.909297 → 0.909297 |
| F · Widths | Same hybrid estimate, marginal widths ×1 → ×1.5 → adaptive posterior rules | 0.909296 → 0.903611 → 0.902125 |
| G · Scoring | [Both bundled interfaces](../results/scorer_check.json) on 28 archived adaptive development predictions | 1,456 parameter rows, maximum absolute score difference 0.0 |

The old weights alone gave 0.418931 on the early sequence and 0.418967 on the mixed sequence. The changed protocol and the trained checkpoint work together on this case. The network-only gap to the notes remains unexplained. Both bundled interfaces call the same simulator implementation. A direct calculation agreed with the scorer to 2.2e-16. These tests cannot establish which simulator produced the historical numbers. The [ablation code](../tools/diagnostic_ablation.py) requires a previous checkpoint and an earlier adaptive recording for the historical controls. Neither is required to reproduce the primary study.

## Measurements

We acquired 64 frames once for each of 28 columns. Each shorter fit receives only its own prefix. A [fresh 32-frame acquisition](../results/diagnostic_replays.json) on seed 801 reproduced all 32 image hashes, 52 hybrid estimates and 52 standard deviations exactly. This verification acquisition is separate from the benchmark.

| Frames | Specimen out | Gold | Mean accepted gold radii | Cost units | Acquisition seconds | Reweighted |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 25 | 7 | 4.79 | 16 | 150.7 | 0/28 |
| 40 | 32 | 8 | 4.79 | 20 | 182.4 | 0/28 |
| 64 | 50 | 14 | 5.21 | 32 | 285.4 | 3/28 |

The sequence combines ten condenser settings, eight gun probes, 24 isolated lens settings, fourteen gold {200} patterns and eight coupled deflector probes. We command each approach direction explicitly. Deflector kicks rotate between axes. Each isolated lens has low, intermediate from below, high and intermediate from above settings. All images use 4 × 4 binning, zero accelerating-voltage offset and exposures of 100 µs without the specimen or 200 µs with gold. Wall times measure simulation and computation on a shared machine. They do not predict hardware latency.

The [encoder](../em_agent/tools/neural_eyes.py) sees every image through a downsampled frame, local patches and patch geometry. Other inputs include commands, specimen state, approach direction and relative log current. Pixel pitch sets feature scale. Electron counts are recorded in the observation log and have no separate input channel. A rejected Bragg radius removes that radius from the ray fit. The network still sees the frame.

## Reconstruction settings

- **Sampling.** We use the original Round-1b inference state, 256 posterior draws, 32 integration steps, the column seed and prior reweighting requested. The wrapper falls back to equal weights at low effective sample size, below 12.8 for 256 draws. The table counts successful reweightings. The network-only arm reports the posterior mean and spread. A hybrid starts at the coordinate-wise median. Remaining starts use distinct posterior samples.
- **Physics.** We fit all 52 unknowns jointly in units of their prior standard deviation. The nominal start is zero. The staged method first fits the upstream optics and then fits available deflector and single-lens blocks, using the same measurements. Eight physics starts use the nominal point and seven independent truncated prior draws.
- **Controls.** The joint fit uses the same bounded nonlinear least squares, residual weights, 0.1 hysteresis regularization and marginal bounded posterior widths at scale 1.0. One, four and eight starts allow 35, 30 and 28 function evaluations per start, respectively. Prior penalties enter the objective. Lowest finite cost selects the result before scoring. The adaptive solver uses additional posterior checks and a Level 3 width factor of 1.5.
- **Failures.** A finite final iterate at the evaluation limit remains eligible. Hard failures are excluded from selection. If every start fails the case receives zero. The per-seed export records candidate failures, number reaching the limit, local stationarity and Jacobian diagnostics. Converged trajectories are reused when both evaluation limits leave a spare evaluation. This saves computation and preserves the candidate set.

### Residuals and conditioning

The [level 3 fit](../pipeline/v2/level3.py) uses the [instrument noise profile](../profiles/titan_3217.yaml). Centered log-current residuals remove unknown gain. Up and down log-current ratios isolate hysteresis. Their respective scale factors are 30 and 5 parts per million. We compare commanded approach directions with the simulated ramp history at every exposure.

Beam centroids use counting noise in quadrature with floors of 0.04, 0.08 or 0.15 binned pixels for standard, tilted or gun-probe frames. Log-radius residuals require a radius of at least 1.5 pixels. A finite-cone ray calculation predicts gold spot radii and angles. The fit compares log-radius ratios and azimuth differences modulo 90 degrees. On seed 801, 6 of 14 gold frames supported these observables at 64 frames.

We compared symmetric finite differences at steps 0.0002 and 0.0001 in prior units. Across selected joint fits, median relative Jacobian change was 2.5e-08 and median condition number was 6.9e+04 including prior rows. The covariance uses a separate 0.0004 step, adds prior precision and accounts for parameter limits in the marginal Laplace approximation. Small finite-difference changes do not demonstrate identifiability. The official interval component penalizes width and additionally penalizes errors beyond two reported standard deviations.

## Results

The [complete export](../results/diagnostic_scores.csv) contains 588 seed-level predictions. [Summary](../results/diagnostic_summary.csv) gives mean confidence intervals and worst seeds. [Paired contrasts](../results/diagnostic_paired.csv) use 20,000 percentile bootstrap resamples of whole seeds, with identical seed indices on both sides. These are exploratory comparisons without multiplicity adjustment.

| Frames | Method | Mean | Median | Worst | Accuracy | Interval | Coverage | Solve seconds | Failed / capped |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | Nominal physics | 0.6235 | 0.5761 | 0.2642 | 0.6435 | 0.5935 | 54.1% | 11.7 | 0/16 |
| 32 | Physics ×8 | 0.7222 | 0.8592 | 0.3874 | 0.7428 | 0.6914 | 67.3% | 50.8 | 0/177 |
| 32 | Staged physics | 0.7112 | 0.8659 | 0.2887 | 0.7280 | 0.6860 | 69.0% | 13.8 | 0/8 |
| 32 | Network only | 0.4319 | 0.4339 | 0.3524 | 0.3997 | 0.4802 | 62.6% | 4.9 | 0/0 |
| 32 | Hybrid ×1 | 0.8624 | 0.8787 | 0.5951 | 0.8726 | 0.8472 | 91.8% | 15.3 | 0/10 |
| 32 | Hybrid ×4 | 0.8624 | 0.8845 | 0.5915 | 0.8728 | 0.8468 | 91.4% | 31.7 | 0/54 |
| 32 | Hybrid ×8 | 0.8613 | 0.8827 | 0.5915 | 0.8718 | 0.8454 | 91.1% | 53.4 | 0/119 |
| 40 | Nominal physics | 0.6310 | 0.5823 | 0.2659 | 0.6530 | 0.5981 | 53.6% | 12.8 | 0/8 |
| 40 | Physics ×8 | 0.7453 | 0.8703 | 0.3761 | 0.7651 | 0.7155 | 69.7% | 59.7 | 0/167 |
| 40 | Staged physics | 0.7197 | 0.8713 | 0.2876 | 0.7368 | 0.6941 | 69.3% | 13.7 | 0/5 |
| 40 | Network only | 0.4686 | 0.4713 | 0.3982 | 0.4395 | 0.5122 | 67.5% | 5.3 | 0/0 |
| 40 | Hybrid ×1 | 0.8683 | 0.8847 | 0.5931 | 0.8786 | 0.8528 | 91.3% | 16.1 | 0/6 |
| 40 | Hybrid ×4 | 0.8703 | 0.8890 | 0.5889 | 0.8812 | 0.8539 | 91.9% | 34.0 | 0/38 |
| 40 | Hybrid ×8 | 0.8689 | 0.8881 | 0.5889 | 0.8792 | 0.8535 | 91.6% | 59.0 | 0/92 |
| 64 | Nominal physics | 0.6285 | 0.6085 | 0.2463 | 0.6537 | 0.5908 | 50.7% | 18.8 | 0/15 |
| 64 | Physics ×8 | 0.7488 | 0.8852 | 0.3127 | 0.7689 | 0.7187 | 68.9% | 96.0 | 0/197 |
| 64 | Staged physics | 0.7561 | 0.8851 | 0.2797 | 0.7743 | 0.7286 | 70.2% | 21.2 | 0/4 |
| 64 | Network only | 0.5427 | 0.5459 | 0.4713 | 0.5245 | 0.5700 | 67.3% | 5.5 | 0/0 |
| 64 | Hybrid ×1 | 0.8814 | 0.9035 | 0.6307 | 0.8940 | 0.8626 | 89.5% | 20.8 | 0/4 |
| 64 | Hybrid ×4 | 0.8812 | 0.9035 | 0.6230 | 0.8937 | 0.8625 | 89.6% | 47.7 | 0/31 |
| 64 | Hybrid ×8 | 0.8812 | 0.9035 | 0.6222 | 0.8937 | 0.8625 | 89.6% | 86.7 | 0/86 |

Coverage counts parameter values within two reported standard deviations. The last column gives counts of hard failures and of starts that reached the evaluation limit, respectively. Solve time sums the relevant preparation, proposal and individual fit times for each method, including the original duration of reused fits. It excludes camera acquisition, loading, process startup and scoring. 1,037 of 1,932 candidates reached the evaluation limit. Among selected physics and hybrid fits this affected 171 of 504. Cases without a valid candidate totaled 0.

## Reproduction

The analytical solver dependencies also suffice for offline scoring. The [frozen predictions](../results/diagnostic_predictions.json.gz) include the paired camera hashes and all estimates and widths. The [freeze manifest](../results/diagnostic_freeze.json) guards the predictions, method order, source code and scorer. Run from the repository root.

```sh
python -m tools.diagnostic_score score
python -m tools.diagnostic_summary
python -m tools.diagnostic_reliability
python -m tools.benchmark_summary
```

For acquisition and inference, install PyTorch 2.8.0 for the processor in the same environment. The active [checkpoint](../round1b.pt) contains the original model configuration and all 250 trained inference tensors. [Model verification](../results/round1b_model.json) records both file digests and three exact comparisons. The original training archive, including unused training data structures, stays outside the code package. [Source provenance](../results/source_manifest.json) distinguishes the recorded solver from the optional checkpoint updates and the new stopping control.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m tools.short_scan --seed 801 --frames 32 --method hybrid1 --out runs/short-801
```

To replay a recording add `--replay runs/diagnostic` and choose a new output directory. The demonstration prepares a common proposal for all arms. The physics baselines never use it. For the full study use a clean work directory in a fresh copy. To reuse recorded measurements, unpack `MIC-2-04-diagnostic-replays.zip` into `runs/diagnostic` and omit the acquisition loop.

```sh
for seed in $(seq 801 828); do python -m tools.diagnostic_protocol "$seed"; done
for seed in $(seq 801 828); do python -m tools.diagnostic_data "$seed"; done
python -m tools.diagnostic_fit --workers 2
python -m tools.diagnostic_score freeze
python -m tools.diagnostic_score score
python -m tools.diagnostic_summary
python -m tools.diagnostic_reliability
python -m tools.benchmark_summary
```

### Earlier experiments

[Specimen-out prefixes](../results/frame_budget.csv) added an optional start for 21 lens coordinates to a staged fit. [A second comparison](../results/start_comparison.csv) tested a 52-coordinate start. These earlier studies used a different checkpoint, sampling and reconstruction. The [three-seed pilot](../results/round1b_summary.csv) overlaps the main experiment. It supplies no additional independent cases.

## Additional diagnostics

### Optional studies

`python -m pipeline.v2.solve --help` lists the research options. Run these on development seeds, with a different output directory and acquisition ledger for each case.

- `seven.py`, `universal_lens.py`, the relay modules and the Bragg modules provide alternative measurement plans or fit initializations.
- `neural_start.py` tries an additional L3 start using the pinned `round1b.pt` checkpoint and the same public blank frames. It needs PyTorch installed separately. Set `EM_NEURAL_PYTHON` to an interpreter containing PyTorch and the analytical dependencies. The checkpoint assumes the original Titan layout and parameter order.
- `audit_dev84.py` checks archived development outputs. The remaining modules contain alternative feature, integration and uncertainty calculations.

The default challenge command uses none of these protocols. Its pinned dependencies are in the root `requirements.txt`.

### Development diagnostics

Both checks use the frozen analytical archive for 801–828. They require the original files in `runs/dev84/`. They do not read held-out cases or acquire images.

### Archived means

Development means over seeds 801–828. Scores use the official 60% accuracy and 40% interval weighting. Coverage counts parameters within ±2 reported standard deviations. L3 uses the same archived estimates with the new width multiplier applied after fitting.

| Level | Parameters | Score | Accuracy | Interval | ±2σ coverage | Images |
|---|---:|---:|---:|---:|---:|---:|
| L1 | 18 | 0.98477 | 0.98658 | 0.98206 | 97.4% | 65.6 |
| L2 | 33 | 0.96500 | 0.97226 | 0.95411 | 99.2% | 96.7 |
| L3 | 52 | 0.90849 | 0.92047 | 0.89053 | 86.3% | 135.0 |

### Width calibration

`python -m tools.development_intervals` reconstructs each original parameter score from its archived error and uncertainty. It selects a multiplier on 801–814 and applies it with fixed point estimates to 815–828.

| L3 widths on 815–828 | Score | ±2σ coverage | Projection lens axial coverage |
|---|---:|---:|---:|
| Original | 0.92110 | 82.4% | 53.6% |
| ×1.5 | 0.92258 | 91.6% | 80.4% |
| ×1.5 plus a common axial error | 0.91766 | 93.1% | 100.0% |

The ×1.5 score improved on 6 of 14 seeds. The mean paired difference was +0.00148 with a 95% bootstrap interval of [−0.00286, +0.00621]. The evidence for a score gain is weak. The last row adds an exploratory shared variance term to the four axial uncertainties. Its scale, 0.660 prior standard deviations, comes from the mean cross-product of distinct axial errors on 801–814. Shared bias also contributes to this estimate. This term increased coverage at a cost in score and stays out of the challenge solver.

### Bragg sensitivity

`python -m tools.model_checks` predicts the fourfold-symmetric gold diffraction arms for 331 accepted L3 frames. The baseline median arm error was 0.175 binned pixels. Each perturbation below is applied separately to the frozen fit. Lens perturbations affect all four projection lenses together, with peak fields held fixed.

| Perturbation | Median error in binned pixels | Median paired change with 95% interval |
|---|---:|---:|
| Single ray instead of finite cone | 0.197 | +0.026 [0.001, 0.040] |
| Half-width −5% | 23.966 | +23.825 [21.951, 25.375] |
| Half-width +5% | 24.230 | +24.057 [22.720, 25.739] |
| Axial shift +0.2 mm | 0.247 | +0.048 [0.027, 0.084] |

Each seed contributes one median over frames. Both diagnostics use 10,000 paired bootstrap resamples of seeds. The Bragg test measures sensitivity before refitting. It cannot predict how well a fit could compensate for a different column.

The Bragg-only Jacobian gives a median RMS uncertainty of 0.271 prior units for projection lens gain, width and position jointly. Using only radii increases this to 0.372 and using only angles increases it to 0.745. These local estimates hold the other 40 parameters fixed and ignore bounds.

### Replaying an adaptive run

A replay archive records the settings actually used. Check the command sequence before feeding a saved frame back into a new solve. On development seed 801, two L3 passes with the same first 99 images gave almost identical fitted parameters but different rankings for the next ten tilted spots. Nine settings were common to both plans. Comparing a frozen submission with the official scorer avoids that ambiguity.

### Joint parameter limits

[The bounded reference diagnostic](../tools/bounded_reference.py) samples a local quadratic approximation with randomized Sobol points. It handles multiple lenses measured from one direction together with other parameters near their limits. Its synthetic tests check the mean and covariance against analytic and quadrature calculations, including nonzero gradients at the limits. The diagnostic has no automatic release path. It has not been validated on another microscope or used for the independent benchmark.
