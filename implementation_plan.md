# Implementation Plan: Trustworthy Multi-Stream GNN on QM9

Working document. Tick boxes and fill in the logs as the project progresses.
When the project is finished, move the lasting content into `README.md` and delete
this file (Phase 9).

## 1. Goal

**Question:** when can we trust this model's predictions and its explanations?

| # | Sub-question | Evidence |
|---|---|---|
| Q1 | Are the uncertainty estimates calibrated and useful? | Coverage, NLL, selective prediction |
| Q2 | Are the explanations faithful and stable? | Occlusion, deletion test, randomization, agreement across seeds |
| Q3 | What breaks under a shift to larger molecules? | Same metrics, small vs. 9-heavy-atom test sets |
| Q4 (optional) | Does fine-tuning restore trust as well as accuracy? | Same metrics before and after |

**Out of scope:** equivariant networks, drug design, DFT validation, other datasets,
benchmark records, leave-one-stream-out retraining.

A negative result is a valid result. Report what the tests show.

## 2. Known problems in the current code

Found by code review and checks on the old checkpoint (test cache or a sample of it).

| Problem | Evidence | Fixed in |
|---|---|---|
| Attached hydrogens counted wrongly | 3% of C/N/O/F atoms show any H; ncov donor flag set on 2.5% of edges | Phase 2 |
| Molecules rebuilt without formal charges | 6% of 2,159 sampled fail RDKit sanitization | Phase 2 |
| Preprocessing hides failures | `except Exception` replaces features with zeros | Phase 2 |
| "Non-covalent" edges are wrong | No distance; only pairs involving N/O/F; bonded pairs included | Phase 2 |
| Conjugation stream largely repeats covalent | Same `edge_index`, overlapping features | Phase 2 |
| Geometry distance basis too coarse | 4 radial functions | Phase 3 |
| Raw total energies, average-style pooling | u0 MAE 44.6 eV; atom-count linear fit gets 0.85 eV | Phases 1, 3 |
| Loss weights saturated | 9 of 12 `log_vars` at the -5 clamp | Phase 3 |
| Checkpoint chosen by a changing loss | Validation loss includes learned weights | Phase 4 |
| Energies labelled kcal/mol | PyG values are in eV | Phase 6 |
| Atom maps drawn on the wrong molecules | SDF index used as test-cache index | Phase 6 |
| Sequential split | `data/dataset_loader.py` | Phase 1 |

## 3. Fixed decisions

Change these only deliberately, and note the change in the decision log.

### 3.1 Main split (random 3/5 of QM9)
**Eligible molecules:** 128,972 of 130,791. The other 1,819 (1.4%) are excluded
because their SDF bond table gives a carbon a total bond order above four, so RDKit
sanitization fails. No repair is attempted.

A random 3/5 of the eligible molecules (77,383), split seed 42.

| Set | Share | Molecules | Used for |
|---|---|---|---|
| train | 70% | 54,168 | Fitting |
| val | 10% | 7,738 | Checkpoints and settings |
| cal | 5% | 3,869 | Conformal calibration only |
| test | 15% | 11,608 | Final evaluation only |

### 3.2 Size-shift split (drawn from all eligible molecules)

| Set | Heavy atoms | Molecules |
|---|---|---|
| small_train | ≤ 8 | 15,057 |
| small_val | ≤ 8 | 2,151 |
| small_cal | ≤ 8 | 1,076 |
| small_test | ≤ 8 | 3,226 |
| large_test | 9 | 12,000 |
| large_finetune (optional) | 9 | 1,000 |
| large_finetune_val (optional) | 9 | 500 |
| large_recal (optional) | 9 | 1,000 |

All sets within a split are disjoint. The two splits are independent experiments:
never evaluate a model from one split on the sets of the other.

### 3.3 Rules
- Split indices are generated once, saved, and committed.
- All ensemble members share the main split. Only the training seed differs.
- Target means, standard deviations and per-element energy references come from the
  training set of the split in use, and are stored in that run's checkpoint.
- Test sets are not used for any choice. Debug on train and val.

### 3.4 Training runs

| ID | Model | Split | Seed | Purpose |
|---|---|---|---|---|
| E0–E4 | Full | main | 0–4 | Ensemble, stability |
| G0 | Equal-weight gate | main | 0 | Indicative check of the gate |
| S0 | Full | size | 0 | Distribution shift |
| T1 (optional) | S0 fine-tuned | large_finetune | 0 | Recovery |
| T2 (optional) | From scratch | large_finetune | 0 | Comparison for T1 |

Seven main runs. Time per run is estimated from the Phase 4 timing.

### 3.5 Distance ranges

| Stream | Pairs | Range |
|---|---|---|
| Non-covalent | All pairs 3 or more bonds apart | No cutoff |
| Geometry | All pairs within the cutoff | 5 Å |

The largest distance between any two atoms in a sample of 13,080 molecules is 11.6 Å,
and the largest cached non-covalent pair is 12.04 Å, so the radial basis spans
0–13 Å. Force-field simulations typically use
cutoffs of about 8–12 Å to limit cost in large periodic systems; these molecules are
small and isolated, so every pair is kept.

### 3.6 Non-covalent edges follow the MMFF94 force field

| Pair | Treatment |
|---|---|
| 1-2 (bonded), 1-3 (angle) | Excluded |
| 1-4 (torsion) | Included and flagged; electrostatic term scaled by 0.75; van der Waals unscaled |
| 1-5 and further, or not connected | Included, unscaled |

| Edge feature | Definition |
|---|---|
| Distance | Radial basis of r |
| Electrostatic term | 332.07 qᵢqⱼ / (r + 0.05), with the 1-4 scale (kcal/mol) |
| van der Waals term | MMFF94 buffered 14-7 energy using the 3rd and 4th values of `GetMMFFVdWParams` (R*, ε) |
| Hydrogen-bond candidate | H on N or O paired with N, O or F (no angle check) |
| Element types | Both atoms |
| 1-4 flag | 1 for pairs 3 bonds apart |

Scale the two energy terms with training-set statistics, and clip or transform extreme
short-range values.

Charges and parameters: MMFF94 in RDKit assigned both for all 13,204 sampled molecules
that passed sanitization. **Do not use the QM9 Mulliken charges as inputs:** they come
from the same quantum calculations as the targets.

Limitations: MMFF94 charges depend on connectivity, not conformation; the input
geometries are DFT-optimised; this stream overlaps with the geometry stream below 5 Å.

Checked on test molecules: the electrostatic formula and the van der Waals
parameters above reproduce RDKit's MMFF94 energy terms. MMFF94 gives alkyl C and H
zero charge, so the electrostatic term is zero for many pairs.

### 3.7 The four edge streams

| Stream | Edges | Features | Meaning and limits |
|---|---|---|---|
| Covalent | Bonded pairs | Bond order (single, double, triple, aromatic), in ring, conjugated, stereo | Bond graph. Stereo must be assigned from 3D, otherwise drop it |
| Conjugation | Conjugated bonds (subset of covalent) | Bond order, aromatic, in ring | RDKit's graph rule for delocalisation; ignores planarity and hyperconjugation |
| Non-covalent | All pairs 3 or more bonds apart | See 3.6 | Force-field non-bonded pairs within one molecule, including 1-4 |
| Geometry | All pairs within 5 Å, bonded or not | Radial basis of distance | Spatial proximity; distances only, no explicit angles or chirality |

All edges are stored in both directions. The streams overlap by design: conjugation is
inside covalent, and geometry overlaps both covalent and non-covalent.

**Cumulene correction:** RDKit flags both double bonds of an allene as conjugated,
although their π systems are perpendicular. A double bond whose only flagged
neighbour is the other double bond on a shared atom is treated as not conjugated, in
both the covalent features and the conjugation edges.

## 4. Target layout

```
configs/        base.yaml, one file per run type
data/           make_splits.py, targets.py, features.py, build_cache.py, dataset.py
splits/         main.json, size.json
model/          qe_gnn.py and modules
training/       train.py, losses.py, evaluate.py
uncertainty/    ensemble.py, conformal.py, metrics.py, report.py, size_shift.py
xai/            gate.py, occlusion.py, integrated_gradients.py, tests.py, run.py,
                report.py, atom_maps.py
tests/          pytest checks
results/<run>/  checkpoint, config, log, predictions
legacy/         old results (not committed)
```

## 5. Phases

Run everything from the project root inside `conda activate qe_gnn`.
Import `torch` before `numpy` or `rdkit`; otherwise its DLLs fail to load on Windows.

### Phase 0: Safety and setup
- [x] Move old `results/` and `data/cache/` to `legacy/` (do not delete)
- [x] `.gitignore`: add `qm9_data/`, `data/cache/`, `legacy/`, `Papers/`
- [x] `.gitignore`: keep the manuscript and proposal out of the repository:
      `docs/QE_GNN_Manuscript_Preliminary.docx`, `docs/QE_GNN_Research_Proposal.tex`,
      `docs/QE_GNN.pdf`, `docs/QE_GNN/`
- [x] Add `environment.yml` from the `qe_gnn` environment
- [x] `git init` and first commit

**Done when:** the commit contains no data, manuscript, proposal or third-party PDF,
and no file over 100 MB.

### Phase 1: Splits and targets
- [x] List eligible molecules (pass sanitization) and excluded names; save both
- [x] `data/make_splits.py` writes `splits/main.json` and `splits/size.json`
- [x] Per-element linear reference for u0, u298, h298, g298 (H, C, N, O, F counts),
      fitted on train; the model learns the standardised residual
- [x] Other targets: standardise with train statistics
- [x] One function to transform targets and one to invert, including variances
      (variance scales by std²; the energy reference shifts only the mean)
- [x] Tests: set sizes, no overlap, size rule, same file from same seed,
      transform followed by inverse returns the original

**Done when:** tests pass and both split files are committed.

**Result (2026-11-27):** 17 tests pass (`python -m unittest discover -s tests`).
`environment.yml` has not been tested by creating a fresh environment (Phase 9).

Baseline on validation (training mean, plus the atom reference for energies):

| Split | u0 MAE | zpve | homo | lumo | gap | dipole | r2 | polar | cv |
|---|---|---|---|---|---|---|---|---|---|
| main | 0.860 eV | 0.723 | 0.449 | 1.048 | 1.082 | 1.177 | 209.1 | 6.31 | 3.24 |
| size (small) | 0.780 eV | 0.711 | 0.460 | 1.099 | 1.104 | 1.170 | 172.2 | 6.18 | 3.22 |

### Phase 2: Features and cache
- [x] Build molecules from `gdb9.sdf`, matched to PyG entries by `data.name`;
      check atom order and element match for every molecule
- [x] Keep only molecules from the Phase 1 list; stop with an error if any of them
      fails sanitization
- [x] Count hydrogens with `GetTotalNumHs(includeNeighbors=True)`
- [x] Atom charges: MMFF94 partial charges from RDKit; add them to node features in
      place of Gasteiger charges
- [x] Non-covalent edges: all atom pairs 3 or more bonds apart, both directions, no
      distance cutoff, with the features in 3.6
- [x] Covalent edges: bond features from the sanitized molecule (see 3.7)
- [x] Conjugation edges: conjugated bonds with the cumulene correction in 3.7
      (empty edge sets must work)
- [x] Geometry edges: store distances only
- [x] Remove the catch-all `except`; log failures with the molecule name and stop
- [x] Remove PySCF path if unused
- [x] Build one cache for all molecules; splits select by index
- [x] Tests on hand-checked molecules (methane, water, ethanol, butane, benzene, a
      charged molecule, butadiene, allene): conjugation flags, H counts, H-bond flags, edge sets (1-2 and 1-3 absent, 1-4
      flagged), charges sum to the molecular charge, empty edge sets work
- [x] Report count of constant feature columns on main train; drop those that are

**Done when:** every eligible molecule is processed and the tests pass.

**Result (2026-11-27):** all 128,972 molecules processed (about 3 minutes, 1.2 GB);
36 tests pass. No feature column is constant on main train. 1,290 molecules
cross-checked against PyG (bonds, targets, distances) with no mismatch.

| Item | Value |
|---|---|
| Node / covalent / conjugation / non-covalent features | 20 / 9 / 5 / 14 |
| Edges: covalent, conjugation, non-covalent, geometry | 4.8 M, 0.45 M, 27.6 M, 36.3 M |
| Molecules with no conjugation edge | 80,484 (62%) |
| Molecules with no non-covalent edge | 7 |
| C/N/O/F atoms with attached H | 67% (old code: 3%) |
| Non-covalent pairs with zero electrostatic term | 73% (every 7th edge) |

Files: `data/features.py`, `data/build_cache.py`, `data/dataset.py`.
Geometry edges no longer need `torch-cluster`.

### Phase 3: Model and loss
- [x] Radial basis (20–50 functions) computed inside the model: geometry 0–5 Å with
      a smooth cutoff; non-covalent 0–13 Å (largest cached pair 12.04 Å), no cutoff
- [x] Check the scaled van der Waals term: its largest value is about 26 standard
      deviations; clip if training is unstable
- [x] Non-covalent aggregation: compare sum and mean (or distance-weighted) messages
      on validation, because dense edge sets grow with molecule size
- [x] Readout: sum of per-atom contributions for zpve, u0, u298, h298, g298;
      attention pooling for dipole, homo, lumo, gap, r2
- [x] polar and cv: compare both readouts on validation, then fix one
- [x] Each head outputs a mean and a variance (softplus plus a small floor)
- [x] Loss: Gaussian negative log-likelihood, with a few MSE warm-up epochs;
      remove learned task weights
- [x] `gate_mode: learned | equal`
- [x] Use `AttentionalAggregation` in place of `GlobalAttention`
- [x] Tests: output shapes, variance positive, atom-order invariance, a batched
      molecule gives the same result as alone, overfit 32 molecules

**Done when:** tests pass and the small overfit run drives error close to zero.

**Result (2026-11-27):** 51 tests pass. The full-size model (613,149 parameters),
overfitting 32 molecules with MSE and then NLL, reaches a largest standardised MAE of
0.0007 (u0 0.0005 eV).

| Setting | Value |
|---|---|
| Radial basis functions | geometry 32 (0–5 Å, cosine cutoff on messages), non-covalent 48 (0–13 Å) |
| Non-covalent aggregation | sum |
| polar and cv readout | sum |
| Sum-readout variance | Sum of per-atom variances |
| van der Waals clipping | Off (scaled maximum 26.1; about 0.05% of edges above 10) |

Comparison on main validation (`training/compare_design.py`, files in
`results/design_comparison/`): 10,000 training molecules, 30 epochs (5 MSE warm-up),
seeds 0 and 1, one-cycle learning rate up to 1e-3, gradient clip 5. Standardised MAE,
mean of both seeds. These runs are short, so the choices are indicative.

| Variant | Mean of 12 | polar | cv |
|---|---|---|---|
| sum aggregation, sum readout for polar and cv | 0.1158 | 0.0604 | 0.0430 |
| mean aggregation | 0.1259 | 0.0754 | 0.0606 |
| attention readout for polar and cv | 0.1168 | 0.0589 | 0.0445 |

- Sum aggregation beat mean on all 12 properties (average over seeds).
- cv: sum was lower in both seeds. polar: attention was lower in both seeds, but only
  by 2.5%, which is within the variation seen on properties whose readout did not
  change. Sum is kept because polarisability grows with molecule size.
- No run produced a non-finite gradient. The loss was noisy after the switch to NLL,
  and no run tested whether clipping the van der Waals term changes this.

**Carry into Phase 4:** the median gradient norm was about 6–9 in the warm-up and
20–230 in the NLL epochs, so a clip of 5 rescaled most steps. Revisit the clip value
and the switch to NLL.

### Phase 4: Training pipeline
- [x] Config files replace hard-coded defaults; `--config` and `--seed` arguments
- [x] Seed Python, NumPy and PyTorch
- [x] Select the best checkpoint by mean standardised validation MAE
- [x] Save last and best checkpoints; `--resume` restores optimiser and scheduler
- [x] Never overwrite an existing run folder without an explicit flag
- [x] Log per-property validation MAE and NLL each epoch
- [x] Debug run on 5,000 molecules
- [x] Speed up data loading if needed: about 58 s per epoch estimated with no workers
- [x] Time one full epoch and record peak GPU memory; set the epoch count

**Done when:** an interrupted run resumes correctly and the time per run is recorded.

**Result (2026-11-27):** 63 tests pass. On CPU a resumed run equals an uninterrupted
one exactly. A 5,000-molecule GPU run stopped at epoch 8 and resumed ended at a
validation MAE of 0.1746, against 0.1753 uninterrupted (GPU sums are not
deterministic, so the two differ from epoch 1).

| Item | Value |
|---|---|
| One full epoch (54,168 train, 7,738 val, batch 64) | 43 s |
| Peak GPU memory (allocated by tensors) | 220 MB |
| Data loading | Graphs preloaded in memory, no worker processes |
| Epochs | 100 (first set to 150; see the decision log) |
| Learning rate | 1e-3: 3-epoch linear warm-up, cosine decay to 1e-6 |
| Loss | 5 MSE epochs, 5 epochs blending into NLL, then NLL |
| Gradient clip, batch size | 5.0, 64 |
| Expected time | About 1.2 h per main-split run, 0.35 h for S0, 7.5 h for all seven (estimates) |

**Speed warning:** during one session the same full epoch took 106 s, with the GPU at
about 550-630 MHz instead of about 1,935 MHz. The cause was not established; a laptop
power or performance mode is suspected. Check the first epoch time of each long run.

Settings comparison (`training/tune_stability.py`, logs in `results/tune_*`): 10,000
training molecules, 30 epochs, seeds 0 and 1, main validation. Baseline: learning
rate 5e-4, clip 5, batch 64, no ramp.

| Variant | Standardised MAE (seed 0, seed 1) | Mean |
|---|---|---|
| baseline | 0.1260, 0.1262 | 0.1261 |
| clip 100 | 0.1241, 0.1333 | 0.1287 |
| batch 128 | 0.1460, 0.1455 | 0.1458 |
| ramp 5 | 0.1223, 0.1232 | 0.1227 |
| learning rate 1e-3 | 0.1141, 0.1156 | 0.1148 |
| **1e-3 and ramp 5** | 0.1103, 0.1114 | **0.1108** |
| 2e-3 and ramp 5 | 0.1178, 0.1076 | 0.1127 |

- The clip stays at 5 although it rescales almost every step: 100 gave larger jumps in
  validation error and no consistent gain.
- Batch 128 had half as many updates in the same number of epochs.
- The epoch count is a time budget; convergence on the full data has not been
  measured. Check E0's curve.
- S0 uses the same number of epochs, so it gets fewer updates than E0.

### Phase 5: Training runs
Freeze code and settings first and tag the commit. A later code change that affects
training means rerunning all compared models.

- [x] E0, then check it against the gate below
- [x] E1–E4
- [x] G0
- [x] S0

**Gate after E0:** validation u0 MAE well below the atom-count baseline (0.860 eV), and
no property near its baseline error (Phase 1 table). If it fails, fix
before spending time on more runs.

**Result (2026-11-28):** all seven runs completed 100 epochs at commit `d338d0e`
(tag `training-freeze`). The gate passed: E0 u0 MAE 0.0202 eV, and no property above
14% of its baseline error. For each run the configuration matches its file,
`best.pt` matches the lowest MAE in the log, the target transform and scaler match a
fit on its training set, and re-validating `best.pt` reproduces the logged MAE (within
1e-8). Test and calibration sets were not read.

Validation MAE at each run's best checkpoint:

| Property | E0–E4 mean ± std | G0 | G0 vs. E mean | S0 (small_val) |
|---|---|---|---|---|
| dipole (D) | 0.156 ± 0.008 | 0.180 | +16% | 0.323 |
| polar (a₀³) | 0.191 ± 0.009 | 0.181 | −5% | 0.197 |
| homo (eV) | 0.0647 ± 0.0018 | 0.0680 | +5% | 0.0711 |
| lumo (eV) | 0.0611 ± 0.0015 | 0.0652 | +7% | 0.0723 |
| gap (eV) | 0.0875 ± 0.0023 | 0.0900 | +3% | 0.0978 |
| r2 (a₀²) | 1.58 ± 0.11 | 2.33 | +48% | 2.05 |
| zpve (eV) | 0.0043 ± 0.0002 | 0.0040 | −7% | 0.0068 |
| u0 (eV) | 0.0206 ± 0.0009 | 0.0202 | −2% | 0.0236 |
| u298 (eV) | 0.0210 ± 0.0008 | 0.0205 | −2% | 0.0238 |
| h298 (eV) | 0.0208 ± 0.0006 | 0.0205 | −2% | 0.0239 |
| g298 (eV) | 0.0210 ± 0.0007 | 0.0206 | −2% | 0.0240 |
| cv (cal/mol·K) | 0.067 ± 0.004 | 0.062 | −7% | 0.083 |
| mean standardised | 0.0379 ± 0.0013 | 0.0400 | +6% | 0.0514 |

- The std is over five seeds (sample standard deviation).
- G0 (one run) has higher error on r2, dipole, lumo, homo and gap, and slightly lower
  error on the other seven. Only the r2, dipole and lumo differences exceed two
  seed standard deviations. Indicative only.
- S0 is not comparable with E0: other molecules, less training data, other
  standardisation.
- Validation NLL was lowest at epochs 66–75 in every run and higher at the chosen
  checkpoint, while the MAE kept falling: probably growing overconfidence. It is
  strongest in S0 (-1.61 to -0.87; u0 -1.85 to 0.35). The checkpoint rule stays as
  fixed; Phase 6 measures calibration.
- The gradient clip rescaled almost every step in E0 (median norm about 100 late in
  training, limit 5).
- Training took 16.4 h in total against 7.5 h estimated: full-split epochs ranged
  from 39 to 123 s (speed warning in Phase 4; cause not established).
- `best.pt` and `last.pt` are not committed; they exist only on the training laptop.

### Phase 6: Evaluation and uncertainty (Q1)
- [x] Save per-molecule mean and variance for val, cal and test
- [x] Ensemble: mean = average of means; variance = average predicted variance
      + variance of the means
- [x] Accuracy: MAE per property in correct units (single runs: mean ± std; ensemble)
- [x] Calibration: NLL; coverage at 50, 80, 90, 95%; reliability plots
- [x] Sharpness: interval width
- [x] Usefulness: rank correlation of uncertainty with absolute error; error against
      fraction of most-uncertain molecules removed
- [x] Conformal: split conformal on score |y − μ| / σ, per property, fitted on cal
      only; use the ⌈(n+1)(1−α)⌉ / n quantile
- [x] Compare: single model vs. ensemble, before vs. after conformal
- [x] G0 vs. E0–E4, described as indicative (one run)

**Note for the write-up:** QM9 labels are computed values, so predicted variance mostly
reflects model limitations, not measurement noise. Coverage is guaranteed on average
when calibration and test data are exchangeable, not for each molecule.

**Result (2026-11-28):** `training/evaluate.py` saves predictions
(`results/<run>/predictions.pt`, not committed), `uncertainty/report.py` writes tables
and figures to `results/uncertainty/` (`test` is the result; `val` was used to check
the code first). Metrics and levels were fixed before test was scored; the only later
change redrew a figure legend. 73 tests pass. Conformal multipliers use cal only.

| Test set, mean over 12 properties | E0-E4 single (average) | Ensemble | G0 |
|---|---|---|---|
| NLL (standardised, lower is better) | -1.82 | -2.46 | -1.83 |
| Coverage at 90%, Gaussian | 76.7% | 94.1% | 76.5% |
| Coverage at 90%, conformal | 90.2% | 90.0% | 90.0% |
| Spearman, sigma vs. absolute error | 0.41 | 0.44 | 0.42 |
| MAE left after removing the 50% most uncertain | 0.59 | 0.56 | not tabulated |

- **Accuracy:** the ensemble's MAE is 13-43% below the single-model average (u0 0.0200
  to 0.0159 eV, r2 1.55 to 0.88).
- **Calibration:** single models are overconfident, most on the four energies (66-70%
  coverage at 90%). The ensemble is mostly too wide (r2 99.5% at 90%; 62% coverage at
  50% on average).
- **Conformal:** at 90%, every property and model is within 1.4 points of nominal.
- **Sharpness at 90% conformal:** ensemble intervals are 17-42% narrower than the
  single-model average.
- **Usefulness:** sigma ranks errors moderately (ensemble Spearman from 0.27 for zpve
  to 0.52 for dipole). Removing the most uncertain half leaves 0.56 of the error;
  ranking by the true error would leave 0.28.
- **G0 (one run, indicative):** MAE higher than the E average on r2 (+46%) and dipole
  (+15%), 6% higher on homo, lumo and gap, 1-7% lower on the other seven. Its
  calibration is much like a single main model's.
- **Not measured:** coverage within subgroups (for example by molecule size).
- **Fix:** batching shifted the stored molecule id, because its name contained "index".
  It is now `mol_id`; training never read it.

### Phase 7: Explainability (Q2)
Same fixed set of test molecules for every method and member (start with 500).

- [x] Gate weights per property
- [x] Occlusion: set one stream's weight to zero, renormalise the rest, measure the
      change in prediction and in error
- [x] Integrated Gradients on node features; check that attributions sum to the
      prediction change and raise the step count until they do
- [x] Agreement: gate ranking vs. occlusion ranking per property
- [x] Faithfulness: remove top-ranked atom features vs. random ones
- [x] Sanity check: randomise weights; explanations should change
- [x] Stability: rank correlation and mean ± std across E0–E4
- [x] Atom maps: draw the same molecule the model was given
- [ ] Optional: exact stream Shapley values (16 combinations)

**Limitations to state:** a switched-off stream is an input the model never trained on;
Integrated Gradients here covers node features, not edges or geometry; the zero
baseline is a choice.

**Result (2026-11-28):** `xai/run.py` explains 500 random test molecules (sample seed
42) with each of E0-E4; `xai/report.py` writes tables and figures to
`results/xai/test/` (raw values are not committed). Methods and limits were set using
validation molecules and one model. All tests pass.

| Question (mean over 12 properties) | Result |
|---|---|
| Gate vs. occlusion, stream rank correlation (set averages / per molecule) | 0.44 / 0.40 |
| Same top stream per molecule (chance 25%) | 55% |
| Agreement between members: gate / occlusion / IG over atoms | 0.37 / 0.23 / 0.51 |
| Change after removing 20% of atoms: IG / random / heavy atoms first (training sd) | 0.89 / 0.39 / 0.57 |
| IG rank correlation, trained vs. all weights random (another trained member) | 0.12 (0.51) |
| IG completeness passed (molecule-member pairs) | 99.0% |

- **Gate:** covalent always gets the least weight (0.03-0.11, spread 0.01-0.04).
  Geometry has the largest mean weight for 8 properties and non-covalent for 4, but
  members differ by 0.12-0.24 on those streams.
- **Occlusion:** r2 depends on the non-covalent stream in every member (86% of the
  summed change, error 125 times larger without it). Most other stream rankings vary
  strongly between members.
- **Agreement:** fair for zpve, r2 and cv (0.72-0.84), absent for homo, lumo and gap
  (-0.28 to 0.24). The covalent stream matters more under occlusion than its gate
  weight suggests. The gate weights should not be read as stream importance.
- **Faithfulness:** removing IG's top atoms changes predictions 1.6-2.8 times more
  than random removal and 1.3-2.1 times more than heavy-atoms-first at 20%. At 50% it
  ties with heavy-atoms-first. The test removes features by setting them to the IG
  baseline, which favours IG, and measures change, not error.
- **Sanity:** IG passes (0.12-0.25 against randomised models; heavy atoms only -0.01
  to 0.16; reference 0.51 and 0.49). The stream-level checks rest on four items:
  occlusion of a model with random heads resembles the trained model (0.41) more than
  another trained member does (0.23), so that check separates nothing.
- **Completeness:** E1 passed for 95.2%, the others for at least 99.8%; the largest
  gap was 4.2 times its limit.
- **Features:** the MMFF94 charge has the largest attribution share for 8 properties
  (dipole, homo, lumo, gap and the four energies; 12-20%). See the data issue below.
- **Not done:** Shapley values; edge or geometry attributions.

**Known data issue (found 2026-11-28, affects Phases 2-7; kept and reported):** QM9 properties
were computed for neutral molecules, but the formal charges in `gdb9.sdf` give 13,719
of the 73,514 main train, val and test molecules (18.7%) a net charge from -2 to +5
(for example gdb_120377, +2). The features copy the file, so formal charges, MMFF94
charges and the electrostatic term are chemically wrong for at least these molecules.
Targets are not affected. On test, the ensemble's mean standardised MAE is 0.0385 for
these molecules and 0.0284 for the rest (u0 1.85 times); this is a correlation, and
these molecules may be harder for other reasons.

### Phase 8: Size shift (Q3), then optional transfer (Q4)
- [x] S0 on small_test and large_test: accuracy, calibration, uncertainty ranking
- [x] Conformal calibrated on small_cal, tested on both
- [x] Gate and occlusion results on both

S0 gives predicted variance only, no ensemble disagreement. State this.
It also trains on less data than E0, so compare S0 with itself (small vs. large), not
with the ensemble.

**Result (2026-11-29):** `uncertainty/size_shift.py` compares S0 on small_test (3,226
molecules) with large_test (12,000, 9 heavy atoms) and writes
`results/size_shift/small_test_vs_large_test/`. The code was checked on small_val
first. Gate and occlusion use every molecule of both sets. The correlation and mean
columns were added after the test results were seen, to describe the failure. All
tests pass.

| Property | MAE small to large | Large / small | Coverage at 90%, conformal, small to large |
|---|---|---|---|
| dipole (D) | 0.336 to 0.463 | 1.4 | 89.2% to 73.3% |
| homo (eV) | 0.074 to 0.116 | 1.6 | 90.6% to 74.2% |
| lumo (eV) | 0.073 to 0.132 | 1.8 | 90.3% to 64.4% |
| gap (eV) | 0.099 to 0.190 | 1.9 | 90.3% to 64.6% |
| g298 (eV) | 0.026 to 0.104 | 4.1 | 88.6% to 35.9% |
| u0, u298, h298 (eV) | about 0.026 to 0.17 | 6.6-6.7 | about 89% to 8% |
| cv (cal/(mol K)) | 0.080 to 2.30 | 29 | 91.1% to 0.0% |
| polar (a0^3) | 0.191 to 6.69 | 35 | 89.8% to 0.1% |
| zpve (eV) | 0.0069 to 0.308 | 45 | 90.3% to 0.0% |
| r2 (a0^2) | 2.09 to 120 | 57 | 91.0% to 0.0% |

- **Accuracy:** every property is worse on larger molecules but still beats predicting
  the training mean (plus atom reference): 12-60% of that error.
- **Kind of failure:** polar, r2, zpve and cv are under-predicted for essentially every
  molecule (bias equals minus the MAE), and the predicted mean rises by only 38-57% as
  much as the true mean. The four energies are mostly over-predicted. Predictions stay
  correlated with targets (0.98 or more except dipole 0.89 and homo 0.97), so the
  level is wrong more than the ordering.
- **Possible causes, not tested:** zpve, polar and cv are summed over atoms but are
  centred by a constant training mean with no per-element reference, so the sum does
  not extend naturally to more atoms; r2 uses attention pooling, a weighted average.
- **Uncertainty does not warn:** the median sigma is only 1.0-1.3 times larger on
  large_test, and sigma separates large from small molecules poorly (mean AUROC 0.59;
  0.48 for cv). Mean NLL goes from -0.38 to 530.
- **Coverage:** at nominal 90%, the mean over properties falls from 70.2% to 20.0%
  (Gaussian) and from 89.8% to 28.1% (conformal). Conformal calibration on small_cal
  carries no guarantee for large molecules.
- **Ranking errors:** mean Spearman falls from 0.41 to 0.25; it is negative for zpve
  and cv, where removing uncertain molecules does not lower the error.
- **Streams:** gate weights move by at most 0.03 and the occlusion ranking is nearly
  unchanged (rank correlation 0.93), so neither view signals the failure. S0 also puts
  most gate weight on the non-covalent stream, unlike E0-E4.
- **Limits:** one model; one kind of shift (9 heavy atoms); 19.8% of large_test and
  15.8% of small_test have the net-charge data issue.

Optional, only after everything above is written up:
- [ ] T1: fine-tune S0 on large_finetune, stop on large_finetune_val
- [ ] T2: train from scratch on the same data
- [ ] Compare S0, T1, T2 on large_test
- [ ] Coverage with the old calibration vs. recalibrated on large_recal
- [ ] Keep S0's target transform for T1

### Phase 9: Write-up and release
- [ ] A script regenerates every figure and table from saved results
- [ ] Rewrite `README.md`: question, data and splits, method, results, limitations,
      how to reproduce
- [ ] Remove old claims ("attention matches physics", 47% to 24% ablation) unless the
      new tests support them
- [ ] State that the 3/5 subset makes results not directly comparable with published ones
- [ ] Update or remove outdated files in `docs/` and references to ignored files
- [ ] Fresh-clone check of the setup instructions
- [ ] Confirm every method can be explained without notes
- [ ] Delete `implementation_plan.md` and commit

**CV line, once the work is done:**
> Evaluated uncertainty calibration and explanation faithfulness of a multi-stream
> graph neural network for molecular property prediction (QM9), using deep ensembles
> and conformal prediction under distribution shift.

Adjust it to match what was actually completed.

## 6. If time runs short
Cut in this order: transfer (Q4), Shapley, G0, size shift (Q3).
Minimum complete project: Phases 0–7 and 9.

## 7. Run log

| Run | Date | Commit | Epochs | Hours | Best val metric | Notes |
|---|---|---|---|---|---|---|
| E0 | 2026-11-27 | d338d0e | 100 | 1.13 | 0.0373 (epoch 100) | Passed the gate |
| E1 | 2026-11-27 to 28 | d338d0e | 100 | 2.89 | 0.0396 (epoch 99) | Slow epochs in part |
| E2 | 2026-11-28 | d338d0e | 100 | 2.88 | 0.0364 (epoch 99) | Slow epochs in part |
| E3 | 2026-11-28 | d338d0e | 100 | 3.03 | 0.0374 (epoch 100) | Slow throughout |
| E4 | 2026-11-28 | d338d0e | 100 | 3.04 | 0.0388 (epoch 100) | Slow throughout |
| G0 | 2026-11-28 | d338d0e | 100 | 2.58 | 0.0400 (epoch 100) | Equal gate; slow throughout |
| S0 | 2026-11-28 | d338d0e | 100 | 0.85 | 0.0514 (epoch 100) | small_train, small_val |

Hours are summed epoch times. The metric is the mean standardised validation MAE.

## 8. Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-27 | Random 3/5 subset, 70/10/5/15 split | Shorter runs; conformal needs its own set |
| 2026-11-27 | Seven main runs, no leave-one-stream-out | Training budget |
| 2026-11-27 | Manuscript and proposal stay out of the repository | Owner's choice |
| 2026-11-27 | No non-covalent distance cutoff (was 5 Å) | 5 Å drops 15.5% of eligible pairs |
| 2026-11-27 | All non-bonded pairs, not only those with N, O or F | Includes all electrostatic and van der Waals pairs |
| 2026-11-27 | MMFF94 exclusions, charges and parameters | One consistent force field, available in RDKit |
| 2026-11-27 | Exclude 1,819 molecules instead of repairing them | Keep the project simple |
| 2026-11-27 | Non-covalent messages are summed | Lower validation MAE than mean on all 12 properties |
| 2026-11-27 | Sum readout for polar and cv | cv lower on validation; polar a near tie and size-dependent |
| 2026-11-27 | Sum-readout variance is the sum of per-atom variances | Grows with size, like the mean; assumes independent atom errors |
| 2026-11-27 | Learning rate 1e-3 and a 5-epoch ramp into NLL | Lowest validation MAE of the settings compared |
| 2026-11-27 | Keep gradient clip 5 and batch size 64 | Clip 100 was inconsistent; batch 128 was worse |
| 2026-11-27 | 150 epochs for every run | About 11 h in total at 43 s per full epoch |
| 2026-11-27 | 100 epochs instead of 150, before any Phase 5 run | Limited laptop hardware; the aim is to show the method, not the lowest error. The effect on error was not measured |
| 2026-11-28 | Ensemble variance divides the spread of the means by M; NLL is reported in standardised units | Moments of the mixture; comparable across properties and with the training logs |
| 2026-11-28 | A stream is occluded by removing its gate logit before the softmax | The remaining weights renormalise exactly; the gate still reads all four streams |
| 2026-11-28 | IG: midpoint rule, 256 steps doubled to 2048 until each gap is within 5% of the change or 0.01 sd | A 1% limit was too slow on the laptop |
| 2026-11-28 | IG of randomised models on the first 100 of the 500 molecules | Run time |
| 2026-11-28 | Faithfulness also compares with removing heavy atoms first | Tests whether IG adds anything beyond knowing the element |
| 2026-11-28 | Keep the trained models and report the `gdb9.sdf` charge issue instead of repairing it (owner's choice) | The aim is to show the method; a repair needs a new cache, seven retrained runs (16 h before) and new evaluation |
| 2026-11-29 | Size-shift gate and occlusion use all molecules of both sets, not a sample | Only forward passes are needed |
