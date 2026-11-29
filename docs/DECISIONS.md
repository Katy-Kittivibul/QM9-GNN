# Decisions and project history

Choices made during the project, in order, with their reasons. Where a later row
replaces an earlier one, the later row holds.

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
| 2026-11-29 | Optional transfer learning (T1, T2) not done | Lowest priority in the plan; the project is complete without it |
| 2026-11-29 | Replace the prototype's documents with `METHODS.md` and this file | They described three streams, other features and another loss |
| 2026-11-29 | `data/qm9.py` adds the unreadable entries to the loader's skip list | A fresh install could not process QM9; the old environment had a hand-edited package |
| 2026-11-29 | The environment file uses OpenBLAS instead of MKL | With MKL a fresh install stopped on a clash of two OpenMP runtimes |

## Checks and events worth knowing

- **Rework.** The project was rebuilt from a prototype with known faults: attached
  hydrogens were counted wrongly, molecules were rebuilt without formal charges,
  preprocessing replaced failures with zeros, "non-covalent" edges ignored distance,
  energies were mislabelled, and atom maps showed the wrong molecules. None of its
  results are used.
- **Training freeze.** All seven runs use commit `d338d0e` (tag `training-freeze`).
  After training, each run's configuration, checkpoint, target scaling and logged
  validation error were checked against each other.
- **Speed.** The same full epoch took about 40 s to 120 s on the laptop; a power or
  performance mode is suspected but was not established.
- **Test discipline.** Settings were chosen on validation. The explanation limits and
  the size-shift code were set using validation molecules. In Phase 8 the correlation
  and mean-prediction columns were added after the test results had been seen.
- **Fresh-install check (2026-11-29).** The seven runs were trained in an environment
  with `KMP_DUPLICATE_LIB_OK=TRUE`, which silences the OpenMP clash and which its
  maker calls unsafe. In a new environment without it (OpenBLAS), the processed QM9
  data, the feature cache and the split files were identical to the originals, and the
  predictions of E0 (test) and S0 (large_test) matched the saved ones within 3e-6
  standard deviations. Training itself was only tried for one short epoch.
- **Molecule ids.** An evaluation-time fault shifted stored molecule ids during
  batching; it was found by a test and fixed. Training never read them.
