# QE-GNN: when can a molecular property model be trusted?

A multi-stream graph neural network that predicts 12 quantum-chemical properties of
small molecules ([QM9](https://doi.org/10.1038/sdata.2014.22)), built to test three
things about it:

1. Are its **uncertainty estimates** calibrated and useful?
2. Are its **explanations** faithful and stable?
3. What breaks when it meets **larger molecules** than it was trained on?

The aim is a careful evaluation, not a benchmark record. Several answers are negative.

## Findings

| Question | Answer |
|---|---|
| Are single models calibrated? | No. Their 90% intervals contain 76.7% of test targets |
| Do ensembles and conformal calibration help? | Yes. A 5-model ensemble lowers error by 13-43%; split conformal gives 90.0% coverage |
| Do the fusion gate's weights show which input stream matters? | Not reliably. They agree only partly with occlusion and change between training seeds |
| Do Integrated Gradients find atoms that matter? | Better than random and than "heavy atoms first", but two trained models agree only moderately |
| Does it work as well on larger molecules? | No. Trained on up to 8 heavy atoms, errors on 9 grow 1.4 to 57 times |
| Does it know when it fails? | No. Its predicted uncertainty rises only 1.0-1.3 times, and 90% conformal intervals cover 28% |

## Model

```mermaid
flowchart LR
    Mol["Molecule<br/>20 atom features, 3D geometry"] --> Cov["Covalent<br/>bonded pairs"]
    Mol --> Conj["Conjugation<br/>conjugated bonds"]
    Mol --> Ncov["Non-covalent<br/>MMFF94 pair terms"]
    Mol --> Geom["Geometry<br/>pairs within 5 A"]

    Cov --> Gate["Fusion gate<br/>weights per atom and property"]
    Conj --> Gate
    Ncov --> Gate
    Geom --> Gate

    Gate --> Sum["Sum over atoms<br/>polar, zpve, u0, u298, h298, g298, cv"]
    Gate --> Pool["Attention pooling<br/>dipole, homo, lumo, gap, r2"]

    Sum --> Out["Mean and variance"]
    Pool --> Out
```

Each stream is three GINEConv layers over its own set of edges. A gate conditioned on
the property mixes the four atom vectors, and every property gets a predicted mean and
variance (Gaussian likelihood). 613,149 parameters. The question behind the design was
whether the gate's weights can be read as "which physics matters" for a property. The
tests below say they cannot be trusted for that.

## Data and splits

128,972 of QM9's 130,791 molecules (the rest fail RDKit sanitization).

| Split | Train | Validation | Conformal calibration | Test |
|---|---|---|---|---|
| Main: random 3/5 of the molecules | 54,168 | 7,738 | 3,869 | 11,608 |
| Size shift: at most 8 heavy atoms | 15,057 | 2,151 | 1,076 | 3,226, and 12,000 with 9 heavy atoms |

> [!IMPORTANT]
> The 3/5 subset and the separate calibration set mean these numbers are **not directly
> comparable** with published 110k/10k/10k QM9 results.

Seven models, 100 epochs each: five seeds of the full model (E0-E4), one with equal
stream weights (G0) and one trained on small molecules (S0). Settings were chosen on
validation; test sets were used for evaluation only.

## Results

### Accuracy (test, mean absolute error)

| Property | Single model (mean of 5) | Ensemble of 5 | Equal gate (one run) |
|---|---|---|---|
| dipole (D) | 0.150 | 0.115 | 0.172 |
| polar (a0³) | 0.181 | 0.150 | 0.175 |
| homo (eV) | 0.0633 | 0.0551 | 0.0673 |
| lumo (eV) | 0.0603 | 0.0514 | 0.0638 |
| gap (eV) | 0.0849 | 0.0738 | 0.0895 |
| r2 (a0²) | 1.55 | 0.88 | 2.26 |
| zpve (eV) | 0.0040 | 0.0027 | 0.0038 |
| u0 (eV) | 0.0200 | 0.0159 | 0.0198 |
| u298 (eV) | 0.0203 | 0.0162 | 0.0200 |
| h298 (eV) | 0.0202 | 0.0161 | 0.0200 |
| g298 (eV) | 0.0204 | 0.0164 | 0.0202 |
| cv (cal/mol·K) | 0.064 | 0.052 | 0.059 |

The equal-gate model is one run, so its differences are indicative only.
Details: [training runs](results/training/summary.md).

### 1. Uncertainty

| Mean over 12 properties, test | Single model | Ensemble |
|---|---|---|
| Negative log-likelihood (standardised, lower is better) | -1.82 | -2.46 |
| Coverage of the 90% interval, Gaussian | 76.7% | 94.1% |
| Coverage of the 90% interval, conformal | 90.2% | 90.0% |
| Rank correlation of uncertainty with error | 0.41 | 0.44 |
| Error left after removing the 50% most uncertain (removal by true error: 28%) | 59% | 56% |

- Single models are overconfident; the ensemble is mostly too cautious.
- Conformal calibration fixes coverage on average, not for each molecule. At 90%, the
  ensemble's intervals are 17-42% narrower than a single model's.
- Uncertainty ranks errors only moderately.

![Reliability on the test set](results/uncertainty/test/reliability.png)

Details: [uncertainty tables](results/uncertainty/test/summary.md).

### 2. Explanations (500 test molecules, 5 models)

| Test, mean over 12 properties | Result |
|---|---|
| Do gate weights and occlusion rank the streams alike? (rank correlation per molecule) | 0.40 |
| Agreement between seeds: gate / occlusion (streams), Integrated Gradients (atoms) | 0.37 / 0.23 / 0.51 |
| Prediction change after removing 20% of atoms: IG-ranked / random / heavy atoms first | 0.89 / 0.39 / 0.57 |
| IG rank correlation with a randomised model (with another trained model) | 0.12 (0.51) |

- **The fusion gate is not a reliable explanation.** It does not agree with occlusion
  for HOMO, LUMO and gap, and its weights change between seeds.
- **Integrated Gradients does better** on these tests. The removal test uses the same
  baseline as IG, which favours it, and at 50% removed it only ties with heavy atoms
  first.
- One stream-level result holds in all five models: `r2` depends mainly on the
  non-covalent stream.

![Faithfulness test](results/xai/test/faithfulness.png)

Details: [explanation tables](results/xai/test/summary.md) and
[atom maps](results/xai/test/atom_maps.png).

### 3. Size shift (one model trained on at most 8 heavy atoms)

| Mean over 12 properties | Small test (3,226) | 9 heavy atoms (12,000) |
|---|---|---|
| Coverage of the 90% interval, Gaussian | 70.2% | 20.0% |
| Coverage of the 90% interval, conformal (calibrated on small molecules) | 89.8% | 28.1% |
| Rank correlation of uncertainty with error | 0.41 | 0.25 |

- Errors grow 1.4-1.9 times for dipole and orbital energies, 4-7 times for the total
  energies and 29-57 times for `cv`, `polar`, `zpve` and `r2`.
- Those last four are under-predicted for essentially every molecule, although
  predictions stay highly correlated with the true values.
- Neither the predicted uncertainty nor the gate weights signal the failure.
- **Untested explanation:** `cv`, `polar` and `zpve` are summed over atoms but centred
  by a constant training mean, and `r2` uses an averaging readout. Neither may extend
  well to larger molecules.

![Reliability under size shift](results/size_shift/small_test_vs_large_test/reliability.png)

Details: [size-shift tables](results/size_shift/small_test_vs_large_test/summary.md).

## Limitations

- **Known data issue:** QM9 properties were computed for neutral molecules, but the
  formal charges in `gdb9.sdf` give 18.7% of the main split's train, validation and test
  molecules a net charge. Input charges and electrostatic features copy them; targets
  are unaffected. Test error is 36% higher on those molecules (a correlation, not a
  proven cause). Found after training; reported, not repaired
  ([counts](results/data_check/summary.md)).
- One dataset and one kind of shift. G0 and S0 are single runs.
- A switched-off stream is an input the model never saw in training; Integrated
  Gradients covers atom features only, from an all-zero baseline.
- Training stopped at 100 epochs on a laptop GPU, and transfer learning was not tried.

Full definitions: [`docs/METHODS.md`](docs/METHODS.md). Why choices were made:
[`docs/DECISIONS.md`](docs/DECISIONS.md).

## Reproduce

Tested on Windows 11 with an RTX 3050 laptop GPU (4 GB). Run everything from the
project root.

```bash
conda env create -f environment.yml
conda activate qe_gnn
python -m unittest discover -s tests
```

**1. Data** (downloads QM9 on first use; the split files are already committed):

```bash
python data/build_cache.py    # data/cache/qm9_features.pt, about 1.2 GB
```

**2. Train** (16.4 hours in total on the laptop; one run took 0.9 to 3 hours):

```bash
python training/train.py --config configs/main.yaml --seed 0 --overwrite   # also seeds 1-4
python training/train.py --config configs/gate_equal.yaml --seed 0 --overwrite
python training/train.py --config configs/size.yaml --seed 0 --overwrite
```

`--overwrite` is needed because this repository holds the logs of the original runs,
which it replaces. To continue an interrupted run, use `--resume` instead. Settings are
in `configs/` and can be overridden, for example `--set train.epochs=5`.

**3. Evaluate**

```bash
python training/evaluate.py results/main_seed0 results/main_seed1 results/main_seed2 results/main_seed3 results/main_seed4 results/gate_equal_seed0 --sets val cal test
python training/evaluate.py results/size_seed0 --sets small_val small_cal small_test large_test
python xai/run.py             # explanations, about 75 minutes
```

**4. Tables and figures**

```bash
python make_report.py
```

It regenerates `results/` and lists any part it had to skip. Checkpoints, predictions
and raw explanations are not committed, so a fresh clone can rebuild only the training
tables (and, after step 1, the data check) until steps 2-3 are done. A retrained model
will not match exactly, because GPU training is not deterministic.

Optional, the short validation comparisons behind the settings. Their results are
committed; to run them again, first delete `results/design_comparison/` and the
`results/tune_*` folders.

```bash
python training/compare_design.py --seeds 0 1
python training/tune_stability.py --seeds 0 1
```

## Layout

```text
configs/       base.yaml and one file per run type
data/          splits, targets, features, cache, dataset, data check
splits/        committed split indices
model/         the four-stream network, fusion gate and readouts
training/      training, evaluation, comparisons, training tables
uncertainty/   ensemble, conformal calibration, metrics, size shift
xai/           gate, occlusion, Integrated Gradients, checks, atom maps
tests/         unit tests
results/       logs, tables and figures
docs/          methods and decisions
```
