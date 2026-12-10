# QE-GNN: Quantum Edge Graph Neural Network

A multi-task graph neural network that predicts 12 quantum-chemical properties of small molecules from [QM9](https://doi.org/10.1038/sdata.2014.22).

Instead of just testing accuracy, this project checks three practical questions:
1. Are the **uncertainty estimates** calibrated and useful?
2. Are the **explanations** faithful and consistent across runs?
3. What happens when the model sees **larger molecules** than it trained on?

Several of the answers are negative.

## Main Findings

| Question | What we found |
|---|---|
| Are single models well calibrated? | No. Their 90% intervals only cover 76.7% of test values. |
| Do ensembles and conformal calibration help? | Yes. A 5-model ensemble cuts error by 13–43%, and split conformal calibration gives 90.0% coverage. |
| Do the gate weights show which physics matters? | Not reliably. They only partly match stream occlusion and change between random seeds. |
| Does Integrated Gradients find important atoms? | Better than random or heavy-atoms-first, though two trained seeds only agree moderately. |
| Does it handle larger molecules? | No. Trained on up to 8 heavy atoms, errors on 9 heavy atoms jump 1.4 to 57 times. |
| Does it warn you when it fails? | No. Predicted uncertainty only rises 1.0–1.3 times, and 90% conformal coverage drops to 28.1%. |

## How the Model Works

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

Each of the four edge streams runs 3 `GINEConv` layers on its own edges. A gate mixes the four atom vectors for each property, and each output head predicts a mean and variance (Gaussian likelihood, 613,149 parameters total).

The original idea was to read the gate weights as "which type of interaction matters" for each property. Our tests show the weights are not stable enough for that.

## Data and Splits

We use 128,972 of QM9's 130,791 molecules (the other 1,819 fail RDKit sanitization).

| Split | Train | Val | Calibration | Test |
|---|---|---|---|---|
| Main (random 3/5 of molecules) | 54,168 | 7,738 | 3,869 | 11,608 |
| Size shift ($\le 8$ heavy atoms) | 15,057 | 2,151 | 1,076 | 3,226 small, 12,000 with 9 heavy atoms |

> [!IMPORTANT]
> Because of the 3/5 subset and extra calibration split, these numbers cannot be compared directly with standard 110k/10k/10k QM9 results.

We trained seven runs (100 epochs each, settings picked on validation only):
- **`E0`–`E4` (5 seeds of the main model):** evaluated individually as "single models" and combined into a 5-model ensemble for accuracy, uncertainty, and seed-stability tests.
- **`G0` (1 run, equal gate):** fixes all four stream weights to `0.25` to test whether the learned gate improves predictions.
- **`S0` (1 run, size shift):** trained only on molecules with $\le 8$ heavy atoms to test how the model behaves on 9-heavy-atom molecules.

## Results

### Accuracy (test MAE)

| Property | Single model (mean of 5) | 5-model ensemble | Equal gate (1 run) |
|---|---|---|---|
| `dipole` (D) | 0.150 | 0.115 | 0.172 |
| `polar` ($a_0^3$) | 0.181 | 0.150 | 0.175 |
| `homo` (eV) | 0.0633 | 0.0551 | 0.0673 |
| `lumo` (eV) | 0.0603 | 0.0514 | 0.0638 |
| `gap` (eV) | 0.0849 | 0.0738 | 0.0895 |
| `r2` ($a_0^2$) | 1.55 | 0.88 | 2.26 |
| `zpve` (eV) | 0.0040 | 0.0027 | 0.0038 |
| `u0` (eV) | 0.0200 | 0.0159 | 0.0198 |
| `u298` (eV) | 0.0203 | 0.0162 | 0.0200 |
| `h298` (eV) | 0.0202 | 0.0161 | 0.0200 |
| `g298` (eV) | 0.0204 | 0.0164 | 0.0202 |
| `cv` (cal/mol·K) | 0.064 | 0.052 | 0.059 |

Full training numbers: [training summary](results/training/summary.md).

### 1. Uncertainty

| Metric (mean across 12 properties, test) | Single model | Ensemble |
|---|---|---|
| Standardised NLL (lower is better) | -1.82 | -2.46 |
| 90% interval coverage, Gaussian | 76.7% | 94.1% |
| 90% interval coverage, Conformal | 90.2% | 90.0% |
| Rank correlation of uncertainty with error | 0.41 | 0.44 |
| Error left after dropping top 50% uncertain (oracle: 28%) | 59% | 56% |

- **Before calibration (raw Gaussian range):** When a single model gives a 90% confidence range, only **76.7%** of true test values actually land inside it (the range is too narrow). Combining all 5 models catches **94.1%** (slightly more cautious than needed).
- **After conformal calibration:** We use the `cal` split to stretch or shrink the range so it hits 90% on practice data. On the test set, both land right on target (**90.2%** single, **90.0%** ensemble). At that same 90% coverage, the ensemble's range is **17–42% tighter** than a single model's.
- **Can uncertainty spot big mistakes?** Only moderately. Dropping the 50% most uncertain molecules still leaves 56–59% of the error (compared to 28% if you could drop the true largest errors).

![Reliability on the test set](results/uncertainty/test/reliability.png)

More details: [uncertainty summary](results/uncertainty/test/summary.md).

### 2. Explanations (500 test molecules, 5 models)

| Check (mean across 12 properties) | Result |
|---|---|
| Gate vs. occlusion stream rank correlation (per molecule) | 0.40 |
| Agreement between seeds: gate / occlusion (streams), IG (atoms) | 0.37 / 0.23 / 0.51 |
| Prediction change after removing 20% of atoms: IG / random / heavy first | 0.89 / 0.39 / 0.57 |
| IG correlation with a randomised model (vs. another trained model) | 0.12 (0.51) |

- **Gate weights are not reliable explanations.** They disagree with occlusion on `homo`, `lumo`, and `gap`, and shift across random seeds.
- **Integrated Gradients (IG)** does better than random or heavy-atoms-first at 20% removal, though at 50% removal it ties with heavy-atoms-first.
- One result held across all 5 seeds: `r2` depends mostly on the non-covalent stream.

![Faithfulness test](results/xai/test/faithfulness.png)

More details: [XAI summary](results/xai/test/summary.md) and [atom maps](results/xai/test/atom_maps.png).

### 3. Size Shift (trained on $\le 8$ heavy atoms)

| Metric (mean across 12 properties) | Small test (3,226) | 9 heavy atoms (12,000) |
|---|---|---|
| 90% interval coverage, Gaussian | 70.2% | 20.0% |
| 90% interval coverage, Conformal (calibrated on small) | 89.8% | 28.1% |
| Rank correlation of uncertainty with error | 0.41 | 0.25 |

- Errors grow 1.4–1.9× for `dipole`, `homo`, `lumo`, and `gap`; 4–7× for total energies; and 29–57× for `cv`, `polar`, `zpve`, and `r2`.
- Those last four are under-predicted for almost every molecule, even though predictions still correlate strongly with true values.
- Neither the predicted variance nor the gate weights signal that the model is failing.
- Likely cause: `cv`, `polar`, and `zpve` sum over atoms but subtract a constant small-molecule mean, and `r2` uses an averaging readout.

![Reliability under size shift](results/size_shift/small_test_vs_large_test/reliability.png)

More details: [size-shift summary](results/size_shift/small_test_vs_large_test/summary.md).

## Limitations

- **Net-charge issue in `gdb9.sdf`:** Formal charges in `gdb9.sdf` give 18.7% of main-split molecules a non-zero net charge, even though QM9 targets are for neutral molecules. Test error is 36% higher on those molecules ([counts](results/data_check/summary.md)). Found after training and left as-is.
- Tested on one dataset (QM9) and one type of shift; `G0` and `S0` are single runs.
- Zeroing out a stream during occlusion creates an input the model never saw in training; IG only covers node features from a zero baseline.
- Trained for 100 epochs on a laptop GPU without fine-tuning on larger molecules.

Full method details: [`docs/METHODS.md`](docs/METHODS.md).

## How to Run

Tested on Windows 11 with an RTX 3050 laptop GPU (4 GB). Run everything from the repo root.

```bash
conda env create -f environment.yml
conda activate qe_gnn
python -m unittest discover -s tests
```

1. **Build the data cache** (downloads QM9 on first run; split files are already included):

```bash
python data/build_cache.py    # creates data/cache/qm9_features.pt (~1.2 GB)
```

2. **Train** (16.4 hours total on a laptop GPU; 0.9–3 hours per run):

```bash
python training/train.py --config configs/main.yaml --seed 0 --overwrite   # seeds 0-4
python training/train.py --config configs/gate_equal.yaml --seed 0 --overwrite
python training/train.py --config configs/size.yaml --seed 0 --overwrite
```

Use `--resume` instead of `--overwrite` to continue an interrupted run.

3. **Evaluate**:

```bash
python training/evaluate.py results/main_seed0 results/main_seed1 results/main_seed2 results/main_seed3 results/main_seed4 results/gate_equal_seed0 --sets val cal test
python training/evaluate.py results/size_seed0 --sets small_val small_cal small_test large_test
python xai/run.py             # ~75 minutes
```

4. **Rebuild tables and plots**:

```bash
python make_report.py
```

Checkpoints and raw predictions are not committed, so a fresh clone can only rebuild training summary tables until steps 1–3 are run.

## Folder Structure

```text
configs/       YAML config files for each run
data/          splits, targets, features, cache builder, dataset loader
splits/        saved split indices
model/         4-stream network, fusion gate, readouts
training/      training, evaluation, and summary scripts
uncertainty/   ensemble, conformal calibration, metrics, size shift
xai/           gate, occlusion, Integrated Gradients, atom maps
tests/         unit tests
results/       logs, tables, and plots
```
