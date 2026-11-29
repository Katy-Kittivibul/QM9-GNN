# QE-GNN — Quantum Edge Graph Neural Network

> **Can a Graph Neural Network learn *which physics* matters for each quantum property — and know when it's unsure?**

**QE-GNN** is a multi-task, probabilistic Graph Neural Network for predicting **12 quantum-chemical properties** on the **QM9** dataset. Instead of feeding a single undifferentiated molecular graph into a black-box encoder, QE-GNN splits atomic interactions into **four physically distinct edge streams** and fuses them through a **property-conditioned attention gate** (`OrbitalFusionGate`).

Each prediction head outputs both a **mean ($\mu$)** and a **variance ($\sigma^2$)**, laying the groundwork for calibrated uncertainty quantification and faithful, testable explanations.

---

## Core Idea: Four Streams of Molecular Physics

Most molecular GNNs mix bonded chemistry, $\pi$-conjugation, long-range electrostatics, and 3D geometry into a single message-passing graph. QE-GNN separates them into four specialized `GINEConv` streams:

| Stream | What It Captures | Edges / Features | Physical Intuition |
|---|---|---|---|
| **1. Covalent** | Chemical bonds | Bonded pairs (9 features) | Bond order, aromaticity, ring membership, conjugation |
| **2. Conjugation** | $\pi$-electron delocalization | Conjugated bonds (5 features) | Frontier orbitals (HOMO/LUMO/gap) live on conjugated $\pi$-systems *(includes a cumulene correction so perpendicular allene $\pi$-bonds aren't falsely linked)* |
| **3. Non-Covalent** | Through-space forces | All pairs $\ge 3$ bonds apart (14 features + 48-dim RBF) | MMFF94 electrostatics ($1\text{-}4$ scaled by $0.75$), buffered 14-7 van der Waals, and H-bond candidates |
| **4. Geometry** | 3D spatial structure | All pairs within $5\text{ \AA}$ (32-dim RBF + cosine cutoff) | Spatial extent ($R^2$), dipole geometry, and steric packing |

For each of the 12 target properties, the **Orbital Fusion Gate** computes per-atom attention weights $\alpha \in \mathbb{R}^{12 \times N \times 4}$ across the four streams, followed by a property-appropriate readout:
- **Sum readout** (`zpve`, `u0`, `u298`, `h298`, `g298`, `polar`, `cv`) — per-atom contributions for properties that scale with molecule size. The four total energies (`u0`, `u298`, `h298`, `g298`) are predicted as residuals over a per-element linear energy reference.
- **Attention pooling** (`dipole`, `homo`, `lumo`, `gap`, `r2`) — one pooled molecule vector per property.

---

## Architecture

```mermaid
flowchart LR
    Mol["QM9 Molecule<br/>(20 node features + 3D coords)"] --> Cov["Covalent Stream<br/>(GINEConv x3)"]
    Mol --> Conj["Conjugation Stream<br/>(GINEConv x3)"]
    Mol --> Ncov["Non-Covalent Stream<br/>(MMFF94 + 48 RBF, GINEConv x3)"]
    Mol --> Geom["Geometry Stream<br/>(0-5 A, 32 RBF, GINEConv x3)"]

    Cov --> Gate["OrbitalFusionGate<br/>(per-property attention alpha)"]
    Conj --> Gate
    Ncov --> Gate
    Geom --> Gate

    Gate --> Norm["LayerNorm"]
    Norm --> Sum["SumHead<br/>(sum over atoms)"]
    Norm --> Pool["AttentionPool + GraphHead<br/>(pooled)"]

    Sum --> Out["12 Predictions: (mean, variance)"]
    Pool --> Out
```

---

## Research Goals & Project Status

This repository is undergoing a structured rework centered on **trustworthy ML for molecules**:

1. **Calibrated Uncertainty:** Are predicted variances useful and well-calibrated (NLL, coverage, selective prediction, and split conformal calibration)?
2. **Faithful Explanations:** Do the fusion gate's stream weights agree with occlusion tests, Integrated Gradients, randomization sanity checks, and multi-seed stability?
3. **Size-Shift Robustness:** What breaks when a model trained on small molecules ($\le 8$ heavy atoms) is evaluated on larger ones ($9$ heavy atoms)?

### Current Progress

| Phase | Scope | Status |
|---|---|---|
| **0. Setup** | Reproducible `environment.yml`, clean repo layout, legacy archive | Done |
| **1. Splits & Targets** | Deterministic `main` and `size` splits; per-element energy reference + standardization | Done |
| **2. Features & Cache** | 128,972 sanitized QM9 molecules cached with MMFF94 non-covalent edges & cumulene fix | Done |
| **3. Model & Loss** | Probabilistic `QEGNN` (613k params), radial bases, Gaussian NLL + MSE warm-up, design comparison | Done |
| **4. Training Pipeline** | YAML configs, resuming, checkpointing by validation MAE, settings chosen on validation | Done |
| **5. Training Runs** | Five main seeds (`E0–E4`), equal-gate baseline (`G0`), size-shift model (`S0`) | Done |
| **6. Uncertainty** | Ensemble, calibration, sharpness, selective prediction, split conformal | Done |
| **7. Explainability** | Gate weights, occlusion, Integrated Gradients, sanity and stability checks | Done |
| **8. Size Shift** | `S0` on small and large molecules (optional transfer not done) | Done |
| **9. Write-up** | Final results, limitations, reproduction check | Next |

### Uncertainty Results (test set, 11,608 molecules)

| Mean over 12 properties | Single model (average of 5) | Ensemble of 5 |
|---|---|---|
| Negative log-likelihood (standardised, lower is better) | -1.82 | -2.46 |
| Coverage of the 90% interval, Gaussian | 76.7% | 94.1% |
| Coverage of the 90% interval, after conformal | 90.2% | 90.0% |
| Error left after removing the 50% most uncertain | 59% | 56% |

Single models are overconfident, the ensemble is mostly too cautious, and split conformal calibration brings both close to the nominal level (an average guarantee, not one per molecule). Per-property tables and figures: [`results/uncertainty/test/`](results/uncertainty/test/summary.md).

### Explanation Results (500 test molecules, 5 models)

| Test (mean over 12 properties) | Result |
|---|---|
| Do gate weights and occlusion rank the streams alike? (rank correlation per molecule) | 0.40 |
| Agreement between seeds: gate / occlusion (streams), Integrated Gradients (atoms) | 0.37 / 0.23 / 0.51 |
| Prediction change after removing 20% of atoms: IG-ranked / random / heavy atoms first | 0.89 / 0.39 / 0.57 |
| IG rank correlation with a randomised model (with another trained model) | 0.12 (0.51) |

- **The fusion gate is not a reliable explanation.** It agrees only partly with occlusion (not at all for HOMO, LUMO and gap), and its stream weights change between training seeds.
- **Integrated Gradients passes the tests used here** better than the stream-level views, but two trained models still agree only moderately on which atoms matter.
- One stream-level finding holds in all five models: `r2` depends mainly on the non-covalent stream.

Limits: a switched-off stream is an input the model never trained on; Integrated Gradients covers node features only, from a zero baseline; the removal test uses that same baseline, which favours it. Tables and figures: [`results/xai/test/`](results/xai/test/summary.md).

![Faithfulness test](results/xai/test/faithfulness.png)

### Size-Shift Results (one model trained on at most 8 heavy atoms)

| Mean over 12 properties | Small test (3,226) | 9 heavy atoms (12,000) |
|---|---|---|
| Coverage of the 90% interval, Gaussian | 70.2% | 20.0% |
| Coverage of the 90% interval, conformal (calibrated on small molecules) | 89.8% | 28.1% |
| Rank correlation of uncertainty with error | 0.41 | 0.25 |

- **Errors grow sharply with one more heavy atom:** 1.4-1.9 times for dipole and orbital energies, 4-7 times for the total energies, and 29-57 times for `cv`, `polar`, `zpve` and `r2`.
- **The last four are under-predicted for essentially every molecule,** although predictions stay highly correlated with the true values.
- **The model does not know it is failing:** its median predicted sigma rises by only 1.0-1.3 times, and the gate weights barely change.
- **Conformal calibration does not transfer:** its guarantee needs calibration and test molecules to be alike.

Tables and figures: [`results/size_shift/`](results/size_shift/small_test_vs_large_test/summary.md).

![Reliability under size shift](results/size_shift/small_test_vs_large_test/reliability.png)

### Known Data Issue

The formal charges in `gdb9.sdf` give about 19% of the molecules used a non-zero net charge, although QM9 properties were computed for neutral molecules. The input features (formal charge, MMFF94 charges, electrostatic term) copy these charges, so they are wrong for those molecules; targets are unaffected. Test error is higher on them (ensemble mean standardised MAE 0.039 against 0.028). It was found after training; the models are kept and the issue is reported rather than repaired.

---

## Dataset & Splits

- **Eligible molecules:** **128,972** of 130,791 QM9 molecules. The remaining 1,819 (1.4%) are excluded because `gdb9.sdf` assigns a carbon atom a total bond order above 4, causing RDKit sanitization to fail.
- **Main split (`splits/main.json`):** A random 3/5 subset (77,383 molecules, seed `42`) partitioned into **70% train** (54,168) / **10% val** (7,738) / **5% conformal cal** (3,869) / **15% test** (11,608).
- **Size-shift split (`splits/size.json`):** Trains, validates and calibrates on molecules with $\le 8$ heavy atoms, then tests on both small molecules (3,226) and $9$-heavy-atom molecules (12,000).

> [!IMPORTANT]
> Because the main split uses a 3/5 subset with a dedicated conformal calibration split, results from this setup are **not directly comparable** to published 110k/10k/10k QM9 benchmark numbers.

---

## Quickstart

### 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate qe_gnn
```

*(Built for Python 3.11, PyTorch 2.11 + CUDA 12.8, PyTorch Geometric 2.7, and RDKit 2026.03.1. On Windows, always import `torch` before `numpy` or `rdkit`.)*

### 2. Run the Test Suite

```bash
python -m unittest discover -s tests
```

### 3. Build Splits & Feature Cache

```bash
python data/make_splits.py    # generates splits/main.json, size.json, eligibility.json
python data/build_cache.py    # builds data/cache/qm9_features.pt (~1.2 GB, ~3 min)
```

### 4. Train

```bash
python training/train.py --config configs/main.yaml --seed 0
python training/train.py --config configs/main.yaml --seed 0 --resume   # after an interruption
```

| Config | Runs | What it is |
|---|---|---|
| `configs/main.yaml` | seeds 0–4 (`E0–E4`) | Full model on the main split |
| `configs/gate_equal.yaml` | seed 0 (`G0`) | Equal-weight gate |
| `configs/size.yaml` | seed 0 (`S0`) | Full model on the size-shift split |
| `configs/debug.yaml` | any | Short run on 5,000 molecules |

- Defaults are in `configs/base.yaml`: 100 epochs, batch size 64, learning rate 1e-3 with warm-up and cosine decay, 5 MSE epochs followed by a 5-epoch ramp into the Gaussian NLL. Override any value with `--set train.epochs=5`.
- Each run writes `results/<run_name>_seed<seed>/` with `config.yaml`, `log.csv`, `last.pt` and `best.pt` (lowest mean standardised validation MAE). Checkpoints are not committed.
- An existing run folder is only replaced with `--overwrite`. `--stop-after N` ends a session early.
- On an RTX 3050 laptop GPU a full main-split epoch took about 40 s at full speed and up to about 120 s when the machine slowed down. The seven runs took 16.4 h in total.

### 5. Evaluate Uncertainty

```bash
python training/evaluate.py results/main_seed0 results/main_seed1 results/main_seed2 results/main_seed3 results/main_seed4 results/gate_equal_seed0 --sets val cal test
python uncertainty/report.py    # calibrate on cal, report on test
```

`evaluate.py` needs each run's `best.pt`, so train the runs first.

### 6. Explain the Predictions

```bash
python xai/run.py       # 500 test molecules, E0-E4; about 75 minutes on the laptop GPU
python xai/report.py    # tables, figures and atom maps
```

`run.py` skips models it has already finished.

### 7. Size Shift

```bash
python training/evaluate.py results/size_seed0 --sets small_val small_cal small_test large_test
python uncertainty/size_shift.py
```

### 8. Reproduce the Validation Comparisons (optional)

```bash
python training/compare_design.py --seeds 0 1    # aggregation and readout choices
python training/tune_stability.py --seeds 0 1    # learning rate, clipping, loss ramp, batch size
```

---

## Repository Layout

```text
├── configs/                # base.yaml and one file per run type
├── data/
│   ├── make_splits.py      # Deterministic main & size-shift splits
│   ├── targets.py          # Per-element energy reference & standardization
│   ├── features.py         # Node + 4-stream edge feature extraction (MMFF94, cumulene fix)
│   ├── build_cache.py      # Builds unified molecular graph cache
│   └── dataset.py          # PyG Dataset wrapper & split loader
├── model/
│   ├── qe_gnn.py           # Main 4-stream probabilistic QEGNN model
│   ├── gineconv_stream.py  # 3-layer GINEConv message-passing stream
│   ├── orbital_fusion_gate.py # Property-conditioned stream attention gate
│   ├── radial.py           # Gaussian radial basis + cosine cutoff
│   └── readout.py          # SumHead & AttentionalAggregation GraphHead
├── training/
│   ├── train.py            # Config-driven training with checkpoints and resume
│   ├── evaluate.py         # Saves per-molecule predictions of trained runs
│   ├── config.py           # YAML configs with inheritance and overrides
│   ├── losses.py           # Gaussian NLL, MSE warm-up and ramp
│   ├── compare_design.py   # Validation comparison of aggregation & readout choices
│   └── tune_stability.py   # Validation comparison of training settings
├── uncertainty/
│   ├── ensemble.py         # Mean and variance of the deep ensemble
│   ├── conformal.py        # Split conformal quantiles
│   ├── metrics.py          # NLL, coverage, rank correlation, selective error
│   ├── report.py           # Tables and figures
│   └── size_shift.py       # S0 on small and large molecules
├── xai/
│   ├── gate.py             # Gate weights per molecule
│   ├── occlusion.py        # Predictions with one stream switched off
│   ├── integrated_gradients.py # Node-feature attributions with a completeness check
│   ├── tests.py            # Faithfulness, randomisation and rank-correlation checks
│   ├── run.py              # Computes all explanations
│   ├── report.py           # Tables and figures
│   └── atom_maps.py        # Attributions drawn on the molecule
├── tests/                  # Unit tests (splits, targets, features, dataset, model, training, uncertainty, xai)
├── splits/                 # Committed split index JSONs
├── results/                # Saved experiment outputs
└── docs/                   # Design notes & architecture documentation
```

---

## Further Reading

- [`implementation_plan.md`](implementation_plan.md) — detailed phase-by-phase plan, design decisions, and experiment logs
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/CALCULATION.md`](docs/CALCULATION.md) — notes on the earlier prototype. They are out of date (for example three streams and the old features); the current definitions are in `implementation_plan.md` (sections 3.5–3.7) and the code.
