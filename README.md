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
- **Sum readout** (`zpve`, `u0`, `u298`, `h298`, `g298`, `polar`, `cv`) — extensive properties that scale with molecule size, predicted as residuals over a per-element linear energy reference.
- **Attention pooling** (`dipole`, `homo`, `lumo`, `gap`, `r2`) — intensive or spatially localized properties.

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
    Norm --> Sum["SumHead<br/>(extensive properties)"]
    Norm --> Pool["AttentionPool + GraphHead<br/>(intensive properties)"]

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
| **4. Training Pipeline** | YAML configs, resuming, checkpointing by validation MAE | In Progress |
| **5–8. Experiments** | Ensemble (`E0–E4`), equal-gate baseline (`G0`), size-shift (`S0`), conformal & XAI evaluation | Planned |

> [!NOTE]
> **Legacy scripts:** `training/train.py`, `training/evaluate.py`, `xai/xai_attribution.py`, and `notebooks/visualise_results.py` are from the pre-rework prototype and are scheduled to be updated in Phases 4–7.

---

## Dataset & Splits

- **Eligible molecules:** **128,972** of 130,791 QM9 molecules. The remaining 1,819 (1.4%) are excluded because `gdb9.sdf` assigns a carbon atom a total bond order above 4, causing RDKit sanitization to fail.
- **Main split (`splits/main.json`):** A random 3/5 subset (77,383 molecules, seed `42`) partitioned into **70% train** (54,168) / **10% val** (7,738) / **5% conformal cal** (3,869) / **15% test** (11,608).
- **Size-shift split (`splits/size.json`):** Trains and calibrates on molecules with $\le 8$ heavy atoms and tests on $9$-heavy-atom molecules (`12,000` test molecules).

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

### 4. Run the Architecture Design Comparison

```bash
python training/compare_design.py --seeds 0 1
```

---

## Repository Layout

```text
├── configs/                # Run configurations (Phase 4+)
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
│   ├── losses.py           # Gaussian NLL & MSE warm-up loss
│   └── compare_design.py   # Validation comparison of aggregation & readout choices
├── tests/                  # Unit tests (splits, targets, features, dataset, model)
├── splits/                 # Committed split index JSONs
├── results/                # Saved experiment outputs
└── docs/                   # Design notes & architecture documentation
```

---

## Further Reading

- [`implementation_plan.md`](implementation_plan.md) — detailed phase-by-phase plan, design decisions, and experiment logs
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — design rationale for the four-stream decomposition
- [`docs/CALCULATION.md`](docs/CALCULATION.md) — mathematical definitions of edge and node features
