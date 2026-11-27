# QE-GNN — Quantum Edge Graph Neural Network

A multi-task graph neural network that predicts 12 quantum-chemical properties on the
QM9 dataset by encoding electron interactions as **four physically distinct edge
streams** — covalent, conjugation, non-covalent and geometric — fused by a
property-conditioned attention gate.

The point of the architecture is interpretability by construction. Instead of training a
black box and attaching a post-hoc explainer, each stream carries a different kind of
physics, and the fusion gate's attention weights say directly which physics the model
leaned on for which property. Those weights turn out to match chemical intuition without
ever being supervised to.

---

## Status and honest caveats

Read these before reading any number below.

1. **The train/val/test split is non-standard.** `data/dataset_loader.py` uses a fixed
   110k / 10k / remainder split rather than the conventional random 70/10/20. The results
   are internally consistent (all runs use the same split) but they are **not directly
   comparable to published QM9 baselines**, and should not be quoted as if they were.
   Fixing this is the first item in `docs/SESSION_STATUS.md`.
2. **No test suite.** There are no unit tests in this repository.
3. **No pinned environment.** There is no `requirements.txt` or `environment.yml` yet, so
   an exact reproduction is not currently possible from this repo alone.
4. This is a paused research project, not a finished piece of work.

---

## Data exclusions (current rework)

The reworked version uses only molecules whose carbon atoms have a total bond order of
at most four: 128,972 of the 130,791 molecules. The other 1,819 (1.4%) are excluded
because the bond table in `gdb9.sdf` gives a carbon more than four bonds, which RDKit
rejects. The one case inspected is a strained cage where the extra bond looks like a
bond-assignment artifact; the others were not inspected geometrically. Conclusions do
not cover the excluded molecules.

The results below come from the earlier version, which did not apply this exclusion.

---

## Results

Best run: 4 streams, 50 epochs, `hidden_dim=128`, `batch_size=64`, single consumer GPU.
Relative error on the held-out set:

| Property | Relative error |
|---|---|
| zpve (zero-point vibrational energy) | **2%** |
| u0–g298 (internal / free energies) | **4%** |
| r² (electronic spatial extent) | **5%** |
| lumo | **8%** |
| homo | **18%** |
| dipole moment | **24%** |

Ablation: moving from 3 streams to 4 (adding the geometry stream) cut dipole error from
**47% → 24%**. See `results/ablation_chart.png`.

### The interesting result: attention matched the physics

The fusion gate's per-property attention weights (`alpha`) were never supervised. They
still landed where a chemist would put them:

| Property | Dominant stream | Weight | Physically correct? |
|---|---|---|---|
| dipole moment | geometry | 0.358 | Yes — dipole is a spatial charge-separation property |
| r² | geometry | 0.313 | Yes |
| u0–g298 | non-covalent | 0.473 | Yes — thermodynamic energies track dispersion/electrostatics |
| homo / lumo / gap | conjugation (2nd strongest) | — | Yes — frontier orbitals live on the π system |

This is the part of the project worth talking about: the model recovered known chemistry
from the data, which is weak evidence that the stream decomposition is capturing
something real rather than just adding parameters.

Figures: `results/alpha_heatmap.png`, `results/atom_alpha_aromatic.png`,
`results/ig_bars.png`, `results/mae_per_property.png`, `results/training_curves.png`.

---

## Architecture

```
QM9 molecule (RDKit)
    |
    +-- covalent edges      (GINEConv x3, edge_dim=11)   bond order, ring, aromaticity...
    +-- conjugation edges   (GINEConv x3, edge_dim=4)    pi-system connectivity
    +-- non-covalent edges  (GINEConv x3)                distance-cutoff contacts
    +-- geometry edges      (GINEConv x3)                3D spatial relations
                    |
        OrbitalFusionGate  -- property-conditioned softmax -> alpha [N, 4]
                    |
        GlobalAttentionPool
                    |
        MultitaskHeads -> 12 property predictions
```

| Module | File |
|---|---|
| Per-stream message passing | `model/gineconv_stream.py` |
| Property-conditioned fusion gate | `model/orbital_fusion_gate.py` |
| Graph-level readout | `model/global_attention_pool.py` |
| 12 property heads | `model/multitask_heads.py` |
| Assembled model | `model/qe_gnn.py` |
| Edge-stream construction | `data/edge_features_{conjugation,noncovalent,geometry}.py` |
| Training loop | `training/train.py` |
| Kendall multi-task uncertainty loss | `training/uncertainty_loss.py` |
| Per-property MAE in original units | `training/evaluate.py` |
| Attention + integrated gradients | `xai/xai_attribution.py` |
| Figure generation | `notebooks/visualise_results.py` |

Multi-task balancing uses Kendall-style learned uncertainty weighting, so the 12 heads
do not need hand-tuned loss coefficients.

---

## Data

QM9 (~130k small organic molecules) via `torch_geometric.datasets.QM9`, with RDKit-derived
edge features. Raw and processed tensors are large (~2.4 GB of precomputed edge caches)
and are not committed.

```bash
python data/precompute_edges.py   # builds the per-stream edge caches
```

---

## Running it

```bash
python training/train.py       # trains the 4-stream model
python training/evaluate.py    # per-property MAE in original units
python xai/xai_attribution.py  # alpha weights + integrated gradients
python notebooks/visualise_results.py   # regenerates figures into results/
```

Configuration currently lives as function defaults rather than a config file — that, the
split fix, pinned dependencies and a test suite are the outstanding engineering work.

---

## Further reading

- `docs/ARCHITECTURE.md` — design rationale for the stream decomposition
- `docs/CALCULATION.md` — how each edge feature is computed
- `docs/QE_GNN.pdf` and `docs/QE_GNN_Research_Proposal.tex` — the write-up
