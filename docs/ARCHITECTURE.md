# ARCHITECTURE.md — QE-GNN

## Overview
Three parallel GINEConv streams, each encoding a distinct electron interaction type, fused via a learned orbital attention gate. Multi-task output for 12 QM9 properties.

---

## Module map

```
Input
  └─ node_features [N, 22]
  └─ edge_index [2, E]
  └─ edge_attr_cov [E, 11]      ← from PyG QM9 directly
  └─ edge_attr_conj [E, 4]      ← computed in preprocessing
  └─ edge_attr_ncov [E, 5]      ← computed in preprocessing
  └─ batch [N]

Stream A: GINEConv x3 (covalent)    → h_cov [N, hidden_dim]
Stream B: GINEConv x3 (conjugation) → h_conj [N, hidden_dim]
Stream C: GINEConv x3 (non-cov)     → h_ncov [N, hidden_dim]

OrbitalFusionGate
  input:  [h_cov, h_conj, h_ncov]
  output: h_fused [N, hidden_dim], alpha [N, 3]

LayerNorm + Residual → h_fused [N, hidden_dim]

GlobalAttentionPool(batch) → h_graph [B, hidden_dim]

MultiTaskHeads x12 → preds [B, 12]
```

---

## Hyperparameters (start here)

| Parameter | Default | Range to try |
|---|---|---|
| hidden_dim | 64 | 64, 128 |
| num_layers | 3 | 3, 4 |
| activation | ReLU | ReLU, SiLU |
| dropout | 0.0 | 0.0, 0.1 |
| batch_size | 32 | 32, 64 |
| lr | 1e-3 | 1e-3, 5e-4 |
| epochs | 100 | 100, 300 |
| weight_decay | 1e-5 | 1e-5, 0 |

---

## Stream A — Covalent (GINEConv)

```python
GINEConv(
    nn=MLP([hidden_dim, hidden_dim, hidden_dim]),
    edge_dim=11
)
```
Edge features: PyG QM9 `edge_attr` used directly. No preprocessing needed.

---

## Stream B — Conjugation (GINEConv)

```python
GINEConv(
    nn=MLP([hidden_dim, hidden_dim, hidden_dim]),
    edge_dim=4
)
```
Edge features: computed in `edge_features_conjugation.py`

---

## Stream C — Non-covalent (GINEConv)

```python
GINEConv(
    nn=MLP([hidden_dim, hidden_dim, hidden_dim]),
    edge_dim=5
)
```
Edge features: computed in `edge_features_noncovalent.py`
Edges exist only between N/O atom pairs. Use `add_self_loops=False`.

---

## OrbitalFusionGate

```python
gate_input = cat([h_cov, h_conj, h_ncov], dim=-1)  # [N, hidden*3]
logits = Linear(hidden*3, hidden//2) → ReLU → Linear(hidden//2, 3)
alpha = softmax(logits, dim=-1)  # [N, 3]  ← this is your XAI signal
h_fused = alpha[:,0:1]*h_cov + alpha[:,1:2]*h_conj + alpha[:,2:3]*h_ncov
```

---

## MultiTaskHeads

One MLP per property:
```python
head_i = Sequential(Linear(hidden_dim, 64), SiLU(), Linear(64, 1))
```
Output: `preds[:, i]` = prediction for property i

---

## Expected alpha patterns (XAI validation)

If the model learns physical chemistry, these must emerge unsupervised:

| Property | Expected dominant alpha |
|---|---|
| homo (idx 2), lumo (idx 3), gap (idx 4) | alpha_conj |
| dipole_moment (idx 0) | alpha_ncov |
| zpve (idx 6) | alpha_cov |
| u0, u298, h298, g298 (idx 7-10) | mixed cov + conj |
