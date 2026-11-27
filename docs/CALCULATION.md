# CALCULATION.md — QE-GNN

## Node features (per atom, dim=22)

Computed in `dataset_loader.py` using RDKit + PyG.

```python
from rdkit.Chem import AllChem
AllChem.ComputeGasteigerCharges(mol)

EN = {'C':2.55, 'N':3.04, 'O':3.44, 'F':3.98, 'H':2.20}
DONOR_SMARTS    = '[#7,#8;!H0]'
ACCEPTOR_SMARTS = '[#7,#8]'

features = [
    one_hot(atom.GetAtomicNum(), [6,7,8,9,1,0]),   # dim 6
    one_hot(atom.GetHybridization(), [SP,SP2,SP3]), # dim 3
    atom.GetIsAromatic(),                            # dim 1
    atom.GetTotalNumHs(),                            # dim 1  (normalise /4)
    atom.GetFormalCharge(),                          # dim 1
    atom.IsInRing(),                                 # dim 1
    atom.GetDegree(),                                # dim 1  (normalise /6)
    atom.GetTotalValence(),                          # dim 1  (normalise /8)
    atom.GetMass() / 100.0,                          # dim 1
    atom.GetDoubleProp('_GasteigerCharge'),          # dim 1  (clip ±1)
    EN.get(atom.GetSymbol(), 2.55) / 4.0,            # dim 1
    int(atom.GetIdx() in donor_set),                 # dim 1
    int(atom.GetIdx() in acceptor_set),              # dim 1
    atom.GetNumRadicalElectrons(),                   # dim 1
]
# Total: 22 dims
```

---

## Covalent edge features (dim=11)

Already in PyG QM9 as `data.edge_attr`. No computation needed.

```
[bond_type_single, bond_type_double, bond_type_triple, bond_type_aromatic,
 is_conjugated, is_in_ring,
 stereo_none, stereo_any, stereo_z, stereo_e,
 is_aromatic]
```

---

## Conjugation edge features (dim=4)

Computed in `edge_features_conjugation.py`

```python
for bond in mol.GetBonds():
    btype = bond.GetBondTypeAsDouble()   # 1.0, 1.5, 2.0, 3.0
    wiberg_proxy = btype / 3.0           # normalise to [0,1]
    pi_flag = int(bond.GetIsConjugated())
    resonance_score = (btype - 1.0) / 2.0  # 0=single, 0.25=aromatic, 0.5=double, 1=triple
    aromatic_flag = int(bond.GetIsAromatic())

    feat = [wiberg_proxy, pi_flag, resonance_score, aromatic_flag]
```

Note: for true Wiberg bond index, replace `wiberg_proxy` with PySCF Mayer bond order (optional, cache to disk).

---

## Non-covalent edge features (dim=5)

Computed in `edge_features_noncovalent.py`

```python
EN = {'C':2.55, 'N':3.04, 'O':3.44, 'F':3.98, 'H':2.20}
LONE_PAIR_ATOMS = {7, 8, 9}   # N, O, F

# Build edges: all (i,j) pairs where at least one atom is in LONE_PAIR_ATOMS
# AND i != j (no self-loops)

for i, j in candidate_pairs:
    ai, aj = mol.GetAtomWithIdx(i), mol.GetAtomWithIdx(j)
    donor_i    = int(ai.GetAtomicNum() in LONE_PAIR_ATOMS and ai.GetTotalNumHs() > 0)
    acceptor_j = int(aj.GetAtomicNum() in LONE_PAIR_ATOMS)
    gc_delta   = abs(ai.GetDoubleProp('_GasteigerCharge') - aj.GetDoubleProp('_GasteigerCharge'))
    gc_delta   = min(gc_delta, 2.0) / 2.0   # clip + normalise
    en_diff    = abs(EN.get(ai.GetSymbol(),2.55) - EN.get(aj.GetSymbol(),2.55)) / 2.0
    lp_bin     = int(aj.GetAtomicNum() in LONE_PAIR_ATOMS) * int(aj.GetTotalNumHs() == 0)

    feat = [donor_i, acceptor_j, gc_delta, en_diff, lp_bin]
```

---

## GINEConv message passing

```
h_i^(l+1) = MLP( (1 + eps) * h_i^(l)  +  sum_{j in N(i)} (h_j^(l) + e_ij) )
```

Where `e_ij` is the edge embedding (edge features projected to hidden_dim via a Linear layer inside GINEConv when `edge_dim` is set).

---

## Orbital attention fusion

```
gate_input = [h_cov || h_conj || h_ncov]       shape: [N, hidden*3]
logits     = MLP(gate_input)                    shape: [N, 3]
alpha      = softmax(logits, dim=-1)            shape: [N, 3]  ← XAI attribution
h_fused    = sum_k( alpha[:,k] * h_stream_k )  shape: [N, hidden]
```

---

## Kendall uncertainty loss

```python
loss = sum_i( exp(-log_var_i) * MSE(pred_i, target_i) + log_var_i )
```

- `log_var_i` is a learnable parameter per task (initialised to 0)
- Clip `log_var_i` to [-5, 5] to prevent divergence
- This automatically down-weights tasks that are harder to learn

---

## Normalisation of targets

Before training, normalise each of 12 QM9 targets:

```python
mean = targets.mean(dim=0)   # shape [12]
std  = targets.std(dim=0)    # shape [12]
targets_norm = (targets - mean) / (std + 1e-8)
```

Store `mean` and `std` — needed to recover MAE in original units at evaluation.

---

## MAE in original units (evaluation)

```python
pred_original = pred_norm * std + mean
mae = (pred_original - target_original).abs().mean(dim=0)  # shape [12]
```

Report MAE per property separately.
