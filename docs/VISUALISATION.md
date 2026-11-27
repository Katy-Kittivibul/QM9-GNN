# VISUALISATION.md — QE-GNN

## What to visualise and when

---

## 1. Training diagnostics (produce during training)

### Loss curves
```python
# plot after every epoch
plt.plot(train_losses, label='train')
plt.plot(val_losses, label='val')
```
What to look for: val loss should not diverge from train loss after epoch ~30.

### Per-task log_var
```python
# inspect uncertainty weights
log_vars = model.loss_fn.log_vars.detach().cpu()
# low log_var = model is confident about this task
# high log_var = model is uncertain, downweighted automatically
```

---

## 2. MAE per property (produce after training)

```python
import seaborn as sns
PROP_NAMES = ['dipole','polar','homo','lumo','gap',
              'r2','zpve','u0','u298','h298','g298','cv']

sns.barplot(x=PROP_NAMES, y=mae_per_prop.numpy())
plt.xticks(rotation=45)
plt.ylabel('MAE (original units)')
```
Compare against SchNet baseline values (published in original QM9 paper).

---

## 3. Alpha attribution heatmap (core XAI result)

Plot per-property mean alpha across the test set.

```python
# alpha_matrix: shape [n_test_molecules, N_atoms, 3]
# aggregate: mean over atoms and molecules per property

# For a single property (e.g. HOMO):
homo_alphas = []
for data in test_loader:
    _, alpha = model.get_alpha(data)   # [N, 3]
    homo_alphas.append(alpha.mean(dim=0))   # [3]

homo_alpha_mean = torch.stack(homo_alphas).mean(dim=0)  # [3]

# Bar chart: [alpha_cov, alpha_conj, alpha_ncov] for each property
alpha_table = ...  # shape [12, 3]
sns.heatmap(alpha_table,
            xticklabels=['cov','conj','ncov'],
            yticklabels=PROP_NAMES,
            annot=True, fmt='.2f', cmap='Blues')
```

Expected pattern (if model learnt physics):
- HOMO/LUMO/gap: bright conj column
- dipole: bright ncov column
- zpve: bright cov column

---

## 4. Per-atom alpha visualisation (single molecule)

Use RDKit to draw the molecule and colour atoms by dominant stream.

```python
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit import Chem

# alpha [N, 3] for one molecule
dominant_stream = alpha.argmax(dim=-1)   # [N]  values: 0=cov, 1=conj, 2=ncov

STREAM_COLOURS = {
    0: (0.18, 0.80, 0.68),   # teal = covalent
    1: (0.50, 0.45, 0.87),   # purple = conjugation
    2: (0.85, 0.35, 0.19),   # coral = non-covalent
}

atom_colours = {i: STREAM_COLOURS[dominant_stream[i].item()] for i in range(N)}
drawer = rdMolDraw2D.MolDraw2DSVG(400, 300)
drawer.drawOptions().addAtomIndices = False
drawer.DrawMolecule(mol, highlightAtoms=list(range(N)),
                    highlightAtomColors=atom_colours)
drawer.FinishDrawing()
```

---

## 5. Counterfactual ablation chart

Run inference with each stream zeroed out. Plot MAE delta per property.

```python
# For each stream s in ['cov', 'conj', 'ncov']:
#   Force alpha[:,s_idx] = 1, others = 0 (override during forward pass)
#   Compute MAE → delta_mae_s[property]

# Grouped bar chart: 3 bars per property
```

This is the strongest XAI result — shows which stream is load-bearing for each property without any gradient approximation.

---

## Output files to save

```
results/
  training_curves.png
  mae_per_property.png
  alpha_heatmap.png
  molecule_[smiles].svg    ← per-molecule atom attribution
  ablation_chart.png
```
