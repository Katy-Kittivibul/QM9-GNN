# MODULE_STRUCTURE.md — QE-GNN

## Directory layout

```
qe_gnn/
│
├── data/
│   ├── dataset_loader.py          # QM9 wrapper, augments node features
│   ├── edge_features_covalent.py  # Returns PyG edge_attr directly (no-op wrapper)
│   ├── edge_features_conjugation.py
│   └── edge_features_noncovalent.py
│
├── model/
│   ├── gineconv_stream.py         # Single stream: Linear + GINEConv x3 + LayerNorm
│   ├── orbital_fusion_gate.py     # Softmax gate over 3 streams → h_fused, alpha
│   ├── global_attention_pool.py   # Wraps PyG GlobalAttention
│   ├── multitask_heads.py         # 12 MLP heads
│   └── qe_gnn.py                  # Assembles all modules into one nn.Module
│
├── training/
│   ├── uncertainty_loss.py        # Kendall multi-task loss
│   ├── train.py                   # Training loop, scheduler, checkpointing
│   └── evaluate.py                # MAE per property in original units
│
├── xai/
│   └── xai_attribution.py        # Alpha extraction + Integrated Gradients (Captum)
│
├── docs/                          # ← you are here
│   ├── ARCHITECTURE.md
│   ├── CALCULATION.md
│   ├── MODULE_STRUCTURE.md
│   ├── VISUALISATION.md
│   ├── AI_AGENTS.md
│   ├── CLAUDE_BRIEF.md
│   └── GEMINI_BRIEF.md
│
├── configs/
│   └── default.yaml               # All hyperparameters
│
├── notebooks/
│   └── explore_results.ipynb
│
└── requirements.txt
```

---

## Script interface contracts

### dataset_loader.py
```
Input:  root (str), split ('train'|'val'|'test')
Output: torch_geometric.data.DataLoader
        data.x          [N, 22]
        data.edge_index [2, E_cov]
        data.edge_attr  [E_cov, 11]        ← covalent, from PyG
        data.edge_attr_conj [E_cov, 4]    ← added by this loader
        data.edge_attr_ncov [E_ncov, 5]   ← added (different edge set)
        data.edge_index_ncov [2, E_ncov]  ← separate edge index for ncov
        data.y          [1, 12]
        data.batch      [N]
```

### gineconv_stream.py
```
Input:  x [N, hidden_dim], edge_index [2, E], edge_attr [E, edge_feat_dim]
Output: h [N, hidden_dim]
```

### orbital_fusion_gate.py
```
Input:  h_cov [N, D], h_conj [N, D], h_ncov [N, D]
Output: h_fused [N, D], alpha [N, 3]
```

### global_attention_pool.py
```
Input:  h [N, D], batch [N]
Output: h_graph [B, D]
```

### multitask_heads.py
```
Input:  h_graph [B, D]
Output: preds [B, 12]
```

### uncertainty_loss.py
```
Input:  preds [B, 12], targets [B, 12]
Output: scalar loss
        self.log_vars [12]  ← inspect these during training
```

### xai_attribution.py
```
Input:  model, data (single molecule)
Output: alpha [N, 3]          ← stream attribution per atom
        ig_attrs [N, 22]      ← integrated gradients on node features
```

---

## requirements.txt

```
torch>=2.0.0
torch-geometric>=2.4.0
torch-scatter
torch-sparse
rdkit-pypi
captum
pyyaml
matplotlib
seaborn
tqdm
```

Install PyG dependencies separately:
```bash
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```
