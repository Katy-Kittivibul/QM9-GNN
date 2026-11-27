import os
import sys
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from torch_geometric.datasets import QM9
from data.dataset_loader import _mol_from_pyg_data, _augment_data
from data.edge_features_conjugation import compute_edge_attr_conj
from data.edge_features_noncovalent import compute_edge_attr_ncov
from data.edge_features_geometry import compute_edge_features_geometry


def precompute_split(dataset, indices, split, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    cache = []
    for i in tqdm(indices, desc=split):
        data = dataset[i]
        try:
            data = _augment_data(data)
            mol = _mol_from_pyg_data(data)
            if mol is None:
                raise ValueError
            edge_attr_conj = compute_edge_attr_conj(data, mol)
            edge_index_ncov, edge_attr_ncov = compute_edge_attr_ncov(data, mol)
            edge_index_geom, edge_attr_geom = compute_edge_features_geometry(data)
        except Exception:
            n = data.z.shape[0]
            e_cov = data.edge_index.shape[1]
            data.x = torch.zeros(n, 22)
            data.edge_attr = torch.zeros(e_cov, 11)
            edge_attr_conj = torch.zeros(e_cov, 4)
            edge_index_ncov = torch.zeros(2, 0, dtype=torch.long)
            edge_attr_ncov = torch.zeros(0, 5)
            edge_index_geom = torch.zeros(2, 0, dtype=torch.long)
            edge_attr_geom = torch.zeros(0, 5)
        cache.append({
            'x':               data.x,
            'edge_attr':       data.edge_attr,
            'edge_attr_conj':  edge_attr_conj,
            'edge_index_ncov': edge_index_ncov,
            'edge_attr_ncov':  edge_attr_ncov,
            'edge_index_geom': edge_index_geom,
            'edge_attr_geom':  edge_attr_geom,
        })
    out_path = os.path.join(cache_dir, f'edges_{split}.pt')
    torch.save(cache, out_path)
    print(f"Saved {len(cache)} entries to {out_path}")


if __name__ == '__main__':
    root = './qm9_data'
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')

    dataset = QM9(root=root)
    total = len(dataset)
    print(f"Total molecules: {total}")

    train_end = 110000
    val_end   = 120000

    splits = {
        'train': range(0, train_end),
        'val':   range(train_end, val_end),
        'test':  range(val_end, total),
    }

    for split, indices in splits.items():
        precompute_split(dataset, indices, split, cache_dir)
