import os
import torch
import numpy as np
from torch_geometric.datasets import QM9
from torch_geometric.data import DataLoader
from rdkit import Chem
from rdkit.Chem import AllChem


EN = {'C': 2.55, 'N': 3.04, 'O': 3.44, 'F': 3.98, 'H': 2.20}
DONOR_SMARTS = '[#7,#8;!H0]'
ACCEPTOR_SMARTS = '[#7,#8]'

SPLIT_SIZES = {'train': 110000, 'val': 10000, 'test': 10831}


def _one_hot(value, choices):
    result = [0] * len(choices)
    if value in choices:
        result[choices.index(value)] = 1
    else:
        result[-1] = 1
    return result


def _compute_node_features(mol):
    from rdkit.Chem import rdchem

    AllChem.ComputeGasteigerCharges(mol)

    donor_query = Chem.MolFromSmarts(DONOR_SMARTS)
    acceptor_query = Chem.MolFromSmarts(ACCEPTOR_SMARTS)

    donor_matches = mol.GetSubstructMatches(donor_query)
    acceptor_matches = mol.GetSubstructMatches(acceptor_query)

    donor_set = set(idx for match in donor_matches for idx in match)
    acceptor_set = set(idx for match in acceptor_matches for idx in match)

    hybridization_map = {
        rdchem.HybridizationType.SP: 0,
        rdchem.HybridizationType.SP2: 1,
        rdchem.HybridizationType.SP3: 2,
        # index 3 is the catch-all for any other hybridization
    }

    features = []
    for atom in mol.GetAtoms():
        atomic_num = atom.GetAtomicNum()
        atom_one_hot = _one_hot(atomic_num, [6, 7, 8, 9, 1, 0])

        hyb = atom.GetHybridization()
        hyb_one_hot = [0, 0, 0, 0]
        hyb_one_hot[hybridization_map.get(hyb, 3)] = 1

        is_aromatic = float(atom.GetIsAromatic())
        num_hs = atom.GetTotalNumHs() / 4.0
        formal_charge = float(atom.GetFormalCharge())
        in_ring = float(atom.IsInRing())
        degree = atom.GetDegree() / 6.0
        valence = atom.GetTotalValence() / 8.0
        mass = atom.GetMass() / 100.0

        try:
            gasteiger = atom.GetDoubleProp('_GasteigerCharge')
            if np.isnan(gasteiger) or np.isinf(gasteiger):
                gasteiger = 0.0
        except KeyError:
            gasteiger = 0.0
        gasteiger = float(np.clip(gasteiger, -1.0, 1.0))

        en = EN.get(atom.GetSymbol(), 2.55) / 4.0
        is_donor = float(atom.GetIdx() in donor_set)
        is_acceptor = float(atom.GetIdx() in acceptor_set)
        radical_electrons = float(atom.GetNumRadicalElectrons())

        feat = (
            atom_one_hot +          # 6
            hyb_one_hot +           # 4  (SP, SP2, SP3, OTHER)
            [is_aromatic,           # 1
             num_hs,                # 1
             formal_charge,         # 1
             in_ring,               # 1
             degree,                # 1
             valence,               # 1
             mass,                  # 1
             gasteiger,             # 1
             en,                    # 1
             is_donor,              # 1
             is_acceptor,           # 1
             radical_electrons]     # 1
        )
        features.append(feat)

    return torch.tensor(features, dtype=torch.float)


def _mol_from_pyg_data(data):
    from rdkit.Chem import RWMol, Atom, BondType as BT

    atomic_nums = data.z.tolist()
    pos = data.pos

    mol = RWMol()
    for z in atomic_nums:
        mol.AddAtom(Atom(int(z)))

    edge_index = data.edge_index
    edge_attr = data.edge_attr
    added_bonds = set()

    bond_type_map = {
        0: Chem.rdchem.BondType.SINGLE,
        1: Chem.rdchem.BondType.DOUBLE,
        2: Chem.rdchem.BondType.TRIPLE,
        3: Chem.rdchem.BondType.AROMATIC,
    }

    for k in range(edge_index.shape[1]):
        i = int(edge_index[0, k])
        j = int(edge_index[1, k])
        if i >= j:
            continue
        if (i, j) in added_bonds:
            continue

        attr = edge_attr[k]
        bond_type_idx = int(attr[:4].argmax())
        bond_type = bond_type_map.get(bond_type_idx, Chem.rdchem.BondType.SINGLE)
        mol.AddBond(i, j, bond_type)
        added_bonds.add((i, j))

    try:
        mol = mol.GetMol()
        Chem.SanitizeMol(mol)
    except Exception:
        mol = mol if hasattr(mol, 'GetAtoms') else None

    return mol


def _compute_edge_extra_features(mol, edge_index):
    """Augments PyG's 4-dim bond-type edge_attr with 7 more dims → 11 total.
    Extra dims: [conjugated, in_ring, stereo_none, stereo_any, stereo_Z, stereo_E, aromatic]
    """
    from rdkit.Chem import rdchem

    stereo_map = {
        rdchem.BondStereo.STEREONONE: 0,
        rdchem.BondStereo.STEREOANY: 1,
        rdchem.BondStereo.STEREOZ: 2,
        rdchem.BondStereo.STEREOE: 3,
    }

    bond_feats = {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        conjugated = float(bond.GetIsConjugated())
        in_ring = float(bond.IsInRing())
        stereo_oh = [0.0, 0.0, 0.0, 0.0]
        stereo_oh[stereo_map.get(bond.GetStereo(), 0)] = 1.0
        aromatic = float(bond.GetIsAromatic())
        feat = [conjugated, in_ring] + stereo_oh + [aromatic]
        bond_feats[(i, j)] = feat
        bond_feats[(j, i)] = feat

    extra = []
    for k in range(edge_index.shape[1]):
        src, dst = int(edge_index[0, k]), int(edge_index[1, k])
        extra.append(bond_feats.get((src, dst), [0.0] * 7))

    return torch.tensor(extra, dtype=torch.float)


def _augment_data(data):
    mol = _mol_from_pyg_data(data)
    if mol is None:
        n = data.z.shape[0]
        data.x = torch.zeros(n, 22)
    else:
        data.x = _compute_node_features(mol)
        extra = _compute_edge_extra_features(mol, data.edge_index)
        data.edge_attr = torch.cat([data.edge_attr, extra], dim=-1)
    return data


def _compute_target_stats(dataset, stats_path):
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)

    all_targets = []
    for d in dataset:
        all_targets.append(d.y[:, :12])

    all_targets = torch.cat(all_targets, dim=0)
    mean = all_targets.mean(dim=0)
    std = all_targets.std(dim=0)
    torch.save({'mean': mean, 'std': std}, stats_path)
    return mean, std


def _normalize_targets(data, mean, std):
    data.y = (data.y[:, :12] - mean) / (std + 1e-8)
    return data


def load_qm9(root: str, split: str) -> DataLoader:
    assert split in ('train', 'val', 'test'), "split must be 'train', 'val', or 'test'"

    dataset = QM9(root=root)

    stats_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'configs', 'target_stats.pt')

    if os.path.exists(stats_path):
        stats = torch.load(stats_path)
        mean, std = stats['mean'], stats['std']
    else:
        train_end = SPLIT_SIZES['train']
        train_dataset = dataset[:train_end]
        mean, std = _compute_target_stats(train_dataset, stats_path)

    train_end = SPLIT_SIZES['train']
    val_end = train_end + SPLIT_SIZES['val']

    if split == 'train':
        indices = list(range(0, train_end))
    elif split == 'val':
        indices = list(range(train_end, val_end))
    else:
        indices = list(range(val_end, val_end + SPLIT_SIZES['test']))

    processed = []
    for i in indices:
        data = dataset[i]
        data = _augment_data(data)
        data = _normalize_targets(data, mean, std)
        processed.append(data)

    loader = DataLoader(processed, batch_size=32, shuffle=(split == 'train'))
    return loader


def load_qm9_cached(root: str, split: str, cache_dir: str = 'data/cache') -> DataLoader:
    assert split in ('train', 'val', 'test'), "split must be 'train', 'val', or 'test'"

    dataset = QM9(root=root)

    stats_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                               'configs', 'target_stats.pt')
    if os.path.exists(stats_path):
        stats = torch.load(stats_path)
        mean, std = stats['mean'], stats['std']
    else:
        train_end = SPLIT_SIZES['train']
        train_dataset = dataset[:train_end]
        mean, std = _compute_target_stats(train_dataset, stats_path)

    total = len(dataset)
    splits = {
        'train': range(0, 110000),
        'val':   range(110000, 120000),
        'test':  range(120000, total)
    }
    indices = list(splits[split])

    cache_path = os.path.join(cache_dir, f'edges_{split}.pt')
    edge_cache = torch.load(cache_path)

    processed = []
    for idx, i in enumerate(indices):
        data = dataset[i]
        cached = edge_cache[idx]
        data.x               = cached['x']
        data.edge_attr       = cached['edge_attr']
        data.edge_attr_conj  = cached['edge_attr_conj']
        data.edge_index_ncov = cached['edge_index_ncov']
        data.edge_attr_ncov  = cached['edge_attr_ncov']
        data.edge_index_geom = cached['edge_index_geom']
        data.edge_attr_geom  = cached['edge_attr_geom']
        data = _normalize_targets(data, mean, std)
        processed.append(data)

    loader = DataLoader(processed, batch_size=64, shuffle=(split == 'train'),
                        num_workers=0, pin_memory=True)
    return loader


if __name__ == '__main__':
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else './qm9_data'

    print(f"Loading QM9 dataset from '{root}'...")

    dataset = QM9(root=root)

    stats_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'configs', 'target_stats.pt'
    )

    if os.path.exists(stats_path):
        stats = torch.load(stats_path)
        mean, std = stats['mean'], stats['std']
    else:
        train_end = SPLIT_SIZES['train']
        train_dataset = dataset[:train_end]
        mean, std = _compute_target_stats(train_dataset, stats_path)
        print(f"Saved target stats to {stats_path}")

    samples = []
    for i in range(min(10, len(dataset))):
        data = dataset[i]
        data = _augment_data(data)
        data = _normalize_targets(data, mean, std)
        samples.append(data)

    print(f"\nLoaded {len(samples)} molecules. Shapes:\n")
    for i, data in enumerate(samples):
        print(f"  Molecule {i}:")
        print(f"    data.x          {tuple(data.x.shape)}  (node features)")
        print(f"    data.edge_index {tuple(data.edge_index.shape)}  (covalent edges)")
        print(f"    data.edge_attr  {tuple(data.edge_attr.shape)}  (covalent edge features)")
        print(f"    data.y          {tuple(data.y.shape)}  (normalized targets)")
        print()
