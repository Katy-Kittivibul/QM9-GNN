import torch
from rdkit.Chem import AllChem


EN = {'C': 2.55, 'N': 3.04, 'O': 3.44, 'F': 3.98, 'H': 2.20}
LONE_PAIR_ATOMS = {7, 8, 9}


def compute_edge_attr_ncov(data, mol):
    AllChem.ComputeGasteigerCharges(mol)

    n = mol.GetNumAtoms()
    atoms = [mol.GetAtomWithIdx(i) for i in range(n)]
    lone_pair_indices = {i for i, a in enumerate(atoms) if a.GetAtomicNum() in LONE_PAIR_ATOMS}

    if not lone_pair_indices:
        return (
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros((0, 5), dtype=torch.float),
        )

    def _gasteiger(atom):
        try:
            val = atom.GetDoubleProp('_GasteigerCharge')
            if val != val:  # nan check
                return 0.0
            return float(val)
        except KeyError:
            return 0.0

    rows, cols, feats = [], [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if i not in lone_pair_indices and j not in lone_pair_indices:
                continue
            ai, aj = atoms[i], atoms[j]
            donor_i = int(ai.GetAtomicNum() in LONE_PAIR_ATOMS and ai.GetTotalNumHs() > 0)
            acceptor_j = int(aj.GetAtomicNum() in LONE_PAIR_ATOMS)
            gc_delta = min(abs(_gasteiger(ai) - _gasteiger(aj)), 2.0) / 2.0
            en_diff = abs(EN.get(ai.GetSymbol(), 2.55) - EN.get(aj.GetSymbol(), 2.55)) / 2.0
            lp_bin = int(aj.GetAtomicNum() in LONE_PAIR_ATOMS) * int(aj.GetTotalNumHs() == 0)
            rows.append(i)
            cols.append(j)
            feats.append([float(donor_i), float(acceptor_j), gc_delta, en_diff, float(lp_bin)])

    if not rows:
        return (
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros((0, 5), dtype=torch.float),
        )

    edge_index_ncov = torch.tensor([rows, cols], dtype=torch.long)
    edge_attr_ncov = torch.tensor(feats, dtype=torch.float)
    return edge_index_ncov, edge_attr_ncov


if __name__ == '__main__':
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from torch_geometric.datasets import QM9
    from data.dataset_loader import _mol_from_pyg_data

    root = sys.argv[1] if len(sys.argv) > 1 else './qm9_data'
    dataset = QM9(root=root)

    for idx in range(len(dataset)):
        data = dataset[idx]
        mol = _mol_from_pyg_data(data)
        if mol is None:
            continue
        edge_index_ncov, edge_attr_ncov = compute_edge_attr_ncov(data, mol)
        if edge_index_ncov.shape[1] > 0:
            print(f"Molecule {idx}:")
            print(f"  edge_index_ncov: {tuple(edge_index_ncov.shape)}")
            print(f"  edge_attr_ncov:  {tuple(edge_attr_ncov.shape)}")
            print(f"  sample row [0]:  {edge_attr_ncov[0].tolist()}")
            break
    else:
        print("No molecule with N/O/F pairs found in first molecules.")
