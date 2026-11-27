import os
import torch


def _proxy_bond_feats(mol):
    bond_feats = {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        btype = bond.GetBondTypeAsDouble()
        feat = [
            btype / 3.0,
            float(bond.GetIsConjugated()),
            (btype - 1.0) / 2.0,
            float(bond.GetIsAromatic()),
        ]
        bond_feats[(i, j)] = feat
        bond_feats[(j, i)] = feat
    return bond_feats


def _pyscf_bond_feats(mol, mol_idx, cache_dir='data/cache'):
    cache_path = os.path.join(cache_dir, f'wiberg_{mol_idx}.pt')
    if os.path.exists(cache_path):
        return torch.load(cache_path)

    from pyscf import gto, scf
    from pyscf.lo import orth
    import numpy as np

    atom_list = []
    conf = mol.GetConformer()
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        pos = conf.GetAtomPosition(atom.GetIdx())
        atom_list.append(f'{sym} {pos.x:.6f} {pos.y:.6f} {pos.z:.6f}')

    mol_pyscf = gto.Mole(atom='; '.join(atom_list), basis='sto-3g', verbose=0)
    mol_pyscf.build()
    mf = scf.RHF(mol_pyscf).run()

    dm = mf.make_rdm1()
    S  = mf.get_ovlp()
    DS = dm @ S
    n_atoms = mol_pyscf.natm
    ao_labels = mol_pyscf.ao_labels(fmt=False)

    mbo = np.zeros((n_atoms, n_atoms))
    for mu, (ia, *_) in enumerate(ao_labels):
        for nu, (ja, *_) in enumerate(ao_labels):
            mbo[ia, ja] += DS[mu, nu] * DS[nu, mu]

    bond_feats = {}
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        btype = bond.GetBondTypeAsDouble()
        bo = float(mbo[i, j])
        feat = [
            bo,
            float(bond.GetIsConjugated()),
            (btype - 1.0) / 2.0,
            float(bond.GetIsAromatic()),
        ]
        bond_feats[(i, j)] = feat
        bond_feats[(j, i)] = feat

    os.makedirs(cache_dir, exist_ok=True)
    torch.save(bond_feats, cache_path)
    return bond_feats


def compute_edge_attr_conj(data, mol, use_pyscf=False, mol_idx=None, cache_dir='data/cache'):
    if use_pyscf:
        bond_feats = _pyscf_bond_feats(mol, mol_idx, cache_dir)
    else:
        bond_feats = _proxy_bond_feats(mol)

    edge_index = data.edge_index
    feats = []
    for k in range(edge_index.shape[1]):
        src, dst = int(edge_index[0, k]), int(edge_index[1, k])
        feats.append(bond_feats.get((src, dst), [0.0, 0.0, 0.0, 0.0]))

    return torch.tensor(feats, dtype=torch.float)


if __name__ == '__main__':
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from torch_geometric.datasets import QM9
    from data.dataset_loader import _mol_from_pyg_data

    root = sys.argv[1] if len(sys.argv) > 1 else './qm9_data'
    dataset = QM9(root=root)
    data = dataset[0]

    mol = _mol_from_pyg_data(data)
    edge_attr_conj = compute_edge_attr_conj(data, mol)

    print(f"edge_index:      {tuple(data.edge_index.shape)}")
    print(f"edge_attr_conj:  {tuple(edge_attr_conj.shape)}")
    print(f"sample row [0]:  {edge_attr_conj[0].tolist()}")
