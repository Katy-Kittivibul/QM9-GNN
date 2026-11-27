import os
import sys
import unittest

import torch  # noqa: I001  (before rdkit)
from rdkit import Chem
from rdkit.Chem import AllChem

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.features import CONJ_FEATURES, COV_FEATURES, NODE_FEATURES, featurize

MOLECULES = {
    'methane': 'C', 'water': 'O', 'ethanol': 'CCO', 'butane': 'CCCC', 'benzene': 'c1ccccc1',
    'glycine_zwitterion': '[NH3+]CC(=O)[O-]', 'butadiene': 'C=CC=C', 'allene': 'C=C=C',
    'pentatriene': 'C=C=CC=C', 'e_butene': r'C/C=C/C', 'z_butene': r'C/C=C\C',
    'ethylene_glycol': 'OCCO',
}


def embed(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=7) != 0:
        raise RuntimeError(f'could not embed {smiles}')
    # drop the SMILES stereo labels so that stereo has to come from the coordinates
    mol = Chem.MolFromMolBlock(Chem.MolToMolBlock(mol), sanitize=False, removeHs=False)
    Chem.SanitizeMol(mol)
    return mol


def pairs(index):
    return set(map(tuple, index.t().tolist()))


def column(features, names, name):
    return features[:, names.index(name)]


class Features(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mols = {k: embed(s) for k, s in MOLECULES.items()}
        cls.feats = {k: featurize(m) for k, m in cls.mols.items()}

    def node(self, molecule, name):
        return column(self.feats[molecule]['x'], NODE_FEATURES, name)

    def heavy(self, molecule):
        return self.node(molecule, 'element_H') == 0

    def test_hydrogen_counts(self):
        counts = self.node('ethanol', 'num_h')[self.heavy('ethanol')] * 4
        self.assertEqual(counts.tolist(), [3, 2, 1])
        self.assertEqual((self.node('methane', 'num_h') * 4).max().item(), 4)

    def test_donor_and_acceptor_flags(self):
        self.assertEqual(self.node('ethanol', 'h_donor')[self.heavy('ethanol')].tolist(), [0, 0, 1])
        self.assertEqual(self.node('water', 'h_acceptor').sum().item(), 1)

    def test_charges_sum_to_molecular_charge(self):
        for name, mol in self.mols.items():
            total = self.node(name, 'mmff_charge').sum().item()
            self.assertAlmostEqual(total, Chem.GetFormalCharge(mol), places=3, msg=name)
        formal = self.node('glycine_zwitterion', 'formal_charge')
        self.assertEqual(sorted(formal[formal != 0].tolist()), [-1.0, 1.0])

    def test_noncovalent_excludes_1_2_and_1_3_and_flags_1_4(self):
        for name, mol in self.mols.items():
            topological = Chem.GetDistanceMatrix(mol)
            n = mol.GetNumAtoms()
            expected = {(i, j) for i in range(n) for j in range(n) if topological[i][j] >= 3}
            f = self.feats[name]
            self.assertEqual(pairs(f['edge_index_ncov']), expected, name)
            for (i, j), flag in zip(f['edge_index_ncov'].t().tolist(), f['edge_attr_ncov'][:, 3]):
                self.assertEqual(bool(flag), topological[i][j] == 3, name)

    def test_empty_edge_sets(self):
        for name in ('methane', 'water'):
            self.assertEqual(self.feats[name]['edge_index_ncov'].shape, (2, 0))
            self.assertEqual(self.feats[name]['edge_attr_ncov'].shape, (0, 4))
            self.assertEqual(self.feats[name]['dist_ncov'].shape, (0,))
            self.assertEqual(self.feats[name]['edge_index_conj'].shape, (2, 0))
            self.assertEqual(self.feats[name]['edge_attr_conj'].shape, (0, len(CONJ_FEATURES)))

    def test_hydrogen_bond_candidates(self):
        self.assertEqual(self.feats['butane']['edge_attr_ncov'][:, 2].sum().item(), 0)
        f, mol = self.feats['ethylene_glycol'], self.mols['ethylene_glycol']
        flagged = [p for p, v in zip(f['edge_index_ncov'].t().tolist(), f['edge_attr_ncov'][:, 2]) if v]
        self.assertEqual(len(flagged), 4)  # each O-H hydrogen with the other oxygen, both directions
        for i, j in flagged:
            self.assertEqual({mol.GetAtomWithIdx(i).GetSymbol(),
                              mol.GetAtomWithIdx(j).GetSymbol()}, {'H', 'O'})

    def test_energy_terms_match_rdkit_force_field(self):
        for name in ('butane', 'ethylene_glycol', 'glycine_zwitterion', 'benzene'):
            mol = self.mols[name]
            sums = self.feats[name]['edge_attr_ncov'][:, :2].double().sum(0) / 2
            for column_index, keep in ((0, 'Ele'), (1, 'VdW')):
                props = AllChem.MMFFGetMoleculeProperties(Chem.Mol(mol))
                for term in ('Bond', 'Angle', 'StretchBend', 'Oop', 'Torsion', 'VdW', 'Ele'):
                    getattr(props, f'SetMMFF{term}Term')(term == keep)
                field = AllChem.MMFFGetMoleculeForceField(mol, props, nonBondedThresh=100.0)
                self.assertAlmostEqual(sums[column_index].item(), field.CalcEnergy(),
                                       places=2, msg=f'{name} {keep}')

    def test_conjugation(self):
        def count(name):
            return self.feats[name]['edge_index_conj'].shape[1] // 2
        self.assertEqual(count('benzene'), 6)
        self.assertEqual(count('butadiene'), 3)
        self.assertEqual(count('allene'), 0)
        # C=C=C-C=C: the terminal cumulated double bond is dropped, the diene part stays
        self.assertEqual(count('pentatriene'), 3)
        self.assertEqual(count('butane'), 0)

    def test_conjugation_flag_agrees_with_conjugation_edges(self):
        for name, f in self.feats.items():
            flagged = column(f['edge_attr'], COV_FEATURES, 'conjugated') == 1
            self.assertEqual(pairs(f['edge_index'][:, flagged]), pairs(f['edge_index_conj']), name)

    def test_aromatic_bonds(self):
        aromatic = column(self.feats['benzene']['edge_attr'], COV_FEATURES, 'aromatic')
        self.assertEqual(int(aromatic.sum()), 12)

    def test_stereo_comes_from_coordinates(self):
        for name, e, z in (('e_butene', 2, 0), ('z_butene', 0, 2), ('butane', 0, 0)):
            attr = self.feats[name]['edge_attr']
            self.assertEqual(column(attr, COV_FEATURES, 'stereo_e').sum().item(), e, name)
            self.assertEqual(column(attr, COV_FEATURES, 'stereo_z').sum().item(), z, name)

    def test_geometry_edges(self):
        for name, mol in self.mols.items():
            distances = torch.tensor(Chem.Get3DDistanceMatrix(mol))
            n = mol.GetNumAtoms()
            expected = {(i, j) for i in range(n) for j in range(n)
                        if i != j and distances[i, j] <= 5.0}
            f = self.feats[name]
            self.assertEqual(pairs(f['edge_index_geom']), expected, name)
            i, j = f['edge_index_geom']
            self.assertTrue(torch.allclose(f['dist_geom'].double(), distances[i, j], atol=1e-5))

    def test_input_molecule_is_not_modified(self):
        mol = embed('c1ccccc1')
        before = [str(b.GetBondType()) for b in mol.GetBonds()]
        featurize(mol)
        self.assertEqual(before, [str(b.GetBondType()) for b in mol.GetBonds()])


if __name__ == '__main__':
    unittest.main()
