import os
import sys
import unittest

import torch  # noqa: I001  (before rdkit)
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.build_cache import STREAMS, pack
from data.dataset import EnergyTermScaler, QM9Graphs, targets_and_counts
from data.features import featurize
from data.targets import element_counts
from tests.test_features import embed

SMILES = ['CCO', 'C', 'OCCO', 'C=CC=C']
IDS = [10, 20, 30, 40]


def small_cache():
    molecules = []
    for k, smiles in enumerate(SMILES):
        mol = embed(smiles)
        features = featurize(mol)
        features['y'] = torch.full((12,), float(k))
        features['counts'] = element_counts(
            torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()])).float()
        molecules.append(features)
    packed, offsets = pack(molecules)
    cache = {'indices': torch.tensor(IDS), 'data': packed, 'offsets': offsets,
             'position': {i: k for k, i in enumerate(IDS)}}
    return cache, molecules


class Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, cls.molecules = small_cache()
        identity = EnergyTermScaler(torch.zeros(2), torch.ones(2))
        cls.graphs = QM9Graphs(cls.cache, IDS, identity)

    def test_packing_preserves_every_tensor(self):
        for graph, original in zip(self.graphs, self.molecules):
            self.assertTrue(torch.equal(graph.x, original['x']))
            for index_key, value_keys in STREAMS.items():
                self.assertTrue(torch.equal(graph[index_key], original[index_key]), index_key)
                for key in value_keys:
                    width = original[key].shape[1] if original[key].dim() == 2 else None
                    stored = graph[key][:, 2:width] if key == 'edge_attr_ncov' else graph[key]
                    expected = original[key][:, 2:] if key == 'edge_attr_ncov' else original[key]
                    self.assertTrue(torch.equal(stored, expected), key)

    def test_element_pairs_are_appended(self):
        graph = self.graphs[0]
        source, target = graph.edge_index_ncov
        self.assertEqual(graph.edge_attr_ncov.shape[1], 14)
        self.assertTrue(torch.equal(graph.edge_attr_ncov[:, 4:9], graph.x[source, :5]))
        self.assertTrue(torch.equal(graph.edge_attr_ncov[:, 9:], graph.x[target, :5]))

    def test_batching_offsets_every_edge_index(self):
        batch = next(iter(DataLoader(self.graphs, batch_size=len(SMILES))))
        self.assertEqual(batch.y.shape, (4, 12))
        for index_key in STREAMS:
            source, target = batch[index_key]
            self.assertTrue(torch.equal(batch.batch[source], batch.batch[target]), index_key)
            expected = sum(m[index_key].shape[1] for m in self.molecules)
            self.assertEqual(batch[index_key].shape[1], expected)
        first_atoms = int(self.molecules[0]['x'].shape[0] + self.molecules[1]['x'].shape[0])
        third = self.molecules[2]['edge_index_ncov'] + first_atoms
        mask = batch.batch[batch.edge_index_ncov[0]] == 2
        self.assertTrue(torch.equal(batch.edge_index_ncov[:, mask], third))

    def test_molecule_ids_survive_batching(self):
        batch = next(iter(DataLoader(self.graphs, batch_size=len(SMILES))))
        self.assertEqual(batch.mol_id.tolist(), IDS)

    def test_targets_and_counts_follow_ids(self):
        y, counts = targets_and_counts(self.cache, [30, 10])
        self.assertEqual(y[:, 0].tolist(), [2.0, 0.0])
        self.assertEqual(counts.shape, (2, 5))

    def test_scaler_is_standard_on_its_training_set_only(self):
        scaler = EnergyTermScaler.fit(self.cache, [10, 30])
        graphs = QM9Graphs(self.cache, [10, 30], scaler)
        terms = torch.cat([g.edge_attr_ncov[:, :2] for g in graphs])
        self.assertTrue(torch.allclose(terms.mean(0), torch.zeros(2), atol=1e-5))
        self.assertTrue(torch.allclose(terms.std(0), torch.ones(2), atol=1e-5))
        copy = EnergyTermScaler.from_state_dict(scaler.state_dict())
        self.assertTrue(torch.equal(copy.mean, scaler.mean))

    def test_scaler_leaves_flags_unchanged(self):
        scaler = EnergyTermScaler.fit(self.cache, IDS)
        raw = self.molecules[2]['edge_attr_ncov']
        self.assertTrue(torch.equal(scaler(raw)[:, 2:], raw[:, 2:]))


if __name__ == '__main__':
    unittest.main()
