import os
import sys
import unittest

import torch  # noqa: I001  (before rdkit)
from torch_geometric.data import Batch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import (CACHE_PATH, EnergyTermScaler, QM9Graphs, load_cache, load_split,
                          targets_and_counts)
from data.features import GEOMETRY_CUTOFF
from data.targets import PROP_NAMES, TargetTransform
from model.qe_gnn import QEGNN, SUM_PROPERTIES
from tests.test_dataset import IDS, small_cache
from training.losses import gaussian_nll, training_loss

SMALL = {'hidden_dim': 32, 'num_layers': 2}


def small_graphs():
    cache, _ = small_cache()
    return list(QM9Graphs(cache, IDS, EnergyTermScaler(torch.zeros(2), torch.ones(2))))


def permuted(graph, order):
    """The same molecule with its atoms listed in a different order."""
    new_index = torch.argsort(order)
    out = graph.clone()
    out.x = graph.x[order]
    for key in ('edge_index', 'edge_index_conj', 'edge_index_ncov', 'edge_index_geom'):
        out[key] = new_index[graph[key]]
    return out


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graphs = small_graphs()

    def setUp(self):
        torch.manual_seed(0)
        self.model = QEGNN(**SMALL).double().eval()
        self.batch = self.double(Batch.from_data_list(self.graphs))

    @staticmethod
    def double(data):
        return data.clone().apply(lambda t: t.double() if t.is_floating_point() else t)

    def run_model(self, data):
        with torch.no_grad():
            return self.model(data)

    def test_output_shapes_and_positive_variance(self):
        mean, var, alpha = self.run_model(self.batch)
        n_atoms = self.batch.num_nodes
        self.assertEqual(mean.shape, (len(IDS), 12))
        self.assertEqual(var.shape, (len(IDS), 12))
        self.assertEqual(alpha.shape, (12, n_atoms, 4))
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue((var > 0).all())
        self.assertTrue(torch.allclose(alpha.sum(-1), torch.ones(12, n_atoms).double()))

    def test_initial_variance_is_near_one(self):
        _, var, _ = self.run_model(self.batch)
        self.assertTrue((var > 0.1).all() and (var < 3).all(), var)

    def test_atom_order_does_not_matter(self):
        for graph in self.graphs:
            order = torch.randperm(graph.num_nodes)
            mean, var, alpha = self.run_model(self.double(graph))
            mean_p, var_p, alpha_p = self.run_model(self.double(permuted(graph, order)))
            self.assertTrue(torch.allclose(mean, mean_p))
            self.assertTrue(torch.allclose(var, var_p))
            self.assertTrue(torch.allclose(alpha[:, order], alpha_p))

    def test_batched_molecule_matches_alone(self):
        # includes methane and ethanol, which have no conjugation edges
        for aggr in ('sum', 'mean'):
            self.model = QEGNN(**SMALL, ncov_aggr=aggr).double().eval()
            mean, var, alpha = self.run_model(self.batch)
            for k, graph in enumerate(self.graphs):
                alone_mean, alone_var, alone_alpha = self.run_model(self.double(graph))
                self.assertTrue(torch.allclose(mean[k], alone_mean[0]), aggr)
                self.assertTrue(torch.allclose(var[k], alone_var[0]), aggr)
                self.assertTrue(torch.allclose(alpha[:, self.batch.batch == k], alone_alpha))

    def test_batch_without_any_conjugation_edge(self):
        batch = self.double(Batch.from_data_list(self.graphs[:2]))
        self.assertEqual(batch.edge_index_conj.shape[1], 0)
        mean, var, _ = self.run_model(batch)
        self.assertTrue(torch.isfinite(mean).all() and torch.isfinite(var).all())

    def test_geometry_edges_vanish_smoothly_at_the_cutoff(self):
        graph = self.double(self.graphs[0])
        n_edges = graph.edge_index_geom.shape[1]
        at_cutoff = graph.clone()
        at_cutoff.edge_index_geom = torch.cat(
            [graph.edge_index_geom, torch.tensor([[0, 1], [1, 0]])], dim=1)
        for distance, tolerance in ((GEOMETRY_CUTOFF, 1e-9), (GEOMETRY_CUTOFF - 1e-4, 1e-6)):
            at_cutoff.dist_geom = torch.cat(
                [graph.dist_geom[:n_edges], torch.full((2,), distance, dtype=torch.float64)])
            for a, b in zip(self.run_model(graph), self.run_model(at_cutoff)):
                self.assertTrue(torch.allclose(a, b, rtol=0, atol=tolerance), distance)

    def test_distances_reach_both_distance_streams(self):
        for key, stream in (('dist_ncov', 2), ('dist_geom', 3)):
            moved = self.batch.clone()
            moved[key] = self.batch[key] * 0.9
            with torch.no_grad():
                before, after = self.model.encode(self.batch), self.model.encode(moved)
            for k in range(4):
                self.assertEqual(torch.equal(before[k], after[k]), k != stream, (key, k))

    def test_readout_choice(self):
        self.assertEqual({self.model.readouts[p] for p in SUM_PROPERTIES}, {'sum'})
        self.assertEqual(self.model.readouts['homo'], 'attention')
        other = QEGNN(**SMALL, polar_readout='attention', cv_readout='sum')
        self.assertEqual((other.readouts['polar'], other.readouts['cv']), ('attention', 'sum'))
        with self.assertRaises(ValueError):
            QEGNN(**SMALL, cv_readout='mean')

    def test_sum_readout_adds_over_disconnected_copies(self):
        graph = self.graphs[0]
        twice = Batch.from_data_list([graph, graph])
        twice.batch = torch.zeros_like(twice.batch)
        twice = self.double(twice)
        twice._num_graphs = 1
        one_mean, one_var, _ = self.run_model(self.double(graph))
        two_mean, two_var, _ = self.run_model(twice)
        for task, name in enumerate(PROP_NAMES):
            factor = 2 if self.model.readouts[name] == 'sum' else 1
            self.assertAlmostEqual(two_mean[0, task].item(), factor * one_mean[0, task].item(),
                                   places=4, msg=name)

    def test_equal_gate(self):
        self.model = QEGNN(**SMALL, gate_mode='equal').double().eval()
        _, _, alpha = self.run_model(self.batch)
        self.assertTrue((alpha == 0.25).all())
        self.assertEqual(list(self.model.fusion.parameters()), [])
        with self.assertRaises(ValueError):
            QEGNN(**SMALL, gate_mode='fixed')

    def test_vdw_clip(self):
        extreme = self.batch.clone()
        extreme.edge_attr_ncov = self.batch.edge_attr_ncov.clone()
        extreme.edge_attr_ncov[:, 1] = 26.0
        capped = extreme.clone()
        capped.edge_attr_ncov = extreme.edge_attr_ncov.clone()
        capped.edge_attr_ncov[:, 1] = 10.0
        self.model = QEGNN(**SMALL, vdw_clip=10.0).double().eval()
        self.assertTrue(torch.equal(self.run_model(extreme)[0], self.run_model(capped)[0]))
        self.assertEqual(extreme.edge_attr_ncov[0, 1].item(), 26.0)  # input left unchanged

    def test_every_parameter_gets_a_gradient(self):
        self.model.train()
        mean, var, _ = self.model(self.batch)
        gaussian_nll(mean, var, torch.ones_like(mean)).mean().backward()
        missing = [n for n, p in self.model.named_parameters() if p.grad is None]
        self.assertEqual(missing, [])


class Loss(unittest.TestCase):
    def test_nll_matches_torch_distribution(self):
        mean, target = torch.randn(5, 12), torch.randn(5, 12)
        var = torch.rand(5, 12) + 0.1
        expected = -torch.distributions.Normal(mean, var.sqrt()).log_prob(target)
        self.assertTrue(torch.allclose(gaussian_nll(mean, var, target), expected))

    def test_warmup_ignores_the_variance(self):
        mean, target = torch.randn(5, 12), torch.randn(5, 12)
        var = torch.full((5, 12), 7.0)
        warm = training_loss(mean, var, target, epoch=2, warmup_epochs=2)
        self.assertTrue(torch.allclose(warm, ((mean - target) ** 2).mean()))
        after = training_loss(mean, var, target, epoch=3, warmup_epochs=2)
        self.assertTrue(torch.allclose(after, gaussian_nll(mean, var, target).mean()))


@unittest.skipUnless(os.path.exists(CACHE_PATH), 'feature cache not built')
class Overfit(unittest.TestCase):
    def test_overfit_32_molecules(self):
        torch.manual_seed(0)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        cache = load_cache()
        ids = load_split('main')['train'][:32]
        scaler = EnergyTermScaler.fit(cache, ids)
        y, counts = targets_and_counts(cache, ids)
        transform = TargetTransform.fit(counts, y)
        batch = Batch.from_data_list(list(QM9Graphs(cache, ids, scaler))).to(device)
        target = transform.transform(batch.y, batch.counts).float()

        model = QEGNN(hidden_dim=64, num_layers=3).to(device)
        optimiser = torch.optim.AdamW(model.parameters(), lr=3e-3)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, 400)
        for step in range(400):
            optimiser.zero_grad()
            mean, var, _ = model(batch)
            training_loss(mean, var, target, epoch=1, warmup_epochs=1).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        with torch.no_grad():
            error = (model(batch)[0] - target).abs().mean(0)
        # standardised units: predicting the training mean would give about 0.8
        self.assertLess(error.max().item(), 0.05, dict(zip(PROP_NAMES, error.tolist())))


if __name__ == '__main__':
    unittest.main()
