import math
import os
import sys
import unittest

import torch  # noqa: I001  (before rdkit and scipy)
from torch_geometric.data import Batch

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import EnergyTermScaler, QM9Graphs
from model.qe_gnn import QEGNN
from tests.test_train import tiny_data
from xai.gate import molecule_weights
from xai.integrated_gradients import completeness_gap, converged, explain, integrate
from xai.occlusion import occlude
from xai.tests import (faithfulness, randomised, rank_correlations, removal_mask)

CONFIG = {'hidden_dim': 16, 'num_layers': 2}


class Explanations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache, splits = tiny_data()
        scaler = EnergyTermScaler.fit(cache, splits['train'])
        cls.graphs = list(QM9Graphs(cache, splits['train'][:6], scaler))
        cls.batch = Batch.from_data_list(cls.graphs)
        torch.manual_seed(0)
        cls.model = QEGNN(**CONFIG).eval()

    def test_keeping_every_stream_changes_nothing(self):
        mean, var, alpha = self.model(self.batch)
        again = self.model(self.batch, torch.ones(4, dtype=torch.bool))
        for a, b in zip((mean, var, alpha), again):
            self.assertTrue(torch.equal(a, b))

    def test_removed_stream_gets_no_weight_and_the_rest_are_renormalised(self):
        _, _, alpha = self.model(self.batch)
        keep = torch.tensor([True, False, True, True])
        _, _, masked = self.model(self.batch, keep)
        self.assertEqual(masked[..., 1].abs().max().item(), 0.0)
        expected = alpha[..., keep] / alpha[..., keep].sum(-1, keepdim=True)
        self.assertTrue(torch.allclose(masked[..., keep], expected))

    def test_removed_stream_has_no_effect_on_the_fused_vector(self):
        streams = self.model.encode(self.batch)
        keep = torch.tensor([True, True, False, True])
        fused, _ = self.model.fusion(streams, 0, keep)
        alpha = self.model.fusion(streams, 0, keep)[1]
        manual = sum(alpha[:, k, None] * streams[k] for k in (0, 1, 3))
        self.assertTrue(torch.allclose(fused, manual))

    def test_equal_gate_occlusion_gives_thirds(self):
        torch.manual_seed(0)
        model = QEGNN(gate_mode='equal', **CONFIG).eval()
        _, _, alpha = model(self.batch, torch.tensor([False, True, True, True]))
        self.assertTrue(torch.allclose(alpha[..., 1:], torch.full_like(alpha[..., 1:], 1 / 3)))

    def test_occlusion_shapes_and_full_prediction(self):
        full, dropped = occlude(self.model, self.batch)
        self.assertEqual((tuple(full.shape), tuple(dropped.shape)), ((6, 12), (4, 6, 12)))
        self.assertTrue(torch.equal(full, self.model(self.batch)[0]))

    def test_molecule_weights_average_each_molecules_atoms(self):
        weights = molecule_weights(self.model, self.batch)
        _, _, alpha = self.model(self.batch)
        self.assertEqual(tuple(weights.shape), (6, 12, 4))
        self.assertTrue(torch.allclose(weights[2, 5], alpha[5, self.batch.batch == 2].mean(0)))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(6, 12)))

    def test_integrated_gradients_are_complete(self):
        model = QEGNN(**CONFIG).eval().double()
        batch = self.batch.clone()
        for key, value in batch:
            if torch.is_tensor(value) and value.is_floating_point():
                batch[key] = value.double()
        coarse, delta = integrate(model, batch, 8)
        fine, _ = integrate(model, batch, 512)
        self.assertEqual(tuple(fine.shape), (12, len(batch.x), batch.x.shape[1]))
        error = completeness_gap(fine, delta, batch.batch)
        self.assertLess(float(error.max()),
                        float(completeness_gap(coarse, delta, batch.batch).max()))
        self.assertTrue(bool(converged(error, delta).all()), float(error.max()))

    def test_batched_attributions_equal_single_molecule_ones(self):
        together, _ = integrate(self.model, self.batch, 16)
        alone, _ = integrate(self.model, Batch.from_data_list([self.graphs[1]]), 16)
        mask = self.batch.batch == 1
        self.assertTrue(torch.allclose(together[:, mask], alone, atol=1e-4))

    def test_explain_keeps_molecule_order_and_raises_steps(self):
        attributions, delta, gap, steps = explain(
            self.model, self.graphs, torch.device('cpu'), start_steps=2, max_steps=64,
            batch_size=4)
        for graph, part in zip(self.graphs, attributions):
            self.assertEqual(part.shape[1], len(graph.x))
        self.assertTrue(set(steps.tolist()) <= {2, 4, 8, 16, 32, 64})
        passed = converged(gap, delta)
        self.assertTrue(bool((passed | (steps == 64)).all()))
        one = explain(self.model, self.graphs[3:4], torch.device('cpu'),
                      start_steps=int(steps[3]), max_steps=int(steps[3]))[0]
        self.assertTrue(torch.allclose(attributions[3], one[0], atol=1e-4))


class Checks(unittest.TestCase):
    def test_removal_mask(self):
        mask = removal_mask(torch.tensor([0.1, 0.9, 0.5, 0.9]), 2)
        self.assertEqual(mask.tolist(), [False, True, False, True])

    def test_rank_correlations(self):
        values = rank_correlations([torch.arange(5.0), torch.arange(5.0), torch.ones(5)],
                                   [torch.arange(5.0) ** 3, -torch.arange(5.0),
                                    torch.arange(5.0)])
        self.assertAlmostEqual(float(values[0]), 1.0)
        self.assertAlmostEqual(float(values[1]), -1.0)
        self.assertTrue(math.isnan(float(values[2])))

    def test_randomised_replaces_only_the_named_parts(self):
        torch.manual_seed(0)
        model = QEGNN(**CONFIG)
        with torch.no_grad():  # LayerNorm starts at constants: move every weight, as training would
            for parameter in model.parameters():
                parameter.add_(0.01)
        before = {k: v.clone() for k, v in model.state_dict().items()}

        def changed(stage):
            state = randomised(model, CONFIG, stage).state_dict()
            return {k.split('.')[0] for k in state if not torch.equal(state[k], before[k])}

        self.assertEqual(changed('heads'), {'heads'})
        self.assertEqual(changed('heads and fusion'), {'heads', 'pool', 'norm', 'fusion'})
        self.assertTrue({'stream_cov', 'stream_geom', 'heads'} <= changed('all weights'))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    def test_faithfulness_with_all_atoms_removed_is_method_independent(self):
        cache, splits = tiny_data()
        scaler = EnergyTermScaler.fit(cache, splits['train'])
        graphs = list(QM9Graphs(cache, splits['train'][:4], scaler))
        torch.manual_seed(0)
        model = QEGNN(**CONFIG)
        scores = [torch.rand(12, len(g.x)) for g in graphs]
        out = faithfulness(model, graphs, scores, [1.0], 2, torch.device('cpu'),
                           batch_size=3)
        self.assertEqual(tuple(out.shape), (1, 3, 4, 12))
        for method in (1, 2):
            self.assertTrue(torch.allclose(out[0, 0], out[0, method], atol=1e-5))
        empty = Batch.from_data_list(graphs)
        full = model(empty)[0]
        empty.x = torch.zeros_like(empty.x)
        self.assertTrue(torch.allclose(out[0, 0], (model(empty)[0] - full).abs(), atol=1e-5))


if __name__ == '__main__':
    unittest.main()
