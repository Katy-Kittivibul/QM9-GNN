import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.targets import ENERGY_IDX, TargetTransform, element_counts


class Targets(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.counts = torch.randint(0, 10, (200, 5), generator=g).double()
        self.true_refs = torch.tensor([-16.0, -1030.0, -1490.0, -2045.0, -2715.0],
                                      dtype=torch.float64)
        self.y = torch.randn(200, 12, generator=g, dtype=torch.float64) * 3 + 5
        noise = torch.randn(200, len(ENERGY_IDX), generator=g, dtype=torch.float64) * 0.5
        self.y[:, ENERGY_IDX] = (self.counts @ self.true_refs)[:, None] + noise
        self.tf = TargetTransform.fit(self.counts, self.y)

    def test_element_counts(self):
        z = torch.tensor([6, 8, 1, 1, 1, 1])
        self.assertEqual(element_counts(z).tolist(), [4, 1, 0, 1, 0])
        with self.assertRaises(ValueError):
            element_counts(torch.tensor([6, 16]))

    def test_reference_recovers_known_atom_energies(self):
        for column in ENERGY_IDX:
            self.assertTrue(torch.allclose(self.tf.refs[:, column], self.true_refs, atol=0.1))

    def test_reference_only_applies_to_energies(self):
        others = [i for i in range(12) if i not in ENERGY_IDX]
        self.assertEqual(float(self.tf.refs[:, others].abs().sum()), 0.0)

    def test_training_targets_are_standardised(self):
        z = self.tf.transform(self.y, self.counts)
        self.assertTrue(torch.allclose(z.mean(0), torch.zeros(12, dtype=torch.float64), atol=1e-8))
        self.assertTrue(torch.allclose(z.std(0), torch.ones(12, dtype=torch.float64), atol=1e-8))

    def test_inverse_returns_original(self):
        back = self.tf.inverse_mean(self.tf.transform(self.y, self.counts), self.counts)
        self.assertTrue(torch.allclose(back, self.y, atol=1e-8))

    def test_float32_model_output_keeps_precision(self):
        z = self.tf.transform(self.y, self.counts).float()
        back = self.tf.inverse_mean(z, self.counts)
        self.assertLess(float((back - self.y).abs().max()), 1e-5)

    def test_variance_scales_by_std_squared(self):
        var = torch.full((3, 12), 2.0)
        self.assertTrue(torch.allclose(self.tf.inverse_var(var),
                                       2.0 * self.tf.std.expand(3, 12) ** 2))

    def test_state_dict_round_trip(self):
        copy = TargetTransform.from_state_dict(self.tf.state_dict())
        self.assertTrue(torch.equal(copy.transform(self.y, self.counts),
                                    self.tf.transform(self.y, self.counts)))


if __name__ == '__main__':
    unittest.main()
