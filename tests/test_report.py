import os
import sys
import unittest

import torch  # noqa: I001  (before rdkit)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.check_charges import net_charges  # noqa: E402
from data.features import NODE_FEATURES  # noqa: E402
from tests.test_train import tiny_data  # noqa: E402
from training.summarise import run_facts  # noqa: E402


class Reports(unittest.TestCase):
    def test_net_charge_is_summed_per_molecule(self):
        cache, _ = tiny_data()
        column = NODE_FEATURES.index('formal_charge')
        self.assertEqual(set(net_charges(cache).values()), {0})
        offsets = cache['offsets']['node'].tolist()
        x = cache['data']['x']
        x[offsets[1], column] = 1.0                  # +1 on the second molecule
        x[offsets[2], column] = 1.0                  # +1 and -1 on the third cancel
        x[offsets[2] + 1, column] = -1.0
        x[offsets[-1] - 1, column] = -2.0            # last atom of the last molecule
        net = net_charges(cache)
        last = len(offsets) - 2
        self.assertEqual([net[0], net[1], net[2], net[last]], [0, 1, 0, -2])

    def test_checkpoint_epoch_is_the_lowest_error_not_the_lowest_likelihood(self):
        history = [{'epoch': float(k), 'val_mae_std': mae, 'val_nll': nll, 'seconds': 1800.0}
                   for k, (mae, nll) in enumerate(
                       [(0.9, -9.0), (0.8, 1.0), (0.7, 0.9), (0.6, 0.8), (0.5, 0.7),
                        (0.4, -2.0), (0.3, -1.0)], start=1)]
        facts = run_facts(history)
        self.assertEqual((facts['best']['epoch'], facts['nll_epoch']), (7.0, 6))
        self.assertEqual(facts['hours'], 3.5)


if __name__ == '__main__':
    unittest.main()
