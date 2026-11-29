import os
import sys
import unittest

import torch  # noqa: I001  (before scipy)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from uncertainty.size_shift import auroc, describe, streams  # noqa: E402


class SizeShift(unittest.TestCase):
    def test_auroc(self):
        low = torch.tensor([[0.0, 3.0, 1.0], [1.0, 4.0, 1.0]])
        high = torch.tensor([[2.0, 1.0, 1.0], [3.0, 2.0, 1.0], [4.0, 0.0, 1.0]])
        self.assertEqual(auroc(low, high).tolist(), [1.0, 0.0, 0.5])

    def test_describe_signs_the_bias_and_scores_the_baseline(self):
        y = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=torch.float64)
        prediction = {'sets': {'a': {
            'y': y, 'mean': y + torch.tensor([1.0, -2.0]),
            'var': torch.tensor([[1.0, 4.0], [4.0, 4.0], [9.0, 4.0]], dtype=torch.float64)}}}
        out = describe(prediction, 'a', y + 5.0)
        self.assertEqual(out['bias'].tolist(), [1.0, -2.0])
        self.assertEqual(out['sigma'].tolist(), [2.0, 2.0])
        self.assertEqual(out['baseline_mae'].tolist(), [5.0, 5.0])
        # a constant offset leaves the correlation at one
        self.assertTrue(torch.allclose(out['correlation'], torch.ones(2).double()))
        self.assertEqual(out['mean_true'].tolist(), [1.0, 1.0])
        self.assertEqual(out['mean_predicted'].tolist(), [2.0, -1.0])

    def test_streams_report_error_without_each_stream(self):
        # two molecules, one property, two streams; dropping stream 1 doubles the error
        member = {'weights': torch.tensor([[[0.2, 0.8]], [[0.4, 0.6]]]),
                  'full': torch.tensor([[1.0], [1.0]]),
                  'dropped': torch.tensor([[[1.0], [2.0]], [[1.0], [2.0]]]),
                  'target': torch.zeros(2, 1), 'std': torch.tensor([3.0])}
        out = streams(member)
        self.assertTrue(torch.allclose(out['gate'], torch.tensor([[0.3, 0.7]]).double()))
        self.assertEqual(out['change'].tolist(), [[0.0, 1.0]])
        self.assertEqual(out['mae_ratio'].tolist(), [[1.0, 2.0]])


if __name__ == '__main__':
    unittest.main()
