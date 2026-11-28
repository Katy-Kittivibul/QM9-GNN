import contextlib
import io
import math
import os
import sys
import tempfile
import unittest

import torch  # noqa: I001  (before rdkit and scipy)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from tests.test_train import config, tiny_data
from training.evaluate import evaluate_run
from training.train import train
from uncertainty import metrics, report
from uncertainty.conformal import conformal_quantile, scores
from uncertainty.ensemble import combine


def gaussian_sample(n, seed, tasks=2):
    """Targets drawn from the predicted distributions, so the predictions are calibrated."""
    g = torch.Generator().manual_seed(seed)
    mean = torch.randn(n, tasks, generator=g, dtype=torch.float64)
    sigma = torch.rand(n, tasks, generator=g, dtype=torch.float64) + 0.2
    y = mean + sigma * torch.randn(n, tasks, generator=g, dtype=torch.float64)
    return y, mean, sigma ** 2


class Ensemble(unittest.TestCase):
    def test_moments_of_the_mixture(self):
        means = torch.tensor([[[1.0]], [[3.0]]])
        variances = torch.tensor([[[0.5]], [[1.5]]])
        mean, var = combine(means, variances)
        self.assertEqual((float(mean), float(var)), (2.0, 2.0))  # 1.0 mean var + 1.0 spread

    def test_one_member_is_unchanged(self):
        _, mean, var = gaussian_sample(20, 0)
        out_mean, out_var = combine(mean[None], var[None])
        self.assertTrue(torch.equal(out_mean, mean) and torch.equal(out_var, var))


class Conformal(unittest.TestCase):
    def test_quantile_is_the_right_order_statistic(self):
        values = torch.arange(1.0, 10.0)[torch.randperm(9)][:, None]  # n = 9
        self.assertEqual(float(conformal_quantile(values, 0.5)), 5.0)
        self.assertEqual(float(conformal_quantile(values, 0.9)), 9.0)
        self.assertEqual(float(conformal_quantile(values, 0.85)), 9.0)
        self.assertEqual(float(conformal_quantile(values, 0.95)), math.inf)

    def test_coverage_is_restored_for_overconfident_predictions(self):
        y, mean, var = gaussian_sample(20000, 1)
        cal_y, cal_mean, cal_var = gaussian_sample(20000, 2)
        narrow, cal_narrow = var / 9, cal_var / 9
        raw = metrics.coverage(y, mean, metrics.gaussian_multiplier(0.9) * narrow.sqrt())
        q = conformal_quantile(scores(cal_y, cal_mean, cal_narrow), 0.9)
        fixed = metrics.coverage(y, mean, q * narrow.sqrt())
        self.assertTrue(bool((raw < 0.5).all()))
        self.assertTrue(torch.allclose(fixed, torch.full_like(fixed, 0.9), atol=0.01))


class Metrics(unittest.TestCase):
    def test_gaussian_multiplier(self):
        self.assertAlmostEqual(metrics.gaussian_multiplier(0.95), 1.959964, places=5)

    def test_calibrated_predictions_have_nominal_coverage(self):
        y, mean, var = gaussian_sample(40000, 3)
        for level in (0.5, 0.9):
            found = metrics.coverage(y, mean, metrics.gaussian_multiplier(level) * var.sqrt())
            self.assertTrue(torch.allclose(found, torch.full_like(found, level), atol=0.01))

    def test_nll_matches_the_formula_in_standardised_units(self):
        y, mean, var = gaussian_sample(50, 4)
        std = torch.tensor([2.0, 5.0], dtype=torch.float64)
        expected = (0.5 * (torch.log(2 * math.pi * var / std ** 2)
                           + (y - mean) ** 2 / var)).mean(0)
        self.assertTrue(torch.allclose(metrics.nll(y, mean, var, std), expected))

    def test_removal_and_ranking(self):
        error = torch.tensor([[4.0], [1.0], [3.0], [2.0]], dtype=torch.float64)
        self.assertEqual(metrics.remaining_error(error, error, [0.0, 0.5])[:, 0].tolist(),
                         [2.5, 1.5])
        self.assertEqual(metrics.remaining_error(-error, error, [0.5])[0, 0].item(), 3.5)
        self.assertAlmostEqual(float(metrics.rank_correlation(error ** 3, error)), 1.0)
        self.assertAlmostEqual(float(metrics.rank_correlation(-error, error)), -1.0)


class EndToEnd(unittest.TestCase):
    def test_trained_run_to_report(self):
        cache, splits = tiny_data()
        splits = {**splits, 'cal': splits['val'], 'test': splits['train'][:5]}
        with tempfile.TemporaryDirectory() as root:
            saved = report.RESULTS_DIR
            report.RESULTS_DIR = root
            self.addCleanup(setattr, report, 'RESULTS_DIR', saved)
            runs = {**report.MEMBERS, **report.EQUAL_GATE}
            for seed, run in enumerate(runs.values()):
                folder = os.path.join(root, run)
                with contextlib.redirect_stdout(io.StringIO()):
                    train(config('train.epochs=1'), seed, folder, cache=cache,
                          splits=splits, device=torch.device('cpu'))
                out = evaluate_run(folder, ['val', 'cal', 'test'], cache, splits,
                                   torch.device('cpu'))
            self.assertEqual(out['sets']['test']['ids'].tolist(), splits['test'])
            self.assertTrue(torch.equal(out['sets']['test']['y'],
                                        torch.stack([cache['data']['y'][i] for i in
                                                     splits['test']]).double()))
            with self.assertRaises(KeyError):
                evaluate_run(folder, ['large_test'], cache, splits, torch.device('cpu'))

            target = os.path.join(root, 'report')
            results = report.report('test', 'cal', target)
            self.assertEqual(sorted(os.listdir(target)),
                             ['intervals.csv', 'per_property.csv', 'reliability.png',
                              'selective.png', 'summary.md'])
            mean = torch.stack([results[m]['mae'] for m in report.MEMBERS]).mean(0)
            self.assertTrue(torch.allclose(results['single']['mae'], mean))
            with self.assertRaises(ValueError):
                report.report('cal', 'cal', target)


if __name__ == '__main__':
    unittest.main()
