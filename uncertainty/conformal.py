"""Split conformal prediction with the score |y - mean| / sigma, one property at a time.

On a calibration set of n molecules, take the k-th smallest score with
k = ceil((n + 1) * level). The interval mean +- q * sigma then contains a new target with
probability at least `level`, on average over calibration and test draws, provided the
calibration and test molecules are exchangeable. It is not a guarantee per molecule.
"""
import math

import torch


def scores(y, mean, var):
    return (y - mean).abs() / var.sqrt()


def conformal_quantile(calibration_scores, level):
    """Scores [n, tasks] -> multiplier q [tasks]; infinite if n is too small for level."""
    n = len(calibration_scores)
    # rounding stops 10 * 0.9 = 9.000000000000002 from becoming k = 10
    k = math.ceil(round((n + 1) * level, 9))
    if k > n:
        return torch.full(calibration_scores.shape[1:], math.inf,
                          dtype=calibration_scores.dtype)
    return calibration_scores.sort(0).values[k - 1]
