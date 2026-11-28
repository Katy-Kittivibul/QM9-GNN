"""Accuracy, calibration, sharpness and usefulness of Gaussian predictions.

Inputs are [N, tasks] tensors; results are one value per task.
"""
from statistics import NormalDist

import torch
from scipy.stats import spearmanr

from training.losses import gaussian_nll


def mae(y, mean):
    return (y - mean).abs().mean(0)


def nll(y, mean, var, std):
    """Mean negative log-likelihood in standardised units (std [tasks] of the training
    targets), so that properties are comparable and match the training logs."""
    error = (y - mean) / std
    return gaussian_nll(torch.zeros_like(error), var / std ** 2, error).mean(0)


def gaussian_multiplier(level):
    """Half-width, in sigmas, of the central interval holding `level` of a Gaussian."""
    return NormalDist().inv_cdf(0.5 * (1.0 + level))


def coverage(y, mean, half_width):
    """Share of targets inside mean +- half_width."""
    return ((y - mean).abs() <= half_width).double().mean(0)


def rank_correlation(uncertainty, error):
    """Spearman correlation between predicted uncertainty and absolute error."""
    return torch.tensor([float(spearmanr(uncertainty[:, t].numpy(), error[:, t].numpy())[0])
                         for t in range(error.shape[1])], dtype=torch.float64)


def remaining_error(uncertainty, error, fractions):
    """MAE of what is left after removing the given fractions of most uncertain molecules
    -> [len(fractions), tasks]. Passing the error itself as uncertainty gives the best
    any ranking could do."""
    order = uncertainty.argsort(dim=0, descending=True, stable=True)
    ranked = error.gather(0, order)
    return torch.stack([ranked[int(f * len(error)):].mean(0) for f in fractions])
