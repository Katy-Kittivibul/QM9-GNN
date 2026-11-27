"""Training loss: MSE for the first epochs, then Gaussian negative log-likelihood
(switched at once, or blended over a few epochs).

All inputs are [B, tasks] in model space. Every property has equal weight, because the
targets are standardised.
"""
import math

import torch


def gaussian_nll(mean, var, target):
    """Elementwise negative log-likelihood of target under N(mean, var)."""
    return 0.5 * (math.log(2 * math.pi) + torch.log(var) + (target - mean) ** 2 / var)


def nll_weight(epoch, warmup_epochs, ramp_epochs):
    """Share of the likelihood in the loss: 0 during the warm-up, then rising to 1."""
    if epoch <= warmup_epochs:
        return 0.0
    return min((epoch - warmup_epochs) / (ramp_epochs + 1), 1.0)


def training_loss(mean, var, target, epoch, warmup_epochs, ramp_epochs=0):
    """Epochs count from 1. The warm-up lets the means settle before variances train;
    ramp_epochs optionally blends the two losses instead of switching at once."""
    weight = nll_weight(epoch, warmup_epochs, ramp_epochs)
    mse = ((mean - target) ** 2).mean()
    if weight == 0.0:
        return mse
    nll = gaussian_nll(mean, var, target).mean()
    return nll if weight == 1.0 else (1.0 - weight) * mse + weight * nll
