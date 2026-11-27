"""Training loss: MSE for the first epochs, then Gaussian negative log-likelihood.

All inputs are [B, tasks] in model space. Every property has equal weight, because the
targets are standardised.
"""
import math

import torch


def gaussian_nll(mean, var, target):
    """Elementwise negative log-likelihood of target under N(mean, var)."""
    return 0.5 * (math.log(2 * math.pi) + torch.log(var) + (target - mean) ** 2 / var)


def training_loss(mean, var, target, epoch, warmup_epochs):
    """Epochs count from 1. The warm-up lets the means settle before variances train."""
    if epoch <= warmup_epochs:
        return ((mean - target) ** 2).mean()
    return gaussian_nll(mean, var, target).mean()
