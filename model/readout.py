"""Property heads. Each returns a mean and a positive variance per molecule.

SumHead: the molecule's mean is the sum of per-atom contributions, and its variance is
the sum of per-atom variances, so both grow with molecule size.
GraphHead: both come from a pooled molecule vector.

The variance outputs start at a constant (about 1 per molecule, the variance of a
standardised target), because the MSE warm-up gives them no gradient.
"""
import math

import torch
import torch.nn as nn
from torch.nn.functional import softplus
from torch_geometric.nn import AttentionalAggregation, global_add_pool

VARIANCE_FLOOR = 1e-6   # standardised units
TYPICAL_ATOMS = 18      # QM9 molecules including hydrogens; sets the initial variance


def _two_output_mlp(hidden_dim, initial_variance):
    last = nn.Linear(64, 2)
    with torch.no_grad():
        last.weight[1].zero_()
        last.bias[1] = math.log(math.expm1(initial_variance))  # inverse softplus
    return nn.Sequential(nn.Linear(hidden_dim, 64), nn.SiLU(), last)


class SumHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.mlp = _two_output_mlp(hidden_dim, 1.0 / TYPICAL_ATOMS)

    def forward(self, h, batch, size):
        mean, raw = self.mlp(h).unbind(dim=-1)  # [N] each
        mean = global_add_pool(mean.unsqueeze(-1), batch, size=size)
        var = global_add_pool(softplus(raw).unsqueeze(-1), batch, size=size)
        return mean.squeeze(-1), var.squeeze(-1) + VARIANCE_FLOOR


class GraphHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.mlp = _two_output_mlp(hidden_dim, 1.0)

    def forward(self, h_graph):
        mean, raw = self.mlp(h_graph).unbind(dim=-1)  # [B] each
        return mean, softplus(raw) + VARIANCE_FLOOR


class AttentionPool(AttentionalAggregation):
    def __init__(self, hidden_dim):
        super().__init__(
            gate_nn=nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
                                  nn.Linear(hidden_dim // 2, 1)),
            nn=nn.Linear(hidden_dim, hidden_dim),
        )
