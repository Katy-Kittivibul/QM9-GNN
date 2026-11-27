"""Distance expansions used by the geometry and non-covalent streams."""
import math

import torch
import torch.nn as nn


class GaussianBasis(nn.Module):
    """Gaussians on an even grid from 0 to r_max, each as wide as the grid spacing."""

    def __init__(self, r_max, num_basis):
        super().__init__()
        self.register_buffer('centres', torch.linspace(0.0, r_max, num_basis))
        self.spacing = r_max / (num_basis - 1)

    def forward(self, distance):
        """distance [E] -> [E, num_basis]."""
        offset = (distance.unsqueeze(-1) - self.centres) / self.spacing
        return torch.exp(-0.5 * offset ** 2)


def cosine_cutoff(distance, cutoff):
    """1 at zero distance, falling smoothly to 0 (with zero slope) at the cutoff."""
    return 0.5 * (torch.cos(math.pi * distance.clamp(max=cutoff) / cutoff) + 1.0)
