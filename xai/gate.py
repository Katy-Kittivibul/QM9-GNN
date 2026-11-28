"""Stream weights of the fusion gate, averaged over the atoms of each molecule.

A weight says how much of a stream's representation enters the fused vector. It does not
account for the size of that representation or for what the heads do with it, which is
why it is compared with occlusion.
"""
import torch
from torch_geometric.utils import scatter


@torch.no_grad()
def molecule_weights(model, batch):
    """Mean gate weight per molecule: [B, properties, streams]."""
    _, _, alpha = model(batch)  # [properties, atoms, streams]
    per_molecule = scatter(alpha, batch.batch, dim=1, dim_size=batch.num_graphs,
                           reduce='mean')
    return per_molecule.permute(1, 0, 2)
