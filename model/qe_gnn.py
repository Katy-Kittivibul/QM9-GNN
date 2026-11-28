"""Four message-passing streams, a per-property fusion gate and probabilistic heads.

    mean, var, alpha = model(batch)   # [B, 12], [B, 12], [12, N, 4]

`batch` comes from `data.dataset.QM9Graphs`. Means and variances are in model space;
convert them with `data.targets.TargetTransform`.
"""
import torch
import torch.nn as nn

from data.dataset import ENERGY_COLUMNS
from data.features import (CONJ_FEATURES, COV_FEATURES, ELEMENT_SYMBOLS, GEOMETRY_CUTOFF,
                           NODE_FEATURES)
from data.targets import PROP_NAMES
from model.gineconv_stream import GINEConvStream
from model.orbital_fusion_gate import OrbitalFusionGate
from model.radial import GaussianBasis, cosine_cutoff
from model.readout import AttentionPool, GraphHead, SumHead

STREAM_NAMES = ['covalent', 'conjugation', 'noncovalent', 'geometry']
NCOV_RANGE = 13.0  # angstrom; the largest cached non-covalent pair is 12.04
# [elec, vdw, h_bond, is_14] plus both element one-hots, as served by QM9Graphs
NCOV_FEATURES = 4 + 2 * len(ELEMENT_SYMBOLS)
VDW_COLUMN = ENERGY_COLUMNS[1]

SUM_PROPERTIES = ['zpve', 'u0', 'u298', 'h298', 'g298']
ATTENTION_PROPERTIES = ['dipole', 'homo', 'lumo', 'gap', 'r2']
READOUTS = ('sum', 'attention')


class QEGNN(nn.Module):
    def __init__(self, hidden_dim=128, num_layers=3, dropout=0.0, activation='relu',
                 gate_mode='learned', ncov_aggr='sum', polar_readout='sum', cv_readout='sum',
                 geom_basis=32, ncov_basis=48, vdw_clip=None):
        """vdw_clip: optional bound, in training-set standard deviations, on the scaled
        van der Waals edge feature."""
        super().__init__()
        if ncov_aggr not in ('sum', 'mean'):
            raise ValueError(f"ncov_aggr must be 'sum' or 'mean', not {ncov_aggr!r}")
        self.readouts = {name: 'sum' for name in SUM_PROPERTIES}
        self.readouts.update({name: 'attention' for name in ATTENTION_PROPERTIES})
        self.readouts.update({'polar': polar_readout, 'cv': cv_readout})
        if not set(self.readouts.values()) <= set(READOUTS):
            raise ValueError(f'readouts must be one of {READOUTS}')
        self.vdw_clip = vdw_clip

        self.geom_basis = GaussianBasis(GEOMETRY_CUTOFF, geom_basis)
        self.ncov_basis = GaussianBasis(NCOV_RANGE, ncov_basis)

        def stream(edge_dim, aggr='sum'):
            return GINEConvStream(len(NODE_FEATURES), hidden_dim, edge_dim, num_layers,
                                  dropout, activation, aggr)

        self.stream_cov = stream(len(COV_FEATURES))
        self.stream_conj = stream(len(CONJ_FEATURES))
        self.stream_ncov = stream(NCOV_FEATURES + ncov_basis, ncov_aggr)
        self.stream_geom = stream(geom_basis)

        self.fusion = OrbitalFusionGate(hidden_dim, len(STREAM_NAMES), len(PROP_NAMES),
                                        gate_mode)
        self.norm = nn.LayerNorm(hidden_dim)
        self.pool = AttentionPool(hidden_dim)
        self.heads = nn.ModuleDict({
            name: SumHead(hidden_dim) if self.readouts[name] == 'sum' else GraphHead(hidden_dim)
            for name in PROP_NAMES
        })

    def encode(self, data):
        """Per-atom representation of each stream, in STREAM_NAMES order."""
        ncov_attr = data.edge_attr_ncov
        if self.vdw_clip is not None:
            ncov_attr = ncov_attr.clone()
            ncov_attr[:, VDW_COLUMN] = ncov_attr[:, VDW_COLUMN].clamp(-self.vdw_clip,
                                                                      self.vdw_clip)
        ncov_attr = torch.cat([ncov_attr, self.ncov_basis(data.dist_ncov)], dim=-1)
        return [
            self.stream_cov(data.x, data.edge_index, data.edge_attr),
            self.stream_conj(data.x, data.edge_index_conj, data.edge_attr_conj),
            self.stream_ncov(data.x, data.edge_index_ncov, ncov_attr),
            self.stream_geom(data.x, data.edge_index_geom, self.geom_basis(data.dist_geom),
                             cosine_cutoff(data.dist_geom, GEOMETRY_CUTOFF)),
        ]

    def forward(self, data, keep=None):
        """keep: optional bool [4] in STREAM_NAMES order, for switching streams off."""
        return self.decode(self.encode(data), data, keep)

    def decode(self, streams, data, keep=None):
        """Fuse the stream representations and apply the heads."""
        batch, size = data.batch, None
        if batch is None:  # a single graph that was not batched
            batch, size = data.x.new_zeros(len(data.x), dtype=torch.long), 1
        else:
            size = data.num_graphs

        means, variances, alphas = [], [], []
        for task_idx, name in enumerate(PROP_NAMES):
            fused, alpha = self.fusion(streams, task_idx, keep)
            fused = self.norm(fused)
            if self.readouts[name] == 'sum':
                mean, var = self.heads[name](fused, batch, size)
            else:
                mean, var = self.heads[name](self.pool(fused, batch, dim_size=size))
            means.append(mean)
            variances.append(var)
            alphas.append(alpha)

        return torch.stack(means, dim=-1), torch.stack(variances, dim=-1), torch.stack(alphas)
