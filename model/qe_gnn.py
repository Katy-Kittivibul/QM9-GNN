import sys
import os
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.gineconv_stream import GINEConvStream
from model.orbital_fusion_gate import OrbitalFusionGate
from model.global_attention_pool import GlobalAttentionPooling
from model.multitask_heads import MultiTaskHeads


class QEGNN(nn.Module):
    def __init__(self, hidden_dim=64, num_layers=3, dropout=0.0, activation='relu', n_tasks=12):
        super().__init__()
        self.n_tasks = n_tasks
        self.stream_cov  = GINEConvStream(hidden_dim, edge_feat_dim=11, num_layers=num_layers,
                                          dropout=dropout, activation=activation)
        self.stream_conj = GINEConvStream(hidden_dim, edge_feat_dim=4,  num_layers=num_layers,
                                          dropout=dropout, activation=activation)
        self.stream_ncov = GINEConvStream(hidden_dim, edge_feat_dim=5,  num_layers=num_layers,
                                          dropout=dropout, activation=activation)
        self.stream_geom = GINEConvStream(hidden_dim, edge_feat_dim=5,  num_layers=num_layers,
                                          dropout=dropout, activation=activation)
        self.fusion = OrbitalFusionGate(hidden_dim, n_streams=4, n_tasks=n_tasks)
        self.pool   = GlobalAttentionPooling(hidden_dim)
        self.heads  = MultiTaskHeads(hidden_dim, n_tasks=n_tasks)
        self.norm   = nn.LayerNorm(hidden_dim)

    def forward(self, data):
        h_cov  = self.stream_cov(data.x, data.edge_index, data.edge_attr)
        h_conj = self.stream_conj(data.x, data.edge_index, data.edge_attr_conj)
        h_ncov = self.stream_ncov(data.x, data.edge_index_ncov, data.edge_attr_ncov)
        h_geom = self.stream_geom(data.x, data.edge_index_geom, data.edge_attr_geom)

        preds_list  = []
        alphas_list = []

        for task_idx in range(self.n_tasks):
            h_fused, alpha = self.fusion(h_cov, h_conj, h_ncov, h_geom, task_idx)
            h_fused = self.norm(h_fused)
            h_graph = self.pool(h_fused, data.batch)
            pred = self.heads.heads[task_idx](h_graph)   # [B, 1]
            preds_list.append(pred)
            alphas_list.append(alpha)

        preds  = torch.cat(preds_list, dim=-1)           # [B, 12]
        alphas = torch.stack(alphas_list, dim=0)          # [12, N, 4]

        return preds, alphas

    def forward_with_x(self, data, x_override, task_idx):
        """Forward pass for a single task using x_override. Used by manual IG."""
        h_cov  = self.stream_cov(x_override, data.edge_index, data.edge_attr)
        h_conj = self.stream_conj(x_override, data.edge_index, data.edge_attr_conj)
        h_ncov = self.stream_ncov(x_override, data.edge_index_ncov, data.edge_attr_ncov)
        h_geom = self.stream_geom(x_override, data.edge_index_geom, data.edge_attr_geom)

        h_fused, alpha = self.fusion(h_cov, h_conj, h_ncov, h_geom, task_idx)
        h_fused = self.norm(h_fused)
        h_graph = self.pool(h_fused, data.batch)
        pred    = self.heads.heads[task_idx](h_graph)     # [B, 1]

        return pred, alpha


if __name__ == '__main__':
    from torch_geometric.datasets import QM9
    from torch_geometric.data import Batch

    from data.dataset_loader import _mol_from_pyg_data, _augment_data
    from data.edge_features_conjugation import compute_edge_attr_conj
    from data.edge_features_noncovalent import compute_edge_attr_ncov
    from data.edge_features_geometry import compute_edge_features_geometry

    root = sys.argv[1] if len(sys.argv) > 1 else './qm9_data'
    dataset = QM9(root=root)

    samples = []
    collected = 0
    for i in range(len(dataset)):
        raw = dataset[i]
        mol = _mol_from_pyg_data(raw)
        if mol is None:
            continue

        data = _augment_data(raw)
        data.edge_attr_conj = compute_edge_attr_conj(data, mol)
        edge_index_ncov, edge_attr_ncov = compute_edge_attr_ncov(data, mol)
        data.edge_index_ncov = edge_index_ncov
        data.edge_attr_ncov  = edge_attr_ncov
        edge_index_geom, edge_attr_geom = compute_edge_features_geometry(data)
        data.edge_index_geom = edge_index_geom
        data.edge_attr_geom  = edge_attr_geom

        samples.append(data)
        collected += 1
        if collected == 2:
            break

    batch = Batch.from_data_list(samples)

    model = QEGNN(hidden_dim=64, num_layers=3)
    model.eval()
    with torch.no_grad():
        preds, alphas = model(batch)

    print(f"preds shape:   {tuple(preds.shape)}")
    print(f"alphas shape:  {tuple(alphas.shape)}")
    assert preds.shape[1] == 12,                               f"expected preds [:, 12], got {tuple(preds.shape)}"
    assert alphas.shape == (12, batch.x.shape[0], 4),          f"expected alphas [12, N, 4], got {tuple(alphas.shape)}"
    print("smoke test passed.")
