import torch
import torch.nn.functional as F
from torch_geometric.nn import radius_graph


def compute_edge_features_geometry(data):
    """Build radius graph and compute 5 edge features per edge."""
    edge_index_geom = radius_graph(data.pos, r=5.0)

    pos_i = data.pos[edge_index_geom[0]]
    pos_j = data.pos[edge_index_geom[1]]

    dist = torch.norm(pos_i - pos_j, dim=1)

    rbf_1 = torch.exp(-0.5 * ((dist - 1.0) / 0.5) ** 2)
    rbf_2 = torch.exp(-0.5 * ((dist - 2.0) / 0.5) ** 2)
    rbf_3 = torch.exp(-0.5 * ((dist - 3.0) / 0.5) ** 2)
    rbf_4 = torch.exp(-0.5 * ((dist - 4.0) / 0.5) ** 2)
    dist_norm = dist / 5.0

    edge_attr_geom = torch.stack([rbf_1, rbf_2, rbf_3, rbf_4, dist_norm], dim=1)

    return edge_index_geom, edge_attr_geom


if __name__ == "__main__":
    from torch_geometric.datasets import QM9

    dataset = QM9(root="/tmp/qm9")
    data = dataset[0]

    edge_index_geom, edge_attr_geom = compute_edge_features_geometry(data)

    print(f"edge_index_geom.shape: {edge_index_geom.shape}")
    print(f"edge_attr_geom.shape: {edge_attr_geom.shape}")
    print(f"edge_attr_geom[0]: {edge_attr_geom[0]}")
