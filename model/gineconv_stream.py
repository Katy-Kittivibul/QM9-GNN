"""One message-passing stream over one edge set."""
import torch.nn as nn
from torch_geometric.nn import GINEConv


class WeightedGINEConv(GINEConv):
    """GINEConv whose messages can be scaled by a per-edge weight.

    Scaling the whole message, not only the edge features, makes an edge's contribution
    vanish when its weight goes to zero (needed for a smooth distance cutoff).
    """

    def forward(self, x, edge_index, edge_attr, edge_weight=None):
        # PyG reads the next line to build `propagate`; without it edge_weight is rejected.
        # propagate_type: (x: Tensor, edge_attr: Tensor, edge_weight: OptTensor)
        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, edge_weight=edge_weight)
        return self.nn(out + (1 + self.eps) * x)

    def message(self, x_j, edge_attr, edge_weight):
        message = (x_j + self.lin(edge_attr)).relu()
        return message if edge_weight is None else message * edge_weight.unsqueeze(-1)


class GINEConvStream(nn.Module):
    def __init__(self, node_dim, hidden_dim, edge_dim, num_layers=3, dropout=0.0,
                 activation='relu', aggr='sum'):
        super().__init__()
        act_fn = {'relu': nn.ReLU, 'silu': nn.SiLU}[activation]
        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                act_fn(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(WeightedGINEConv(nn=mlp, edge_dim=edge_dim, aggr=aggr))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, edge_index, edge_attr, edge_weight=None):
        h = self.input_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.dropout(norm(conv(h, edge_index, edge_attr, edge_weight)))
        return h
