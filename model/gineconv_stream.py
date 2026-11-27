import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv


class GINEConvStream(nn.Module):
    def __init__(self, hidden_dim, edge_feat_dim, num_layers=3, dropout=0.0,
                 activation='relu', input_node_dim=22):
        super().__init__()

        act_fn = nn.ReLU if activation == 'relu' else nn.SiLU

        self.input_proj = nn.Linear(input_node_dim, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                act_fn(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=edge_feat_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, edge_index, edge_attr):
        h = self.input_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.dropout(norm(conv(h, edge_index, edge_attr)))
        return h


if __name__ == '__main__':
    torch.manual_seed(0)

    x = torch.randn(10, 22)
    edge_index = torch.randint(0, 10, (2, 20))
    edge_attr = torch.randn(20, 11)

    model = GINEConvStream(hidden_dim=64, edge_feat_dim=11)
    h = model(x, edge_index, edge_attr)
    print(f"input  x:         {tuple(x.shape)}")
    print(f"output h:         {tuple(h.shape)}")
    assert h.shape == (10, 64), f"expected (10, 64), got {tuple(h.shape)}"
    print("smoke test passed.")
