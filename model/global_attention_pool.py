import torch
import torch.nn as nn
from torch_geometric.nn import GlobalAttention


class GlobalAttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.pool = GlobalAttention(
            gate_nn=nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, 1),
            ),
            nn=nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
            ),
        )

    def forward(self, h, batch):
        return self.pool(h, batch)


if __name__ == '__main__':
    torch.manual_seed(0)

    h = torch.randn(15, 64)
    batch = torch.tensor([0,0,0,0,0, 1,1,1,1,1, 2,2,2,2,2])

    model = GlobalAttentionPooling(hidden_dim=64)
    h_graph = model(h, batch)

    print(f"input  h:       {tuple(h.shape)}")
    print(f"output h_graph: {tuple(h_graph.shape)}")
    assert h_graph.shape == (3, 64), f"expected (3, 64), got {tuple(h_graph.shape)}"
    print("smoke test passed.")
