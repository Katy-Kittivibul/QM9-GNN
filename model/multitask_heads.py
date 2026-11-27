import torch
import torch.nn as nn


class MultiTaskHeads(nn.Module):
    def __init__(self, hidden_dim, n_tasks=12):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
            for _ in range(n_tasks)
        ])

    def forward(self, h_graph):
        return torch.cat([head(h_graph) for head in self.heads], dim=-1)


if __name__ == '__main__':
    torch.manual_seed(0)

    h_graph = torch.randn(8, 64)

    model = MultiTaskHeads(hidden_dim=64)
    preds = model(h_graph)

    print(f"input  h_graph: {tuple(h_graph.shape)}")
    print(f"output preds:   {tuple(preds.shape)}")
    assert preds.shape == (8, 12), f"expected (8, 12), got {tuple(preds.shape)}"
    print("smoke test passed.")
