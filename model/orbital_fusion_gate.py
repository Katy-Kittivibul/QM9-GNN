import torch
import torch.nn as nn
import torch.nn.functional as F


class OrbitalFusionGate(nn.Module):
    def __init__(self, hidden_dim, n_streams=4, n_tasks=12):
        super().__init__()
        self.n_streams = n_streams
        self.property_embed = nn.Embedding(n_tasks, 16)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * n_streams + 16, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_streams),
        )

    def forward(self, h_cov, h_conj, h_ncov, h_geom, task_idx):
        N = h_cov.shape[0]
        task_tensor = torch.tensor(task_idx, device=h_cov.device)
        task_emb = self.property_embed(task_tensor)
        task_emb = task_emb.unsqueeze(0).expand(N, -1)          # [N, 16]
        gate_input = torch.cat([h_cov, h_conj, h_ncov, h_geom, task_emb], dim=-1)
        alpha = F.softmax(self.gate(gate_input), dim=-1)         # [N, 4]
        h_fused = (
            alpha[:, 0:1] * h_cov
            + alpha[:, 1:2] * h_conj
            + alpha[:, 2:3] * h_ncov
            + alpha[:, 3:4] * h_geom
        )
        return h_fused, alpha


if __name__ == '__main__':
    torch.manual_seed(0)

    h_cov  = torch.randn(10, 128)
    h_conj = torch.randn(10, 128)
    h_ncov = torch.randn(10, 128)
    h_geom = torch.randn(10, 128)

    model = OrbitalFusionGate(hidden_dim=128, n_streams=4, n_tasks=12)
    h_fused, alpha = model(h_cov, h_conj, h_ncov, h_geom, task_idx=0)

    print(f"h_fused shape: {tuple(h_fused.shape)}")
    print(f"alpha shape:   {tuple(alpha.shape)}")
    print(f"alpha row sums: {alpha.sum(dim=-1)}")
