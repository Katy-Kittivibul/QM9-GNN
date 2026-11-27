import torch
import torch.nn as nn
import torch.nn.functional as F


class UncertaintyLoss(nn.Module):
    def __init__(self, n_tasks=12):
        super().__init__()
        self.log_vars = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, preds, targets):
        log_vars = torch.clamp(self.log_vars, -5.0, 5.0)

        per_task_mse = torch.stack([
            F.mse_loss(preds[:, i], targets[:, i])
            for i in range(preds.shape[1])
        ])

        loss = (torch.exp(-log_vars) * per_task_mse + log_vars).sum()

        return loss, per_task_mse.detach()


if __name__ == '__main__':
    torch.manual_seed(0)

    preds   = torch.randn(8, 12)
    targets = torch.randn(8, 12)

    criterion = UncertaintyLoss(n_tasks=12)
    loss, per_task_mse = criterion(preds, targets)

    print(f"loss:          {loss.item():.6f}")
    print(f"log_vars:      {criterion.log_vars.detach().tolist()}")
    print(f"per_task_mse:  {per_task_mse.tolist()}")
    assert loss.shape == torch.Size([])
    assert per_task_mse.shape == (12,)
    print("smoke test passed.")
