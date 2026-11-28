"""Per-atom, per-property weighting of the stream representations."""
import torch
import torch.nn as nn

GATE_MODES = ('learned', 'equal')


class OrbitalFusionGate(nn.Module):
    """h = sum_k alpha_k h_k, with alpha from a gate network or fixed at 1 / n_streams."""

    def __init__(self, hidden_dim, n_streams=4, n_tasks=12, mode='learned'):
        super().__init__()
        if mode not in GATE_MODES:
            raise ValueError(f'gate_mode must be one of {GATE_MODES}, not {mode!r}')
        self.n_streams, self.mode = n_streams, mode
        if mode == 'learned':
            self.property_embed = nn.Embedding(n_tasks, 16)
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * n_streams + 16, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, n_streams),
            )

    def forward(self, streams, task_idx, keep=None):
        """streams: list of [N, hidden] -> fused [N, hidden], alpha [N, n_streams].
        keep: optional bool [n_streams]; a False stream gets zero weight (the gate
        still reads all representations)."""
        stacked = torch.stack(streams, dim=1)  # [N, S, hidden]
        n_atoms = stacked.shape[0]
        if self.mode == 'equal':
            logits = stacked.new_zeros((n_atoms, self.n_streams))
        else:
            task = self.property_embed.weight[task_idx].expand(n_atoms, -1)
            logits = self.gate(torch.cat([stacked.flatten(1), task], dim=-1))
        if keep is not None:
            # zero weight for removed streams, the rest renormalised to sum to one
            logits = logits.masked_fill(~keep.to(logits.device), float('-inf'))
        alpha = logits.softmax(dim=-1)
        return (alpha.unsqueeze(-1) * stacked).sum(dim=1), alpha
