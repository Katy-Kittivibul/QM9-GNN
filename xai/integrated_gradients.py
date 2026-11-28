"""Integrated Gradients on the node features.

For each property, the attribution of node feature x_af is
    (x_af - 0) * integral over t in [0, 1] of d mean(t * x) / d x_af
with edges, distances and geometry held fixed. By the fundamental theorem of calculus
the attributions of a molecule add up to mean(x) - mean(0) (completeness). The integral
is a midpoint sum; the number of steps is doubled until that check passes. The outputs
swing widely along the path and ReLU gradients jump, so hundreds of steps are needed.

The zero baseline is a choice: an "atom" with no element, charge or other features.
"""
import torch
from torch_geometric.data import Batch

RELATIVE_TOLERANCE = 0.05   # of |mean(x) - mean(0)|
ABSOLUTE_TOLERANCE = 0.01   # model space (standard deviations), for small differences


def _with_x(batch, x):
    out = batch.clone()
    out.x = x
    return out


def integrate(model, batch, steps):
    """Midpoint-rule IG. Returns attributions [properties, atoms, features] and
    delta = mean(x) - mean(0) [B, properties], both in model space.

    Molecules in a batch do not interact, so the gradient of the summed outputs gives
    every molecule its own attribution."""
    model.eval()
    x = batch.x
    with torch.no_grad():
        delta = model(batch)[0] - model(_with_x(batch, torch.zeros_like(x)))[0]
    total = 0
    for k in range(steps):
        point = ((k + 0.5) / steps * x).requires_grad_(True)
        outputs = model(_with_x(batch, point))[0].sum(dim=0)  # [properties]
        # one vectorised backward pass for all properties
        each = torch.eye(len(outputs), device=outputs.device)
        total = total + torch.autograd.grad(outputs, point, each, is_grads_batched=True)[0]
    return total * x / steps, delta


def completeness_gap(attributions, delta, batch):
    """|sum of a molecule's attributions - delta| [B, properties]."""
    per_atom = attributions.sum(dim=2)  # [properties, atoms]
    sums = per_atom.new_zeros(len(delta), delta.shape[1])
    sums.index_add_(0, batch, per_atom.t())
    return (sums - delta).abs()


def converged(gap, delta):
    """Per molecule: does every property pass the completeness check?"""
    limit = torch.clamp(RELATIVE_TOLERANCE * delta.abs(), min=ABSOLUTE_TOLERANCE)
    return (gap <= limit).all(dim=1)


def explain(model, graphs, device, start_steps=256, max_steps=2048, batch_size=128):
    """Attributions of every molecule, with more steps for those that need them.

    Returns a list (one per graph) of attributions [properties, atoms, features], and
    delta, gap [N, properties] and steps [N]. Molecules still failing at max_steps keep
    their last result; their gap shows it."""
    n = len(graphs)
    attributions = [None] * n
    delta = gap = None
    steps_used = torch.zeros(n, dtype=torch.long)
    pending, steps = list(range(n)), start_steps
    while pending:
        failed = []
        for start in range(0, len(pending), batch_size):
            index = pending[start:start + batch_size]
            batch = Batch.from_data_list([graphs[i] for i in index]).to(device)
            attr, change = integrate(model, batch, steps)
            error = completeness_gap(attr, change, batch.batch)
            if delta is None:
                delta = torch.zeros(n, change.shape[1])
                gap = torch.zeros(n, change.shape[1])
            passed = converged(error, change).tolist()
            sizes = torch.bincount(batch.batch).tolist()
            for position, (i, part) in enumerate(zip(index, attr.split(sizes, dim=1))):
                attributions[i] = part.cpu()
                delta[i], gap[i] = change[position].cpu(), error[position].cpu()
                steps_used[i] = steps
                if not passed[position]:
                    failed.append(i)
        steps *= 2
        pending = failed if steps <= max_steps else []
    return attributions, delta, gap, steps_used
