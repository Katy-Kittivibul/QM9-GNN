"""Tests of the explanations themselves (not unit tests; those are in tests/).

Faithfulness: if atoms ranked highest by an explanation matter most, setting their node
features to the baseline should change the prediction more than doing so to random atoms.
Sanity: explanations of a model with random weights should differ from those of the
trained model. Agreement and stability are rank correlations between explanations.
"""
import copy

import torch
from scipy.stats import spearmanr
from torch_geometric.data import Batch

from model.qe_gnn import QEGNN

METHODS = ('attribution', 'random', 'heavy first')
RANDOMISATIONS = ('heads', 'heads and fusion', 'all weights')
HYDROGEN = 0  # column of the element one-hot


def removal_mask(scores, k):
    """Bool mask of the k atoms with the highest score (ties broken by atom order)."""
    mask = torch.zeros(len(scores), dtype=torch.bool)
    mask[scores.argsort(descending=True, stable=True)[:k]] = True
    return mask


@torch.no_grad()
def faithfulness(model, graphs, scores, fractions, draws, device, seed=0, batch_size=256):
    """Mean |change of prediction| when a fraction of each molecule's atoms loses its
    node features. scores: per graph [properties, atoms], higher = more important.

    Returns [fractions, methods, molecules, properties] in model space. 'random' picks
    atoms uniformly; 'heavy first' picks random non-hydrogen atoms before any hydrogen,
    a control that needs no model. Both are averaged over `draws`."""
    model.eval()
    n_tasks = scores[0].shape[0]
    out = torch.zeros(len(fractions), len(METHODS), len(graphs), n_tasks)
    generator = torch.Generator().manual_seed(seed)
    for start in range(0, len(graphs), batch_size):
        part = graphs[start:start + batch_size]
        rows = slice(start, start + len(part))
        batch = Batch.from_data_list(part).to(device)
        full = model(batch)[0]

        def change(masks):
            masked = batch.clone()
            masked.x = batch.x.masked_fill(torch.cat(masks).to(device)[:, None], 0.0)
            return (model(masked)[0] - full).abs().cpu()

        sizes = [len(g.x) for g in part]
        for f, fraction in enumerate(fractions):
            counts = [max(1, round(fraction * size)) for size in sizes]
            for t in range(n_tasks):  # every property has its own ranking
                masks = [removal_mask(scores[start + i][t], counts[i])
                         for i in range(len(part))]
                out[f, 0, rows, t] = change(masks)[:, t]
            for _ in range(draws):
                uniform = [torch.rand(size, generator=generator) for size in sizes]
                heavy = [noise + (g.x[:, HYDROGEN] == 0)
                         for noise, g in zip(uniform, part)]
                for method, ranking in ((1, uniform), (2, heavy)):
                    masks = [removal_mask(r, k) for r, k in zip(ranking, counts)]
                    out[f, method, rows] += change(masks) / draws
    return out


def randomised(model, config, stage, seed=12345):
    """Copy of the model with part of its weights replaced by a fresh initialisation."""
    if stage not in RANDOMISATIONS:
        raise ValueError(f'stage must be one of {RANDOMISATIONS}')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        fresh = QEGNN(**config)
    fresh.to(next(model.parameters()).device).eval()
    if stage == 'all weights':
        return fresh
    out = copy.deepcopy(model)
    names = ['heads'] if stage == 'heads' else ['heads', 'pool', 'norm', 'fusion']
    for name in names:
        getattr(out, name).load_state_dict(getattr(fresh, name).state_dict())
    return out


def rank_correlations(a, b):
    """Spearman correlation of a[i] with b[i] for every row; nan if a row is constant."""
    values = []
    for left, right in zip(a, b):
        if len(left) < 2 or left.min() == left.max() or right.min() == right.max():
            values.append(float('nan'))
        else:
            values.append(float(spearmanr(left.numpy(), right.numpy())[0]))
    return torch.tensor(values, dtype=torch.float64)
