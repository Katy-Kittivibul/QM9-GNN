"""Short runs that settle the Phase 3 model options on validation (never on test).

    python training/compare_design.py --seeds 0 1

Each variant trains on a random part of the main training set and is scored on the
whole main validation set. The runs are much shorter than the final ones, so the
result is indicative. Finished runs are skipped, so the command can be restarted.
"""
import argparse
import json
import os
import random
import sys
import time

import torch  # noqa: I001  (before rdkit)
from torch_geometric.loader import DataLoader

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import (EnergyTermScaler, QM9Graphs, load_cache, load_split,  # noqa: E402
                          targets_and_counts)
from data.targets import PROP_NAMES, TargetTransform  # noqa: E402
from model.qe_gnn import QEGNN  # noqa: E402
from training.losses import gaussian_nll, training_loss  # noqa: E402

OUT_DIR = os.path.join(PROJ_ROOT, 'results', 'design_comparison')

# name -> model options that differ from the baseline
VARIANTS = {
    'baseline': {'ncov_aggr': 'sum', 'polar_readout': 'sum', 'cv_readout': 'sum'},
    'ncov_mean': {'ncov_aggr': 'mean', 'polar_readout': 'sum', 'cv_readout': 'sum'},
    'polar_cv_attention': {'ncov_aggr': 'sum', 'polar_readout': 'attention',
                           'cv_readout': 'attention'},
}


@torch.no_grad()
def validate(model, loader, transform, device):
    """Per-property standardised MAE and NLL."""
    model.eval()
    errors, nlls = [], []
    for batch in loader:
        batch = batch.to(device)
        target = transform.transform(batch.y, batch.counts).float()
        mean, var, _ = model(batch)
        errors.append((mean - target).abs())
        nlls.append(gaussian_nll(mean, var, target))
    return torch.cat(errors).mean(0).cpu(), torch.cat(nlls).mean(0).cpu()


def run(options, seed, train_graphs, val_loader, transform, device, args):
    torch.manual_seed(seed)
    model = QEGNN(**options).to(device)
    loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, args.lr, total_steps=args.epochs * len(loader), pct_start=0.1,
        cycle_momentum=False)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, losses, norms = time.time(), [], []
        for batch in loader:
            batch = batch.to(device)
            target = transform.transform(batch.y, batch.counts).float()
            optimiser.zero_grad()
            mean, var, _ = model(batch)
            loss = training_loss(mean, var, target, epoch, args.warmup_epochs)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            if not torch.isfinite(norm):
                raise RuntimeError(f'non-finite gradient in epoch {epoch}')
            optimiser.step()
            schedule.step()
            losses.append(loss.detach())
            norms.append(norm.detach())
        mae, nll = validate(model, val_loader, transform, device)
        norms = torch.stack(norms)
        history.append({
            'epoch': epoch,
            'train_loss': float(torch.stack(losses).mean()),
            'val_mae': mae.tolist(),
            'val_nll': nll.tolist(),
            'grad_norm_median': float(norms.median()),
            'grad_norm_max': float(norms.max()),
            'seconds': time.time() - start,
        })
        print(f"  epoch {epoch:3d} | train {history[-1]['train_loss']:8.4f} | val MAE "
              f"{float(mae.mean()):.4f} | val NLL {float(nll.mean()):8.4f} | grad max "
              f"{history[-1]['grad_norm_max']:8.1f} | {history[-1]['seconds']:.0f}s", flush=True)
    return history


def summarise():
    results = {}
    for file in sorted(os.listdir(OUT_DIR)):
        if file.endswith('.json'):
            with open(os.path.join(OUT_DIR, file), encoding='utf-8') as f:
                record = json.load(f)
            results.setdefault(record['variant'], []).append(record['history'][-1])
    for key in ('val_mae', 'val_nll'):
        print(f'\n{key} after the last epoch, mean over seeds [each seed]')
        for p, name in enumerate(PROP_NAMES + ['mean']):
            row = []
            for variant, runs in results.items():
                values = [sum(r[key]) / 12 if name == 'mean' else r[key][p] for r in runs]
                each = ' '.join(f'{v:.4f}' for v in values)
                row.append(f'{variant} {sum(values) / len(values):.4f} [{each}]')
            print(f'{name:7s} ' + ' | '.join(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--train-size', type=int, default=10000)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--warmup-epochs', type=int, default=5, help='MSE-only epochs')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--clip', type=float, default=5.0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = load_cache()
    split = load_split('main')
    train_ids = random.Random(42).sample(split['train'], args.train_size)
    y, counts = targets_and_counts(cache, train_ids)
    transform = TargetTransform.fit(counts, y)
    scaler = EnergyTermScaler.fit(cache, train_ids)
    train_graphs = list(QM9Graphs(cache, train_ids, scaler))
    val_graphs = list(QM9Graphs(cache, split['val'], scaler))
    val_loader = DataLoader(val_graphs, batch_size=256)

    os.makedirs(OUT_DIR, exist_ok=True)
    for seed in args.seeds:
        for variant in args.variants:
            path = os.path.join(OUT_DIR, f'{variant}_seed{seed}.json')
            if os.path.exists(path):
                continue
            print(f'{variant}, seed {seed}', flush=True)
            history = run(VARIANTS[variant], seed, train_graphs, val_loader, transform,
                          device, args)
            with open(path, 'w', encoding='utf-8') as f:
                json.dump({'variant': variant, 'seed': seed, 'options': VARIANTS[variant],
                           'args': vars(args), 'history': history}, f, indent=1)
            if device.type == 'cuda':
                print(f'  peak GPU memory {torch.cuda.max_memory_allocated() / 1e6:.0f} MB')
    summarise()


if __name__ == '__main__':
    main()
