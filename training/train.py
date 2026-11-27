"""Train one run.

    python training/train.py --config configs/main.yaml --seed 0
    python training/train.py --config configs/main.yaml --seed 0 --resume

Writes results/<run_name>_seed<seed>/ with
    config.yaml   settings, seed and git commit
    log.csv       one row per epoch
    last.pt       everything needed to resume
    best.pt       model with the lowest mean standardised validation MAE, plus the
                  target transform and energy-term scaler fitted on the training set
Only the training and validation sets are read.
"""
import argparse
import csv
import math
import os
import random
import subprocess
import sys
import time

import torch  # noqa: I001  (must be imported before numpy)
import numpy as np
import yaml
from torch_geometric.loader import DataLoader

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import (EnergyTermScaler, QM9Graphs, load_cache, load_split,  # noqa: E402
                          targets_and_counts)
from data.targets import PROP_NAMES, TargetTransform  # noqa: E402
from model.qe_gnn import QEGNN  # noqa: E402
from training.config import load_config  # noqa: E402
from training.losses import gaussian_nll, training_loss  # noqa: E402

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
RUN_FILES = ('config.yaml', 'log.csv', 'last.pt', 'best.pt')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def rng_state():
    state = {'python': random.getstate(), 'numpy': np.random.get_state(),
             'torch': torch.get_rng_state()}
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def git_commit():
    """Short commit hash, marked if tracked files differ from it."""
    def git(*command):
        return subprocess.run(['git', *command], cwd=PROJ_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        commit = git('rev-parse', '--short', 'HEAD')
        return commit + ('-modified' if git('status', '--porcelain', '-uno') else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def learning_rate_factor(step, steps_per_epoch, settings):
    """Multiple of the peak rate: linear warm-up, then cosine decay to lr_end."""
    warmup = settings['lr_warmup_epochs'] * steps_per_epoch
    total = settings['epochs'] * steps_per_epoch
    if step < warmup:
        start = settings['lr_start_factor']
        return start + (1.0 - start) * step / warmup
    end = settings['lr_end'] / settings['lr']
    progress = min((step - warmup) / max(total - 1 - warmup, 1), 1.0)
    return end + 0.5 * (1.0 - end) * (1.0 + math.cos(math.pi * progress))


def subset(ids, size):
    """The same random subset for every seed, so that runs see the same molecules."""
    return list(ids) if size is None else random.Random(42).sample(list(ids), size)


def save(obj, path):
    """Write through a temporary file, so an interruption cannot leave half a checkpoint."""
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def write_log(history, path):
    with open(path + '.tmp', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(path + '.tmp', path)


def best_checkpoint(last):
    keys = ('config', 'seed', 'commit', 'model', 'transform', 'scaler', 'epoch', 'best_mae')
    return {key: last[key] for key in keys}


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
    return torch.cat(errors).double().mean(0).cpu(), torch.cat(nlls).double().mean(0).cpu()


def train_epoch(model, loader, optimiser, scheduler, transform, device, epoch, settings):
    model.train()
    losses, norms = [], []
    for batch in loader:
        batch = batch.to(device)
        target = transform.transform(batch.y, batch.counts).float()
        optimiser.zero_grad()
        mean, var, _ = model(batch)
        loss = training_loss(mean, var, target, epoch, settings['mse_warmup_epochs'],
                             settings['nll_ramp_epochs'])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings['clip_norm'])
        if not torch.isfinite(norm):
            raise RuntimeError(f'non-finite gradient in epoch {epoch} (loss {loss.item()})')
        optimiser.step()
        scheduler.step()
        losses.append(loss.detach())
        norms.append(norm.detach())
    norms = torch.stack(norms)
    return {
        'train_loss': float(torch.stack(losses).mean()),
        'grad_norm_median': float(norms.median()),
        'grad_norm_max': float(norms.max()),
        'clipped_fraction': float((norms > settings['clip_norm']).float().mean()),
    }


def train(config, seed, run_dir, resume=False, overwrite=False, stop_after=None,
          cache=None, splits=None, device=None):
    """Returns the per-epoch history. stop_after ends the session after that epoch."""
    if resume and overwrite:
        raise ValueError('--resume and --overwrite exclude each other')
    last_path = os.path.join(run_dir, 'last.pt')
    best_path = os.path.join(run_dir, 'best.pt')
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # decide about the run folder before the slow data loading
    state = None
    if resume:
        if not os.path.exists(last_path):
            raise FileNotFoundError(f'nothing to resume: {last_path} does not exist')
        state = torch.load(last_path, map_location='cpu', weights_only=False)
        if state['config'] != config or state['seed'] != seed:
            raise ValueError(f'config or seed differs from the run in {run_dir}')
    elif os.path.isdir(run_dir) and os.listdir(run_dir) and not overwrite:
        raise FileExistsError(f'{run_dir} is not empty. Use --resume to continue it or '
                              '--overwrite to replace it.')

    settings = config['train']
    seed_everything(seed)
    cache = load_cache() if cache is None else cache
    splits = load_split(config['data']['split']) if splits is None else splits
    train_ids = subset(splits[config['data']['train_set']], config['data']['train_subset'])
    val_ids = subset(splits[config['data']['val_set']], config['data']['val_subset'])
    if state is None:
        y, counts = targets_and_counts(cache, train_ids)
        transform = TargetTransform.fit(counts, y)
        scaler = EnergyTermScaler.fit(cache, train_ids)
    else:
        transform = TargetTransform.from_state_dict(state['transform'])
        scaler = EnergyTermScaler.from_state_dict(state['scaler'])

    # building every graph once costs seconds and then makes each epoch much faster
    train_graphs = list(QM9Graphs(cache, train_ids, scaler))
    val_loader = DataLoader(list(QM9Graphs(cache, val_ids, scaler)),
                            batch_size=settings['eval_batch_size'])
    order = torch.Generator()
    train_loader = DataLoader(train_graphs, batch_size=settings['batch_size'], shuffle=True,
                              generator=order)

    model = QEGNN(**config['model']).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda step: learning_rate_factor(step, steps, settings))

    history, best_mae, best_epoch, commit = [], float('inf'), 0, git_commit()
    if state is not None:
        model.load_state_dict(state['model'])
        optimiser.load_state_dict(state['optimiser'])
        scheduler.load_state_dict(state['scheduler'])
        history, best_mae = state['history'], state['best_mae']
        best_epoch = state['best_epoch']
        if state['commit'] != commit:
            print(f"warning: run started at commit {state['commit']}, now at {commit}")
        commit = state['commit']
        set_rng_state(state['rng'])
        # repairs best.pt if the run stopped between writing the two checkpoints
        if best_epoch == state['epoch']:
            save(best_checkpoint(state), best_path)
    else:
        os.makedirs(run_dir, exist_ok=True)
        for name in RUN_FILES:  # only these are replaced under --overwrite
            if os.path.exists(os.path.join(run_dir, name)):
                os.remove(os.path.join(run_dir, name))
        with open(os.path.join(run_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
            yaml.safe_dump({**config, 'seed': seed, 'commit': commit}, f, sort_keys=False)

    print(f'{run_dir} | {device} | commit {commit} | train {len(train_ids)} | '
          f'val {len(val_ids)} | epochs {len(history)} of {settings["epochs"]} done',
          flush=True)

    for epoch in range(len(history) + 1, settings['epochs'] + 1):
        start = time.time()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        # the shuffle depends only on seed and epoch, so a resumed run sees the same order
        order.manual_seed(seed * 100_003 + epoch)
        lr = optimiser.param_groups[0]['lr']
        stats = train_epoch(model, train_loader, optimiser, scheduler, transform, device,
                            epoch, settings)
        mae, nll = validate(model, val_loader, transform, device)
        mae_mean = float(mae.mean())

        row = {'epoch': epoch, 'lr': lr, **stats, 'val_mae_std': mae_mean,
               'val_nll': float(nll.mean()), 'seconds': time.time() - start,
               'peak_gpu_mb': (torch.cuda.max_memory_allocated(device) / 1e6
                               if device.type == 'cuda' else 0.0)}
        # MAE in physical units, NLL in standardised units
        row.update({f'mae_{n}': float(v) for n, v in zip(PROP_NAMES, mae * transform.std)})
        row.update({f'nll_{n}': float(v) for n, v in zip(PROP_NAMES, nll)})
        history.append(row)

        improved = mae_mean < best_mae
        if improved:
            best_mae, best_epoch = mae_mean, epoch
        checkpoint = {
            'config': config, 'seed': seed, 'commit': commit, 'epoch': epoch,
            'model': model.state_dict(), 'optimiser': optimiser.state_dict(),
            'scheduler': scheduler.state_dict(), 'rng': rng_state(),
            'transform': transform.state_dict(), 'scaler': scaler.state_dict(),
            'history': history, 'best_mae': best_mae, 'best_epoch': best_epoch,
        }
        save(checkpoint, last_path)
        if improved:
            save(best_checkpoint(checkpoint), best_path)
        write_log(history, os.path.join(run_dir, 'log.csv'))

        print(f"epoch {epoch:4d} | train {stats['train_loss']:8.4f} | val MAE {mae_mean:.4f}"
              f"{' *' if improved else '  '}| val NLL {row['val_nll']:8.4f} | u0 "
              f"{row['mae_u0']:.4f} eV | grad {stats['grad_norm_median']:.1f} | "
              f"{row['seconds']:.0f}s | {row['peak_gpu_mb']:.0f} MB", flush=True)
        if epoch == stop_after:
            break

    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--set', nargs='+', action='extend', default=[], dest='overrides',
                        metavar='KEY=VALUE', help='override config values')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--overwrite', action='store_true',
                        help='replace an existing run folder')
    parser.add_argument('--stop-after', type=int, metavar='EPOCH',
                        help='stop after this epoch; continue later with --resume')
    args = parser.parse_args()

    config = load_config(args.config, args.overrides)
    run_dir = os.path.join(RESULTS_DIR, f"{config['run_name']}_seed{args.seed}")
    train(config, args.seed, run_dir, args.resume, args.overwrite, args.stop_after)


if __name__ == '__main__':
    main()
