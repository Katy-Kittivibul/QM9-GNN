"""Short validation runs for the gradient clip, the switch to the likelihood and batch size.

    python training/tune_stability.py --seeds 0 1

Each variant changes one setting of the baseline and trains on 10,000 main-train
molecules. Runs go to results/tune_<variant>_seed<seed>; interrupted runs resume and
finished ones are only summarised.
"""
import argparse
import os
import sys

import torch  # noqa: I001  (before rdkit)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import load_cache  # noqa: E402
from training.config import load_config  # noqa: E402
from training.train import RESULTS_DIR, train  # noqa: E402

# the baseline is written out, so that later changes to configs/base.yaml do not move it
SHARED = ['data.train_subset=10000', 'train.epochs=30', 'train.lr=5.0e-4',
          'train.clip_norm=5.0', 'train.batch_size=64', 'train.nll_ramp_epochs=0']
VARIANTS = {
    'base': [],
    'clip100': ['train.clip_norm=100.0'],
    'ramp5': ['train.nll_ramp_epochs=5'],
    'lr1e-3': ['train.lr=1.0e-3'],
    'batch128': ['train.batch_size=128'],
    # added after the one-setting runs: the two changes that helped, together, and a
    # higher rate because the best one tested was the highest
    'lr1e-3_ramp5': ['train.lr=1.0e-3', 'train.nll_ramp_epochs=5'],
    'lr2e-3_ramp5': ['train.lr=2.0e-3', 'train.nll_ramp_epochs=5'],
}


def summary(history, warmup):
    """Final error, and how far the NLL epochs jump above the best error so far."""
    mae = [row['val_mae_std'] for row in history]
    jumps = [mae[k] / min(mae[:k]) - 1 for k in range(warmup, len(mae))]
    last = history[-1]
    return {
        'mae': mae[-1],
        'best': min(mae),
        'nll': last['val_nll'],
        'mean_jump': sum(max(j, 0) for j in jumps) / len(jumps),
        'max_jump': max(jumps),
        'clipped': sum(r['clipped_fraction'] for r in history[warmup:]) / len(jumps),
        'seconds': sum(r['seconds'] for r in history) / len(history),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', nargs='+', default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    args = parser.parse_args()

    cache = load_cache()
    results = {}
    for seed in args.seeds:
        for variant in args.variants:
            config = load_config(os.path.join(PROJ_ROOT, 'configs', 'main.yaml'),
                                 SHARED + VARIANTS[variant]
                                 + [f'run_name=tune_{variant}'])
            run_dir = os.path.join(RESULTS_DIR, f'tune_{variant}_seed{seed}')
            resume = os.path.exists(os.path.join(run_dir, 'last.pt'))
            history = train(config, seed, run_dir, resume=resume, cache=cache)
            results.setdefault(variant, []).append(
                summary(history, config['train']['mse_warmup_epochs']))

    print('\nmean over seeds (jumps: validation MAE above the best so far, NLL epochs)')
    for variant, runs in results.items():
        mean = {k: sum(r[k] for r in runs) / len(runs) for k in runs[0]}
        each = ' '.join(f"{r['mae']:.4f}" for r in runs)
        print(f"{variant:9s} MAE {mean['mae']:.4f} [{each}] best {mean['best']:.4f} | NLL "
              f"{mean['nll']:7.4f} | jump mean {mean['mean_jump']:.3f} max "
              f"{mean['max_jump']:.3f} | clipped {mean['clipped']:.2f} | "
              f"{mean['seconds']:.1f} s/epoch")


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()
