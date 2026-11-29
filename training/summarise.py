"""Tables and a figure from the training logs (no checkpoints or data needed).

    python training/summarise.py

Reads results/<run>/log.csv and results/design_comparison/*.json and writes
results/training/: summary.md, runs.csv, curves.png. All values are on validation.
"""
import csv
import json
import os
import sys

import torch  # noqa: I001  (must be imported before numpy)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.targets import PROP_NAMES, PROP_UNITS  # noqa: E402
from training.tune_stability import VARIANTS as TUNING  # noqa: E402
from training.tune_stability import summary as tuning_summary  # noqa: E402
from uncertainty.report import markdown_table, number, write_csv  # noqa: E402

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
MEMBERS = {f'E{seed}': f'main_seed{seed}' for seed in range(5)}
RUNS = {**MEMBERS, 'G0': 'gate_equal_seed0', 'S0': 'size_seed0'}
WARMUP = 5  # MSE-only epochs of the tuning runs


def read_log(path):
    with open(path, newline='', encoding='utf-8') as f:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]


def run_facts(history):
    """The checkpoint epoch (lowest mean standardised validation MAE) and what it cost."""
    best = min(history, key=lambda row: row['val_mae_std'])
    likely = min(history[WARMUP:] or history, key=lambda row: row['val_nll'])
    return {'epochs': len(history), 'best': best,
            'nll_epoch': int(likely['epoch']), 'lowest_nll': likely['val_nll'],
            'hours': sum(row['seconds'] for row in history) / 3600}


def runs_section(facts):
    rows = [[name, RUNS[name], str(f['epochs']), f"{f['hours']:.2f}",
             f"{f['best']['val_mae_std']:.4f}", str(int(f['best']['epoch'])),
             f"{f['best']['val_nll']:.2f}", f"{f['lowest_nll']:.2f} ({f['nll_epoch']})"]
            for name, f in facts.items()]
    text = ['## Training runs\n',
            markdown_table(['run', 'folder', 'epochs', 'hours', 'best MAE', 'at epoch',
                            'NLL there', 'lowest NLL (epoch)'], rows),
            f'Total {sum(f["hours"] for f in facts.values()):.1f} h (sum of epoch times). MAE '
            'is the mean standardised validation MAE; NLL is the mean standardised '
            'validation negative log-likelihood after the MSE warm-up.\n',
            '## Validation MAE at each checkpoint\n']
    keys = [f'mae_{n}' for n in PROP_NAMES] + ['val_mae_std']
    members = torch.tensor([[facts[m]['best'][k] for k in keys] for m in MEMBERS],
                           dtype=torch.float64)
    rows = []
    for t, key in enumerate(keys):
        label = f'{PROP_NAMES[t]} ({PROP_UNITS[t]})' if t < 12 else 'mean standardised'
        mean, std = float(members[:, t].mean()), float(members[:, t].std())
        equal, small = facts['G0']['best'][key], facts['S0']['best'][key]
        rows.append([label, f'{number(mean)} ± {std:.2g}', number(equal),
                     f'{(equal / mean - 1) * 100:+.0f}%', number(small)])
    text.append(markdown_table(['property', 'E0-E4 mean ± std', 'G0 (equal gate)',
                                'G0 vs E mean', 'S0 (small_val)'], rows))
    text.append('S0 is not comparable with E0-E4: other molecules, less training data and '
                'another standardisation.\n')
    return text


def design_section():
    folder = os.path.join(RESULTS_DIR, 'design_comparison')
    variants = {}
    for file in sorted(os.listdir(folder)):
        if file.endswith('.json'):
            with open(os.path.join(folder, file), encoding='utf-8') as f:
                record = json.load(f)
            variants.setdefault(record['variant'], []).append(record['history'][-1]['val_mae'])
    rows = []
    for name, seeds in variants.items():
        mean = torch.tensor(seeds, dtype=torch.float64).mean(0)
        rows.append([name, str(len(seeds)), f'{float(mean.mean()):.4f}',
                     f"{float(mean[PROP_NAMES.index('polar')]):.4f}",
                     f"{float(mean[PROP_NAMES.index('cv')]):.4f}"])
    return ['## Model options (short runs, standardised MAE, mean over seeds)\n',
            markdown_table(['variant', 'seeds', 'mean of 12', 'polar', 'cv'], rows)]


def tuning_section():
    rows = []
    for variant in TUNING:
        found = []
        for seed in range(10):
            path = os.path.join(RESULTS_DIR, f'tune_{variant}_seed{seed}', 'log.csv')
            if os.path.exists(path):
                found.append(tuning_summary(read_log(path), WARMUP))
        if found:
            maes = [f['mae'] for f in found]
            rows.append([variant, ', '.join(f'{m:.4f}' for m in maes),
                         f'{sum(maes) / len(maes):.4f}'])
    return ['## Training settings (short runs, standardised MAE after the last epoch)\n',
            markdown_table(['variant', 'each seed', 'mean'], rows),
            'Baseline: learning rate 5e-4, gradient clip 5, batch 64, no loss ramp; each '
            'other variant changes what its name says.\n']


def draw(logs, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for axis, key, title in ((axes[0], 'val_mae_std', 'mean standardised MAE'),
                             (axes[1], 'val_nll', 'mean standardised NLL')):
        for name, history in logs.items():
            colour, line, label = ('#257de0', '-', 'E0-E4') if name in MEMBERS else \
                (('#f47230', '--', 'G0') if name == 'G0' else ('#555555', ':', 'S0'))
            if name in MEMBERS and name != 'E0':
                label = None
            start = 0 if key == 'val_mae_std' else WARMUP + 5  # after the ramp into NLL
            axis.plot([r['epoch'] for r in history[start:]],
                      [r[key] for r in history[start:]], color=colour, linestyle=line,
                      linewidth=1.2, label=label)
        axis.set_title(f'validation {title}', fontsize=10)
        axis.set_xlabel('epoch', fontsize=9)
        axis.grid(color='#e6e6e6', linewidth=0.6)
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_yscale('log')
    axes[0].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def report(folder=os.path.join(RESULTS_DIR, 'training')):
    logs = {name: read_log(os.path.join(RESULTS_DIR, run, 'log.csv'))
            for name, run in RUNS.items()}
    facts = {name: run_facts(history) for name, history in logs.items()}
    os.makedirs(folder, exist_ok=True)
    text = ['# Training runs and the choices made on validation\n']
    text += runs_section(facts) + design_section() + tuning_section()
    with open(os.path.join(folder, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(text))
    keys = ['val_mae_std', 'val_nll'] + [f'mae_{n}' for n in PROP_NAMES]
    write_csv(os.path.join(folder, 'runs.csv'),
              ['run', 'folder', 'epochs', 'hours', 'best_epoch'] + keys,
              [[name, RUNS[name], f['epochs'], f['hours'], int(f['best']['epoch'])]
               + [f['best'][k] for k in keys] for name, f in facts.items()])
    draw(logs, os.path.join(folder, 'curves.png'))


if __name__ == '__main__':
    report()
    print('written to results/training')
