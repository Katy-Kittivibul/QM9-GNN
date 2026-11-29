"""Measure the known data issue: input charges that do not sum to zero.

    python data/check_charges.py

QM9 properties were computed for neutral molecules, but the formal charges in gdb9.sdf
(which the input features copy) give some molecules a net charge. Counts them in every
split and compares the main ensemble's test error on both groups. Writes
results/data_check/summary.md. The error comparison needs the predictions of E0-E4.
"""
import os
import sys

import torch  # noqa: I001  (must be imported before numpy and rdkit)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import load_cache, load_split  # noqa: E402
from data.features import NODE_FEATURES  # noqa: E402
from data.targets import PROP_NAMES, PROP_UNITS  # noqa: E402
from uncertainty.report import markdown_table, number  # noqa: E402

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
MEMBERS = [f'main_seed{seed}' for seed in range(5)]


def net_charges(cache):
    """{dataset index: sum of the formal-charge feature} for every cached molecule."""
    x, offsets = cache['data']['x'], cache['offsets']['node']
    charge = x[:, NODE_FEATURES.index('formal_charge')].double()
    total = torch.cat([charge.new_zeros(1), charge.cumsum(0)])
    sums = (total[offsets[1:]] - total[offsets[:-1]]).round().long()
    return dict(zip(cache['indices'].tolist(), sums.tolist()))


def count_section(net):
    rows = []
    for split in ('main', 'size'):
        for name, ids in load_split(split).items():
            charged = sum(net[i] != 0 for i in ids)
            rows.append([split, name, str(len(ids)), str(charged), f'{charged / len(ids):.1%}'])
    main = load_split('main')
    used = [i for name in ('train', 'val', 'test') for i in main[name]]
    charged = [net[i] for i in used if net[i] != 0]
    return ['## Molecules whose formal charges do not sum to zero\n',
            f'Main train, val and test together: {len(charged)} of {len(used)} '
            f'({len(charged) / len(used):.1%}), net charge from {min(charged):+d} to '
            f'{max(charged):+d}.\n',
            markdown_table(['split', 'set', 'molecules', 'net charge not zero', 'share'], rows)]


def error_section(net):
    paths = [os.path.join(RESULTS_DIR, run, 'predictions.pt') for run in MEMBERS]
    if not all(os.path.exists(p) for p in paths):
        return ['## Test error\n', 'Not computed: predictions of E0-E4 are missing.\n']
    runs = [torch.load(p, weights_only=False) for p in paths]
    test = [r['sets']['test'] for r in runs]
    if not all(torch.equal(t['ids'], test[0]['ids']) for t in test):
        raise ValueError('members were evaluated on different molecules')
    error = (torch.stack([t['mean'] for t in test]).mean(0) - test[0]['y']).abs()
    charged = torch.tensor([net[i] != 0 for i in test[0]['ids'].tolist()])
    neutral, other = error[~charged].mean(0), error[charged].mean(0)
    std = runs[0]['std']
    rows = [[f'{n} ({u})', number(neutral[t]), number(other[t]),
             f'{other[t] / neutral[t]:.2f}']
            for t, (n, u) in enumerate(zip(PROP_NAMES, PROP_UNITS))]
    rows.append(['**mean standardised**', number((neutral / std).mean()),
                 number((other / std).mean()),
                 f'{(other / std).mean() / (neutral / std).mean():.2f}'])
    return ['## Test error of the main ensemble (MAE)\n',
            f'{int((~charged).sum())} molecules with zero net charge, '
            f'{int(charged.sum())} with another.\n',
            markdown_table(['property', 'zero', 'not zero', 'ratio'], rows),
            'This is a correlation. The affected molecules may be harder for other '
            'reasons.\n']


def report(folder=os.path.join(RESULTS_DIR, 'data_check')):
    net = net_charges(load_cache())
    os.makedirs(folder, exist_ok=True)
    text = ['# Net charge of the input molecules\n'] + count_section(net) + error_section(net)
    with open(os.path.join(folder, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(text))


if __name__ == '__main__':
    report()
    print('written to results/data_check')
