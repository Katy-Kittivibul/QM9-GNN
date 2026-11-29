"""Regenerate every table and figure in results/ from saved results.

    python make_report.py

Each part needs files that the earlier steps in README.md produce. A part whose files
are missing is skipped and listed at the end; a fresh clone has the training logs only,
because checkpoints and predictions are not committed. Afterwards `git status results`
shows whether anything differs from the committed version (numbers computed on the
GPU, in the size-shift tables, can differ from about the seventh digit).
"""
import os
import sys

import torch  # noqa: F401, I001  (must be imported before numpy and rdkit)

PROJ_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ_ROOT)

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
CACHE = os.path.join(PROJ_ROOT, 'data', 'cache', 'qm9_features.pt')
SDF = os.path.join(PROJ_ROOT, 'qm9_data', 'raw', 'gdb9.sdf')
MEMBERS = [f'main_seed{seed}' for seed in range(5)]


def in_results(runs, name):
    return [os.path.join(RESULTS_DIR, run, name) for run in runs]


def training_runs():
    from training.summarise import report
    report()


def data_check():
    from data.check_charges import report
    report()


def uncertainty():
    from uncertainty.report import report
    for name in ('test', 'val'):
        report(name, 'cal', os.path.join(RESULTS_DIR, 'uncertainty', name))


def explanations():
    from xai.report import MEMBERS as names
    from xai.report import report
    report('test', names, os.path.join(RESULTS_DIR, 'xai', 'test'))


def size_shift():
    from uncertainty.size_shift import report
    report('small_test', 'large_test',
           os.path.join(RESULTS_DIR, 'size_shift', 'small_test_vs_large_test'))


# name, function, files it cannot work without
PARTS = [
    ('training runs', training_runs, []),
    ('data check', data_check, [CACHE]),
    ('uncertainty', uncertainty,
     in_results(MEMBERS + ['gate_equal_seed0'], 'predictions.pt')),
    ('explanations', explanations,
     [CACHE, SDF] + [os.path.join(RESULTS_DIR, 'xai', 'test', f'E{k}.pt') for k in range(5)]),
    ('size shift', size_shift,
     [CACHE] + in_results(['size_seed0'], 'predictions.pt')
     + in_results(['size_seed0'], 'best.pt')),
]


def main():
    skipped = []
    for name, part, needed in PARTS:
        missing = [path for path in needed if not os.path.exists(path)]
        if missing:
            skipped.append(f'{name}: missing {os.path.relpath(missing[0], PROJ_ROOT)}'
                           + (f' and {len(missing) - 1} more' if len(missing) > 1 else ''))
            continue
        print(f'{name} ...', flush=True)
        part()
    print('done' if not skipped else 'skipped:\n  ' + '\n  '.join(skipped))


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()
