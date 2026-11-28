"""Tables and figures on accuracy and uncertainty, from saved predictions.

    python training/evaluate.py results/main_seed0 ... results/gate_equal_seed0 \\
        --sets val cal test
    python uncertainty/report.py                      # calibrate on cal, report on test
    python uncertainty/report.py --eval-set val       # the same on validation

Compares the single models E0-E4 (averaged over seeds), their ensemble and the
equal-gate model G0. Writes results/uncertainty/<eval set>/:
    per_property.csv   MAE, NLL, rank correlation, error left after removal
    intervals.csv      coverage and width at every level, Gaussian and conformal
    summary.md         the main tables
    reliability.png, selective.png
"""
import argparse
import csv
import os
import sys

import torch  # noqa: I001  (must be imported before numpy)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.targets import PROP_NAMES, PROP_UNITS  # noqa: E402
from training.evaluate import PREDICTIONS_FILE  # noqa: E402
from uncertainty import metrics  # noqa: E402
from uncertainty.conformal import conformal_quantile, scores  # noqa: E402
from uncertainty.ensemble import combine  # noqa: E402

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
MEMBERS = {f'E{seed}': f'main_seed{seed}' for seed in range(5)}
EQUAL_GATE = {'G0': 'gate_equal_seed0'}
LEVELS = [round(0.05 * k, 2) for k in range(1, 20)] + [0.99]
TABLE_LEVELS = [0.5, 0.8, 0.9, 0.95]
MAIN_LEVEL = 0.9
REMOVED = [round(0.05 * k, 2) for k in range(20)]
METHODS = ('gaussian', 'conformal')


def load_predictions(runs, sets):
    """{model: predictions}, checked to describe the same molecules in the same order."""
    loaded = {}
    for model, run in runs.items():
        path = os.path.join(RESULTS_DIR, run, PREDICTIONS_FILE)
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} not found. Run training/evaluate.py first.')
        loaded[model] = torch.load(path, weights_only=False)
    first = next(iter(loaded.values()))
    for model, other in loaded.items():
        # fitting the scaling again can differ in the last digits
        if other['split'] != first['split'] or not torch.allclose(
                other['std'], first['std'], rtol=1e-6, atol=0):
            raise ValueError(f'{model} uses another split or target scaling')
        for name in sets:
            if name not in other['sets']:
                raise KeyError(f'{model}: no predictions for {name}')
            for key in ('ids', 'y'):
                if not torch.equal(other['sets'][name][key], first['sets'][name][key]):
                    raise ValueError(f'{model}: {name} {key} differ from the first model')
    return loaded


def add_ensemble(loaded, members, sets):
    out = {'split': loaded[members[0]]['split'], 'std': loaded[members[0]]['std'], 'sets': {}}
    for name in sets:
        parts = [loaded[m]['sets'][name] for m in members]
        mean, var = combine(torch.stack([p['mean'] for p in parts]),
                            torch.stack([p['var'] for p in parts]))
        out['sets'][name] = {'ids': parts[0]['ids'], 'y': parts[0]['y'], 'mean': mean,
                             'var': var}
    loaded['ensemble'] = out


def assess(prediction, eval_set, cal_set):
    """All metrics of one model. Only the conformal multiplier uses the calibration set."""
    std = prediction['std']
    cal, test = prediction['sets'][cal_set], prediction['sets'][eval_set]
    y, mean, var = test['y'], test['mean'], test['var']
    sigma, error = var.sqrt(), (y - mean).abs()
    cal_scores = scores(cal['y'], cal['mean'], cal['var'])
    out = {
        'mae': metrics.mae(y, mean),
        'nll': metrics.nll(y, mean, var, std),
        # standardised sigma orders molecules the same way as physical sigma
        'spearman': metrics.rank_correlation(sigma, error),
        'remaining': metrics.remaining_error(sigma, error, REMOVED) / error.mean(0),
        'oracle': metrics.remaining_error(error, error, REMOVED) / error.mean(0),
        'intervals': {},
    }
    for method in METHODS:
        for level in LEVELS:
            if method == 'gaussian':
                q = torch.full((y.shape[1],), metrics.gaussian_multiplier(level),
                               dtype=torch.float64)
            else:
                q = conformal_quantile(cal_scores, level)
            half = q * sigma
            out['intervals'][method, level] = {
                'q': q,
                'coverage': metrics.coverage(y, mean, half),
                'mean_width': 2 * half.mean(0),
                'median_width': 2 * half.median(0).values,
            }
    return out


def average(assessments):
    """Element-wise mean over models of every metric."""
    first = assessments[0]
    if isinstance(first, dict):
        return {key: average([a[key] for a in assessments]) for key in first}
    return torch.stack(assessments).mean(0)


def write_csv(path, header, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_tables(results, folder):
    columns = ['mae', 'nll', 'spearman']
    rows = []
    for model, r in results.items():
        for t, name in enumerate(PROP_NAMES):
            rows.append([model, name, PROP_UNITS[t]] + [float(r[c][t]) for c in columns]
                        + [float(r[k][REMOVED.index(f)][t])
                           for k in ('remaining', 'oracle') for f in (0.1, 0.5)])
    write_csv(os.path.join(folder, 'per_property.csv'),
              ['model', 'property', 'unit'] + columns
              + ['left_10', 'left_50', 'oracle_left_10', 'oracle_left_50'], rows)
    rows = []
    for model, r in results.items():
        for (method, level), values in r['intervals'].items():
            for t, name in enumerate(PROP_NAMES):
                rows.append([model, name, method, level]
                            + [float(values[k][t]) for k in
                               ('q', 'coverage', 'mean_width', 'median_width')])
    write_csv(os.path.join(folder, 'intervals.csv'),
              ['model', 'property', 'method', 'level', 'q', 'coverage', 'mean_width',
               'median_width'], rows)


def markdown_table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    return '\n'.join(lines) + '\n'


def number(value):
    """Four significant digits."""
    return f'{value:.4g}'


def summary(results, singles, eval_set, cal_set, sizes):
    single, ensemble, equal = results['single'], results['ensemble'], results['G0']
    spread = {key: torch.stack([results[m][key] for m in singles]).std(0)
              for key in ('mae', 'nll')}
    three = (('single', single), ('ensemble', ensemble), ('G0', equal))
    text = [f'# Accuracy and uncertainty on `{eval_set}`\n',
            f'{sizes[eval_set]} molecules; conformal multipliers fitted on `{cal_set}` '
            f'({sizes[cal_set]} molecules). "single" is the average over E0-E4, with the '
            'sample standard deviation over seeds after ±. G0 (equal gate) is one run: '
            'indicative only.\n']

    text.append('## Mean absolute error\n')
    rows = [[f'{n} ({u})', f"{number(single['mae'][t])} ± {spread['mae'][t]:.2g}",
             number(ensemble['mae'][t]), number(equal['mae'][t]),
             f"{(ensemble['mae'][t] / single['mae'][t] - 1) * 100:+.0f}%",
             f"{(equal['mae'][t] / single['mae'][t] - 1) * 100:+.0f}%"]
            for t, (n, u) in enumerate(zip(PROP_NAMES, PROP_UNITS))]
    text.append(markdown_table(['property', 'single', 'ensemble', 'G0', 'ensemble vs single',
                                'G0 vs single'], rows))

    text.append('## Negative log-likelihood (standardised units, lower is better)\n')
    rows = [[n, f"{single['nll'][t]:.3f} ± {spread['nll'][t]:.2f}",
             f"{ensemble['nll'][t]:.3f}", f"{equal['nll'][t]:.3f}"]
            for t, n in enumerate(PROP_NAMES)]
    rows.append(['**mean**'] + [f"{r['nll'].mean():.3f}" for _, r in three])
    text.append(markdown_table(['property', 'single', 'ensemble', 'G0'], rows))

    text.append('## Coverage (%), averaged over the 12 properties\n')
    rows = [[f'{level:.0%}'] + [f"{r['intervals'][m, level]['coverage'].mean() * 100:.1f}"
                                for _, r in three for m in METHODS]
            for level in TABLE_LEVELS]
    header = ['nominal'] + [f'{name}, {m}' for name, _ in three for m in METHODS]
    text.append(markdown_table(header, rows))

    text.append(f'## Coverage (%) at nominal {MAIN_LEVEL:.0%}\n')
    rows = [[n] + [f"{r['intervals'][m, MAIN_LEVEL]['coverage'][t] * 100:.1f}"
                   for _, r in three for m in METHODS]
            for t, n in enumerate(PROP_NAMES)]
    text.append(markdown_table(['property'] + header[1:], rows))

    text.append(f'## Mean width of the {MAIN_LEVEL:.0%} interval\n')
    pairs = [(name, r, m) for name, r in three[:2] for m in METHODS]
    rows = [[f'{n} ({u})'] + [number(r['intervals'][m, MAIN_LEVEL]['mean_width'][t])
                              for _, r, m in pairs]
            + [f"{ensemble['intervals']['conformal', MAIN_LEVEL]['q'][t]:.2f}"]
            for t, (n, u) in enumerate(zip(PROP_NAMES, PROP_UNITS))]
    text.append(markdown_table(['property'] + [f'{n}, {m}' for n, _, m in pairs]
                               + ['ensemble conformal q (Gaussian 1.64)'], rows))
    text.append('Widths compare sharpness fairly only at equal coverage, that is between '
                'the conformal columns.\n')

    text.append('## Does the uncertainty rank the errors?\n')
    half = REMOVED.index(0.5)
    rows = [[n, f"{single['spearman'][t]:.3f}", f"{ensemble['spearman'][t]:.3f}",
             f"{equal['spearman'][t]:.3f}", f"{single['remaining'][half][t]:.2f}",
             f"{ensemble['remaining'][half][t]:.2f}", f"{ensemble['oracle'][half][t]:.2f}"]
            for t, n in enumerate(PROP_NAMES)]
    rows.append(['**mean**'] + [f"{r['spearman'].mean():.3f}" for _, r in three]
                + [f"{r['remaining'][half].mean():.2f}" for _, r in three[:2]]
                + [f"{ensemble['oracle'][half].mean():.2f}"])
    text.append(markdown_table(
        ['property', 'Spearman single', 'Spearman ensemble', 'Spearman G0',
         'MAE left, single', 'MAE left, ensemble', 'MAE left, oracle'], rows))
    text.append('"MAE left" is the error after removing the 50% of molecules with the '
                'largest predicted sigma, relative to the error on all molecules (1 means '
                'no gain). The oracle removes by true error.\n')
    return '\n'.join(text)


# blue and orange are the first two colours of a colour-blind-checked palette
STYLE = {'single': '#257de0', 'ensemble': '#f47230'}


def panels(plt):
    figure, axes = plt.subplots(3, 4, figsize=(12, 9), sharex=True, sharey=True)
    for axis, name in zip(axes.flat, PROP_NAMES):
        axis.set_title(name, fontsize=10)
        axis.grid(color='#e6e6e6', linewidth=0.6)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    return figure, axes.flat


def finish(plt, figure, axes, title, x_label, y_label, path):
    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle(title, fontsize=12)
    figure.supxlabel(x_label, fontsize=10, y=0.045)
    figure.supylabel(y_label, fontsize=10)
    figure.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False,
                  fontsize=9)
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def draw(results, eval_set, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    figure, axes = panels(plt)
    for t, axis in enumerate(axes):
        axis.plot([0, 1], [0, 1], color='#8a8a8a', linewidth=1, linestyle=':',
                  label='ideal')
        for model, colour in STYLE.items():
            for method, line in (('gaussian', '--'), ('conformal', '-')):
                observed = [float(results[model]['intervals'][method, level]['coverage'][t])
                            for level in LEVELS]
                axis.plot(LEVELS, observed, color=colour, linestyle=line,
                          label=f'{model}, {method}',
                          # the two calibrated lines coincide: keep both visible
                          linewidth=3.5 if (model, method) == ('single', 'conformal') else 1.5)
        axis.set(xlim=(0, 1), ylim=(0, 1))
    finish(plt, figure, axes, f'Reliability on {eval_set}', 'nominal coverage',
           'observed coverage', os.path.join(folder, 'reliability.png'))

    figure, axes = panels(plt)
    for t, axis in enumerate(axes):
        for model, colour in STYLE.items():
            axis.plot(REMOVED, results[model]['remaining'][:, t].tolist(), color=colour,
                      linewidth=1.8, label=model)
        axis.plot(REMOVED, results['ensemble']['oracle'][:, t].tolist(), color='#555555',
                  linestyle='--', linewidth=1.2, label='oracle (ensemble errors)')
        axis.axhline(1.0, color='#8a8a8a', linestyle=':', linewidth=1,
                     label='random removal')
        axis.set_xlim(0, REMOVED[-1])
        axis.set_ylim(bottom=0)
    finish(plt, figure, axes, f'Error after removing the most uncertain molecules, {eval_set}',
           'fraction removed', 'MAE relative to all molecules',
           os.path.join(folder, 'selective.png'))


def report(eval_set, cal_set, folder):
    if eval_set == cal_set:
        raise ValueError('calibration and evaluation sets must differ')
    sets = [cal_set, eval_set]
    loaded = load_predictions({**MEMBERS, **EQUAL_GATE}, sets)
    add_ensemble(loaded, list(MEMBERS), sets)
    results = {model: assess(p, eval_set, cal_set) for model, p in loaded.items()}
    results['single'] = average([results[m] for m in MEMBERS])
    sizes = {name: len(loaded['E0']['sets'][name]['ids']) for name in sets}

    os.makedirs(folder, exist_ok=True)
    write_tables(results, folder)
    with open(os.path.join(folder, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(summary(results, list(MEMBERS), eval_set, cal_set, sizes))
    draw(results, eval_set, folder)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--eval-set', default='test')
    parser.add_argument('--cal-set', default='cal')
    args = parser.parse_args()
    folder = os.path.join(RESULTS_DIR, 'uncertainty', args.eval_set)
    report(args.eval_set, args.cal_set, folder)
    with open(os.path.join(folder, 'summary.md'), encoding='utf-8') as f:
        print(f.read().encode('ascii', 'replace').decode())
    print(f'written to {folder}')


if __name__ == '__main__':
    main()
