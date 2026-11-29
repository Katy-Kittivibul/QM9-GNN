"""What changes when the model trained on small molecules meets larger ones.

    python training/evaluate.py results/size_seed0 \\
        --sets small_val small_cal small_test large_test
    python uncertainty/size_shift.py

S0 is compared with itself on two sets: small_test (at most 8 heavy atoms, like its
training data) and large_test (9 heavy atoms). Conformal multipliers come from small_cal
only, so on large_test calibration and test molecules are not exchangeable and nothing
is guaranteed. Writes results/size_shift/<small>_vs_<large>/:
    per_property.csv   accuracy, likelihood and uncertainty ranking on both sets
    intervals.csv      coverage and width at every level, Gaussian and conformal
    streams.csv        gate weights and occlusion on both sets
    summary.md         the main tables
    reliability.png, selective.png
"""
import argparse
import os
import sys

import torch  # noqa: I001  (must be imported before numpy)
from scipy.stats import rankdata

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import EnergyTermScaler, QM9Graphs, load_cache  # noqa: E402
from data.features import NODE_FEATURES  # noqa: E402
from data.targets import PROP_NAMES, PROP_UNITS, TargetTransform  # noqa: E402
from model.qe_gnn import QEGNN, STREAM_NAMES  # noqa: E402
from uncertainty.report import (LEVELS, MAIN_LEVEL, METHODS, REMOVED, TABLE_LEVELS,  # noqa: E402
                                assess, finish, load_predictions, markdown_table, number,
                                panels, write_csv)
from xai.report import occlusion_change, occlusion_errors  # noqa: E402
from xai.run import stream_effects  # noqa: E402
from xai.tests import rank_correlations  # noqa: E402

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
RUN = 'size_seed0'
CAL_SET = 'small_cal'
SIDES = ('small', 'large')
COLOURS = {'small': '#257de0', 'large': '#f47230'}


def auroc(low, high):
    """Chance that a value drawn from `high` exceeds one drawn from `low` (ties count
    half), per column. 0.5 means the two cannot be told apart."""
    out = []
    for t in range(low.shape[1]):
        ranks = rankdata(torch.cat([low[:, t], high[:, t]]).numpy())
        n, m = len(low), len(high)
        out.append((ranks[n:].sum() - m * (m + 1) / 2) / (n * m))
    return torch.tensor(out, dtype=torch.float64)


def describe(prediction, name, baseline):
    """Quantities of one set that the single-set assessment does not cover."""
    p = prediction['sets'][name]
    error = p['mean'] - p['y']
    return {
        'bias': error.mean(0),
        'sigma': p['var'].sqrt().median(0).values,
        # does the ordering of molecules survive even when the level is wrong?
        'correlation': torch.stack([torch.corrcoef(torch.stack([a, b]))[0, 1]
                                    for a, b in zip(p['mean'].t(), p['y'].t())]),
        'mean_true': p['y'].mean(0),
        'mean_predicted': p['mean'].mean(0),
        # predicting from the training mean (plus the atom reference for energies)
        'baseline_mae': (baseline - p['y']).abs().mean(0),
    }


def streams(member):
    """Gate weight, mean |change| and error ratio of one set, each [properties, streams]."""
    full, dropped = occlusion_errors(member)
    return {'gate': member['weights'].double().mean(0),
            'change': occlusion_change(member).mean(0),
            'mae_ratio': dropped / full[:, None]}


def explain_sets(run_dir, names, cache, device):
    """{side: raw gate and occlusion values} on every molecule of the two sets, and per
    set the atom-reference baseline and the share of molecules with a net charge."""
    best = torch.load(os.path.join(run_dir, 'best.pt'), map_location='cpu', weights_only=False)
    scaler = EnergyTermScaler.from_state_dict(best['scaler'])
    transform = TargetTransform.from_state_dict(best['transform'])
    model = QEGNN(**best['config']['model']).to(device).eval()
    model.load_state_dict(best['model'])
    charge = NODE_FEATURES.index('formal_charge')
    predictions = torch.load(os.path.join(run_dir, 'predictions.pt'), weights_only=False)

    out = {}
    for side, name in zip(SIDES, names):
        saved = predictions['sets'][name]
        graphs = list(QM9Graphs(cache, saved['ids'].tolist(), scaler))
        weights, full, dropped = stream_effects(model, graphs, device)
        counts = torch.stack([g.counts.reshape(-1) for g in graphs])
        target = transform.transform(saved['y'], counts).float()
        # the explanations must describe the model that made the saved predictions
        difference = (transform.inverse_mean(full, counts) - saved['mean']).abs()
        if float((difference / transform.std).max()) > 1e-3:
            raise RuntimeError(f'{name}: predictions.pt does not match best.pt')
        out[side] = {
            'weights': weights, 'full': full, 'dropped': dropped, 'target': target,
            'std': transform.std,
            'baseline': transform.inverse_mean(torch.zeros_like(full), counts),
            'charged': sum(abs(float(g.x[:, charge].sum())) > 0.5 for g in graphs)
            / len(graphs),
        }
    return out


# ---- output ------------------------------------------------------------------------

def write_tables(results, extra, effects, folder):
    half = REMOVED.index(0.5)
    rows = []
    for side in SIDES:
        r, d = results[side], extra[side]
        for t, name in enumerate(PROP_NAMES):
            rows.append([side, name, PROP_UNITS[t]]
                        + [float(r[k][t]) for k in ('mae', 'nll', 'spearman')]
                        + [float(r[k][half][t]) for k in ('remaining', 'oracle')]
                        + [float(d[k][t]) for k in
                           ('bias', 'sigma', 'baseline_mae', 'correlation', 'mean_true',
                            'mean_predicted')])
    write_csv(os.path.join(folder, 'per_property.csv'),
              ['set', 'property', 'unit', 'mae', 'nll', 'spearman', 'left_50',
               'oracle_left_50', 'bias', 'median_sigma', 'baseline_mae', 'correlation',
               'mean_true', 'mean_predicted'], rows)
    rows = [[side, PROP_NAMES[t], method, level]
            + [float(values[k][t]) for k in ('q', 'coverage', 'mean_width', 'median_width')]
            for side in SIDES
            for (method, level), values in results[side]['intervals'].items()
            for t in range(len(PROP_NAMES))]
    write_csv(os.path.join(folder, 'intervals.csv'),
              ['set', 'property', 'method', 'level', 'q', 'coverage', 'mean_width',
               'median_width'], rows)
    rows = [[side, name, stream] + [float(effects[side][k][t, s])
                                    for k in ('gate', 'change', 'mae_ratio')]
            for side in SIDES for t, name in enumerate(PROP_NAMES)
            for s, stream in enumerate(STREAM_NAMES)]
    write_csv(os.path.join(folder, 'streams.csv'),
              ['set', 'property', 'stream', 'gate', 'change', 'mae_ratio'], rows)


def summary(results, extra, effects, separation, sets, sizes, charged):
    small, large = results['small'], results['large']
    names = dict(zip(SIDES, sets))
    text = [f'# Size shift: S0 on `{names["small"]}` and `{names["large"]}`\n',
            f'`{names["small"]}`: {sizes["small"]} molecules like the training data (at most '
            f'8 heavy atoms). `{names["large"]}`: {sizes["large"]} molecules. Conformal '
            f'multipliers fitted on `{CAL_SET}` only. One model, so there is no spread over '
            'seeds. Molecules whose input charges do not sum to zero (known data issue): '
            f'{charged["small"]:.1%} and {charged["large"]:.1%}.\n']

    text.append('## Accuracy\n')
    rows = [[f'{n} ({u})', number(small['mae'][t]), number(large['mae'][t]),
             f"{large['mae'][t] / small['mae'][t]:.1f}",
             f"{extra['large']['bias'][t] / large['mae'][t]:+.2f}",
             number(extra['large']['baseline_mae'][t]),
             f"{large['mae'][t] / extra['large']['baseline_mae'][t]:.2f}",
             f"{extra['large']['correlation'][t]:.3f}"]
            for t, (n, u) in enumerate(zip(PROP_NAMES, PROP_UNITS))]
    text.append(markdown_table(
        ['property', 'MAE small', 'MAE large', 'large / small', 'bias / MAE, large',
         'baseline MAE, large', 'S0 / baseline, large', 'correlation, large'], rows))
    text.append('Bias is the mean of prediction minus target; +1 or -1 means every error '
                'has the same sign. The baseline predicts the training mean (plus the '
                'per-element reference for the four energies). Correlation is between '
                'predictions and targets (Pearson).\n')

    text.append('## Does the predicted uncertainty grow with the error?\n')
    rows = [[n, f"{large['mae'][t] / small['mae'][t]:.1f}",
             f"{extra['large']['sigma'][t] / extra['small']['sigma'][t]:.1f}",
             f"{separation[t]:.2f}", f"{small['nll'][t]:.2f}", f"{large['nll'][t]:.2f}"]
            for t, n in enumerate(PROP_NAMES)]
    rows.append(['**mean**', '', '', f'{separation.mean():.2f}',
                 f"{small['nll'].mean():.2f}", f"{large['nll'].mean():.2f}"])
    text.append(markdown_table(
        ['property', 'MAE, large / small', 'median sigma, large / small',
         'sigma AUROC, large vs small', 'NLL small', 'NLL large'], rows))
    text.append('AUROC: chance that a large molecule gets a larger sigma than a small one '
                '(0.5: no difference). For the sum readouts (polar, zpve, u0, u298, h298, '
                'g298, cv) sigma grows with the atom count by construction.\n')

    header = [f'{side}, {m}' for side in SIDES for m in METHODS]
    text.append('## Coverage (%), averaged over the 12 properties\n')
    rows = [[f'{level:.0%}'] + [
        f"{results[side]['intervals'][m, level]['coverage'].mean() * 100:.1f}"
        for side in SIDES for m in METHODS] for level in TABLE_LEVELS]
    text.append(markdown_table(['nominal'] + header, rows))

    text.append(f'## Coverage (%) at nominal {MAIN_LEVEL:.0%}\n')
    rows = [[n] + [f"{results[side]['intervals'][m, MAIN_LEVEL]['coverage'][t] * 100:.1f}"
                   for side in SIDES for m in METHODS]
            for t, n in enumerate(PROP_NAMES)]
    text.append(markdown_table(['property'] + header, rows))

    text.append('## Does the uncertainty rank the errors?\n')
    half = REMOVED.index(0.5)
    rows = [[n, f"{small['spearman'][t]:.3f}", f"{large['spearman'][t]:.3f}",
             f"{small['remaining'][half][t]:.2f}", f"{large['remaining'][half][t]:.2f}",
             f"{large['oracle'][half][t]:.2f}"] for t, n in enumerate(PROP_NAMES)]
    rows.append(['**mean**'] + [f"{r['spearman'].mean():.3f}" for r in (small, large)]
                + [f"{r['remaining'][half].mean():.2f}" for r in (small, large)]
                + [f"{large['oracle'][half].mean():.2f}"])
    text.append(markdown_table(
        ['property', 'Spearman small', 'Spearman large', 'MAE left, small',
         'MAE left, large', 'MAE left, oracle large'], rows))
    text.append('"MAE left" is the error after removing the 50% of molecules with the '
                'largest sigma, relative to the error on the whole set.\n')

    for key, title in (('gate', 'Gate weights'),
                       ('change', 'Occlusion: mean |change of prediction| (training '
                                  'standard deviations)')):
        text.append(f'## {title}, small -> large\n')
        rows = [[name] + [f"{effects['small'][key][t, s]:.2f} -> "
                          f"{effects['large'][key][t, s]:.2f}" for s in range(4)]
                for t, name in enumerate(PROP_NAMES)]
        text.append(markdown_table(['property'] + STREAM_NAMES, rows))

    text.append('## Stream rankings\n')
    across = {k: rank_correlations(effects['small'][k], effects['large'][k])
              for k in ('gate', 'change')}
    within = {s: rank_correlations(effects[s]['gate'], effects[s]['change']) for s in SIDES}
    rows = [[name, f"{across['gate'][t]:.1f}", f"{across['change'][t]:.1f}",
             f"{within['small'][t]:.1f}", f"{within['large'][t]:.1f}"]
            for t, name in enumerate(PROP_NAMES)]
    rows.append(['**mean**'] + [f'{v.nanmean():.2f}' for v in
                                (across['gate'], across['change'], within['small'],
                                 within['large'])])
    text.append(markdown_table(
        ['property', 'gate: small vs large', 'occlusion: small vs large',
         'gate vs occlusion, small', 'gate vs occlusion, large'], rows))
    text.append('Rank correlations over four streams, so each value is coarse.\n')
    return '\n'.join(text)


def draw(results, sets, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    labels = dict(zip(SIDES, sets))
    figure, axes = panels(plt)
    for t, axis in enumerate(axes):
        axis.plot([0, 1], [0, 1], color='#8a8a8a', linewidth=1, linestyle=':', label='ideal')
        for side in SIDES:
            for method, line in (('gaussian', '--'), ('conformal', '-')):
                observed = [float(results[side]['intervals'][method, level]['coverage'][t])
                            for level in LEVELS]
                axis.plot(LEVELS, observed, color=COLOURS[side], linestyle=line,
                          linewidth=1.6, label=f'{labels[side]}, {method}')
        axis.set(xlim=(0, 1), ylim=(0, 1))
    finish(plt, figure, axes, 'S0 reliability under size shift', 'nominal coverage',
           'observed coverage', os.path.join(folder, 'reliability.png'))

    figure, axes = panels(plt)
    for t, axis in enumerate(axes):
        for side in SIDES:
            axis.plot(REMOVED, results[side]['remaining'][:, t].tolist(),
                      color=COLOURS[side], linewidth=1.8, label=labels[side])
            axis.plot(REMOVED, results[side]['oracle'][:, t].tolist(), color=COLOURS[side],
                      linestyle='--', linewidth=1.0, label=f'{labels[side]}, oracle')
        axis.axhline(1.0, color='#8a8a8a', linestyle=':', linewidth=1, label='random removal')
        axis.set_xlim(0, REMOVED[-1])
        axis.set_ylim(bottom=0)
    finish(plt, figure, axes, 'S0: error after removing the most uncertain molecules',
           'fraction removed', "MAE relative to the whole set",
           os.path.join(folder, 'selective.png'))


def report(small_set, large_set, folder, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sets = [small_set, large_set]
    prediction = load_predictions({'S0': RUN}, [CAL_SET] + sets)['S0']
    if prediction['split'] != 'size':
        raise ValueError(f'{RUN} was not trained on the size split')
    raw = explain_sets(os.path.join(RESULTS_DIR, RUN), sets, load_cache(), device)
    results = {side: assess(prediction, name, CAL_SET) for side, name in zip(SIDES, sets)}
    extra = {side: describe(prediction, name, raw[side]['baseline'])
             for side, name in zip(SIDES, sets)}
    effects = {side: streams(raw[side]) for side in SIDES}
    separation = auroc(*(prediction['sets'][name]['var'] for name in sets))
    sizes = {side: len(prediction['sets'][name]['ids']) for side, name in zip(SIDES, sets)}
    charged = {side: raw[side]['charged'] for side in SIDES}

    os.makedirs(folder, exist_ok=True)
    write_tables(results, extra, effects, folder)
    with open(os.path.join(folder, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(summary(results, extra, effects, separation, sets, sizes, charged))
    draw(results, sets, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--small', default='small_test')
    parser.add_argument('--large', default='large_test')
    args = parser.parse_args()
    folder = os.path.join(RESULTS_DIR, 'size_shift', f'{args.small}_vs_{args.large}')
    report(args.small, args.large, folder)
    with open(os.path.join(folder, 'summary.md'), encoding='utf-8') as f:
        print(f.read().encode('ascii', 'replace').decode())
    print(f'written to {folder}')


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()
