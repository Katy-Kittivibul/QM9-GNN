"""Tables and figures from the raw explanations of xai/run.py.

    python xai/report.py                 # the 500 test molecules
    python xai/report.py --set val

Writes results/xai/<set>/: gate_occlusion.csv, per_property.csv, faithfulness.csv,
sanity.csv, summary.md, gate_occlusion.png, faithfulness.png, atom_maps.png.

Rank correlations are Spearman. Between streams there are only four items, so a single
correlation is coarse; between atoms it is computed per molecule and then averaged.
"""
import argparse
import itertools
import os
import sys

import torch  # noqa: I001  (must be imported before numpy)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import EnergyTermScaler, QM9Graphs, load_cache  # noqa: E402
from data.features import NODE_FEATURES  # noqa: E402
from data.targets import PROP_NAMES, PROP_UNITS  # noqa: E402
from model.qe_gnn import STREAM_NAMES  # noqa: E402
from uncertainty.report import markdown_table, write_csv  # noqa: E402
from xai.atom_maps import as_values, draw_grid  # noqa: E402
from xai.integrated_gradients import (ABSOLUTE_TOLERANCE, RELATIVE_TOLERANCE,  # noqa: E402
                                      converged)
from xai.tests import HYDROGEN, METHODS, RANDOMISATIONS, rank_correlations  # noqa: E402

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
MEMBERS = [f'E{seed}' for seed in range(5)]
MAP_PROPERTIES = ['dipole', 'homo', 'r2', 'u0']
MAP_MOLECULES = 4  # the first of the sample, not chosen by looking at them
N_PROPS = len(PROP_NAMES)


# ---- per-member quantities ---------------------------------------------------------

def gate_means(member):
    """Gate weight per property and stream, averaged over molecules: [P, S]."""
    return member['weights'].double().mean(0)


def occlusion_change(member):
    """|change of prediction| per molecule, property and stream: [N, P, S]."""
    return (member['dropped'] - member['full'][:, None]).abs().permute(0, 2, 1).double()


def occlusion_errors(member):
    """MAE in physical units: full [P] and with each stream removed [P, S]."""
    target, std = member['target'], member['std']
    full = (member['full'] - target).abs().mean(0) * std
    dropped = (member['dropped'] - target[:, None]).abs().mean(0).t() * std[:, None]
    return full, dropped


def atom_correlation(a, b, heavy):
    """Mean per-molecule rank correlation of atom importance |attribution|, per property.
    a, b: lists of [P, atoms]. heavy: list of bool [atoms] to restrict to, or None."""
    out = []
    for t in range(N_PROPS):
        left = [m[t].abs() for m in a]
        right = [m[t].abs() for m in b]
        if heavy is not None:
            left = [v[h] for v, h in zip(left, heavy)]
            right = [v[h] for v, h in zip(right, heavy)]
        out.append(rank_correlations(left, right).nanmean())
    return torch.stack(out)


def stream_correlation(a, b):
    """Rank correlation of the stream ranking, per property. a, b: [P, S]."""
    return rank_correlations(a, b)


def mean_std(values):
    """Over the first dimension (members or pairs of members)."""
    values = torch.stack(list(values)).double()
    spread = values.std(0) if len(values) > 1 else torch.full(values.shape[1:], float('nan'))
    return values.mean(0), spread


def pm(mean, std, digits=2):
    return f'{float(mean):.{digits}f} ± {float(std):.{digits}f}'


# ---- analyses ----------------------------------------------------------------------

def analyse(members, heavy):
    """members: list of raw results; heavy: bool [atoms] per molecule."""
    out = {}
    gates = [gate_means(m) for m in members]
    effects = [occlusion_change(m).mean(0) for m in members]
    out['gate'] = mean_std(gates)
    out['effect'] = mean_std(effects)
    errors = [occlusion_errors(m) for m in members]
    out['mae_full'] = mean_std([e[0] for e in errors])
    out['mae_ratio'] = mean_std([e[1] / e[0][:, None] for e in errors])

    # agreement between gate and occlusion, within each member
    out['agree_set'] = mean_std([stream_correlation(g, e) for g, e in zip(gates, effects)])
    out['same_top'] = torch.stack([g.argmax(1) == e.argmax(1)
                                   for g, e in zip(gates, effects)]).sum(0)
    per_molecule, top = [], []
    for m in members:
        weights, change = m['weights'].double(), occlusion_change(m)
        per_molecule.append(torch.stack([
            rank_correlations(weights[:, t], change[:, t]).nanmean()
            for t in range(N_PROPS)]))
        top.append((weights.argmax(2) == change.argmax(2)).double().mean(0))
    out['agree_molecule'] = mean_std(per_molecule)
    out['agree_molecule_top'] = mean_std(top)

    # stability: every pair of members
    pairs = list(itertools.combinations(range(len(members)), 2))
    if pairs:
        out['stable_gate'] = mean_std([stream_correlation(gates[i], gates[j])
                                       for i, j in pairs])
        out['stable_effect'] = mean_std([stream_correlation(effects[i], effects[j])
                                         for i, j in pairs])
        for key, subset in (('stable_atoms', None), ('stable_heavy', heavy)):
            out[key] = mean_std([atom_correlation(members[i]['atoms'], members[j]['atoms'],
                                                  subset) for i, j in pairs])

    # sanity: the trained model against its randomised copies
    sanity = {}
    for stage in RANDOMISATIONS:
        rows = {'atoms': [], 'heavy': [], 'gate': [], 'effect': []}
        for m, gate, effect in zip(members, gates, effects):
            other = m['random_models'][stage]
            n = len(other['atoms'])  # IG of random models covers the first molecules
            rows['atoms'].append(atom_correlation(m['atoms'][:n], other['atoms'], None))
            rows['heavy'].append(atom_correlation(m['atoms'][:n], other['atoms'],
                                                  heavy[:n]))
            rows['gate'].append(stream_correlation(gate, gate_means(other)))
            rows['effect'].append(stream_correlation(effect,
                                                     occlusion_change(other).mean(0)))
        sanity[stage] = {key: mean_std(value) for key, value in rows.items()}
    out['sanity'] = sanity

    # faithfulness: [fractions, methods, properties]
    out['faith'] = mean_std([m['faithfulness'].double().mean(2) for m in members])
    features = torch.stack([m['features'].double().mean(0) for m in members]).mean(0)
    out['feature_share'] = features / features.sum(1, keepdim=True)
    out['completeness'] = torch.cat([converged(m['gap'], m['delta']) for m in members])
    out['completeness_members'] = [float(converged(m['gap'], m['delta']).double().mean())
                                   for m in members]
    out['worst_gap'] = max(float((m['gap'] / (RELATIVE_TOLERANCE * m['delta'].abs())
                                  .clamp_min(ABSOLUTE_TOLERANCE)).max()) for m in members)
    out['steps'] = torch.cat([m['steps'] for m in members])
    return out


# ---- output ------------------------------------------------------------------------

def write_tables(out, fractions, folder):
    rows = [[name, stream] + [float(out[key][i][t, s]) for key in
                              ('gate', 'effect', 'mae_ratio') for i in (0, 1)]
            for t, name in enumerate(PROP_NAMES) for s, stream in enumerate(STREAM_NAMES)]
    write_csv(os.path.join(folder, 'gate_occlusion.csv'),
              ['property', 'stream', 'gate', 'gate_std', 'change', 'change_std',
               'mae_ratio', 'mae_ratio_std'], rows)

    keys = [k for k in ('agree_set', 'agree_molecule', 'agree_molecule_top', 'stable_gate',
                        'stable_effect', 'stable_atoms', 'stable_heavy') if k in out]
    rows = [[name, int(out['same_top'][t])]
            + [float(out[k][i][t]) for k in keys for i in (0, 1)]
            for t, name in enumerate(PROP_NAMES)]
    write_csv(os.path.join(folder, 'per_property.csv'),
              ['property', 'members_same_top_stream']
              + [f'{k}{s}' for k in keys for s in ('', '_std')], rows)

    rows = [[name, fraction, method, float(out['faith'][0][f, k, t]),
             float(out['faith'][1][f, k, t])]
            for t, name in enumerate(PROP_NAMES) for f, fraction in enumerate(fractions)
            for k, method in enumerate(METHODS)]
    write_csv(os.path.join(folder, 'faithfulness.csv'),
              ['property', 'fraction_removed', 'method', 'mean_abs_change', 'std'], rows)

    rows = [[stage, name] + [float(values[k][i][t]) for k in
                             ('atoms', 'heavy', 'gate', 'effect') for i in (0, 1)]
            for stage, values in out['sanity'].items()
            for t, name in enumerate(PROP_NAMES)]
    write_csv(os.path.join(folder, 'sanity.csv'),
              ['randomised', 'property', 'atoms', 'atoms_std', 'heavy', 'heavy_std', 'gate',
               'gate_std', 'effect', 'effect_std'], rows)


def summary(out, fractions, set_name, n_molecules, n_random, n_members):
    text = [f'# Explanations on `{set_name}`\n',
            f'{n_molecules} molecules, {n_members} members (E0-E4 when five); ± is the '
            'sample standard deviation over members. Changes of predictions are in '
            'standard deviations of the training target.\n']

    text.append('## Gate weights (mean over atoms, then molecules)\n')
    rows = [[name] + [pm(out['gate'][0][t, s], out['gate'][1][t, s]) for s in range(4)]
            for t, name in enumerate(PROP_NAMES)]
    text.append(markdown_table(['property'] + STREAM_NAMES, rows))

    text.append('## Occlusion: mean |change of prediction| without the stream\n')
    rows = [[name] + [pm(out['effect'][0][t, s], out['effect'][1][t, s])
                      for s in range(4)] for t, name in enumerate(PROP_NAMES)]
    text.append(markdown_table(['property'] + STREAM_NAMES, rows))

    text.append('## Occlusion: error without the stream, as a multiple of the full error\n')
    rows = [[f'{name} ({PROP_UNITS[t]})', f"{float(out['mae_full'][0][t]):.4g}"]
            + [f"{float(out['mae_ratio'][0][t, s]):.1f}" for s in range(4)]
            for t, name in enumerate(PROP_NAMES)]
    text.append(markdown_table(['property', 'full MAE'] + STREAM_NAMES, rows))

    text.append('## Do the gate and occlusion rank the streams alike?\n')
    rows = [[name, pm(out['agree_set'][0][t], out['agree_set'][1][t]),
             f"{int(out['same_top'][t])}/{n_members}",
             pm(out['agree_molecule'][0][t], out['agree_molecule'][1][t]),
             f"{float(out['agree_molecule_top'][0][t]) * 100:.0f}%"]
            for t, name in enumerate(PROP_NAMES)]
    rows.append(['**mean**', f"{float(out['agree_set'][0].nanmean()):.2f}",
                 f"{float(out['same_top'].double().mean()):.1f}/{n_members}",
                 f"{float(out['agree_molecule'][0].nanmean()):.2f}",
                 f"{float(out['agree_molecule_top'][0].mean()) * 100:.0f}%"])
    text.append(markdown_table(
        ['property', 'rank corr., set averages', 'members with same top stream',
         'rank corr., per molecule', 'same top stream, per molecule'], rows))
    text.append('By chance: correlation 0, same top stream 25%.\n')

    text.append('## Stability across members (rank correlation between pairs)\n')
    if 'stable_gate' in out:
        keys = ('stable_gate', 'stable_effect', 'stable_atoms', 'stable_heavy')
        rows = [[name] + [pm(out[k][0][t], out[k][1][t]) for k in keys]
                for t, name in enumerate(PROP_NAMES)]
        rows.append(['**mean**'] + [f'{float(out[k][0].nanmean()):.2f}' for k in keys])
        text.append(markdown_table(
            ['property', 'gate, streams', 'occlusion, streams', 'IG, all atoms',
             'IG, heavy atoms only'], rows))
    else:
        text.append('Needs at least two members.\n')

    text.append('## Faithfulness: change when atoms lose their node features\n')
    rows = [[f'{fraction:.0%}'] + [f"{float(out['faith'][0][f, k].mean()):.3f}"
                                   for k in range(len(METHODS))]
            for f, fraction in enumerate(fractions)]
    text.append(markdown_table(['atoms removed'] + [f'{m} (mean of 12)' for m in METHODS],
                               rows))
    f = fractions.index(0.2)
    rows = [[name] + [f"{float(out['faith'][0][f, k, t]):.3f}" for k in range(3)]
            + [f"{float(out['faith'][0][f, 0, t] / out['faith'][0][f, k, t]):.2f}"
               for k in (1, 2)]
            for t, name in enumerate(PROP_NAMES)]
    text.append(f'At {fractions[f]:.0%} removed:\n')
    text.append(markdown_table(['property'] + list(METHODS)
                               + ['attribution / random', 'attribution / heavy first'], rows))

    text.append('## Sanity check: trained model against randomised weights\n')
    rows = []
    for stage, values in out['sanity'].items():
        rows.append([stage] + [f'{float(values[k][0].nanmean()):.2f}'
                               for k in ('atoms', 'heavy', 'gate', 'effect')])
    if 'stable_atoms' in out:
        rows.append(['*reference: another trained member*']
                    + [f'{float(out[k][0].nanmean()):.2f}' for k in
                       ('stable_atoms', 'stable_heavy', 'stable_gate', 'stable_effect')])
    text.append(markdown_table(['randomised', 'IG, all atoms', 'IG, heavy atoms only',
                                'gate, streams', 'occlusion, streams'], rows))
    text.append(f'Rank correlations, mean of 12 properties. IG of randomised models uses '
                f'the first {n_random} molecules. A method that depends on what was learned '
                'should be well below the reference row. The gate comes before the heads, '
                'so randomising only the heads cannot change it (1.00 there is expected). '
                'Stream correlations rest on four items each.\n')

    text.append('## Integrated Gradients\n')
    steps = out['steps'].double()
    text.append(
        f"Completeness (|sum - change| within 5% of the change or 0.01, all 12 properties) "
        f"passed for {float(out['completeness'].double().mean()):.1%} of molecule-member "
        f"pairs (by member: "
        f"{', '.join(f'{v:.1%}' for v in out['completeness_members'])}). The largest gap was "
        f"{out['worst_gap']:.1f} times its limit. Steps: median {int(steps.median())}, mean "
        f"{float(steps.mean()):.0f}, max {int(steps.max())}.\n")
    rows = []
    for t, name in enumerate(PROP_NAMES):
        share, index = out['feature_share'][t].topk(3)
        rows.append([name] + [f'{NODE_FEATURES[i]} {float(v):.0%}'
                              for v, i in zip(share, index.tolist())])
    text.append('Node features with the largest share of mean |attribution|:\n')
    text.append(markdown_table(['property', 'first', 'second', 'third'], rows))
    return '\n'.join(text)


def draw_figures(out, fractions, folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # one hue, light to dark: magnitude. Each row of the right panel is scaled to sum 1.
    share = out['effect'][0] / out['effect'][0].sum(1, keepdim=True)
    figure, axes = plt.subplots(1, 2, figsize=(10, 6.5), sharey=True)
    for axis, values, title in ((axes[0], out['gate'][0], 'gate weight'),
                                (axes[1], share, "share of the occlusion changes")):
        axis.imshow(values.numpy(), cmap='Blues', vmin=0, vmax=1, aspect='auto')
        axis.set_xticks(range(4), STREAM_NAMES, fontsize=9)
        axis.set_yticks(range(N_PROPS), PROP_NAMES, fontsize=9)
        axis.set_title(title, fontsize=11)
        for t in range(N_PROPS):
            for s in range(4):
                axis.text(s, t, f'{float(values[t, s]):.2f}', ha='center', va='center',
                          fontsize=8, color='white' if values[t, s] > 0.55 else '#191919')
    figure.tight_layout()
    figure.savefig(os.path.join(folder, 'gate_occlusion.png'), dpi=150)
    plt.close(figure)

    styles = {'attribution': ('#257de0', '-'), 'random': ('#8a8a8a', ':'),
              'heavy first': ('#f47230', '--')}
    figure, axes = plt.subplots(3, 4, figsize=(12, 9), sharex=True)
    for t, axis in enumerate(axes.flat):
        for k, method in enumerate(METHODS):
            colour, line = styles[method]
            axis.errorbar(fractions, out['faith'][0][:, k, t].numpy(),
                          yerr=out['faith'][1][:, k, t].nan_to_num().numpy(),
                          color=colour, linestyle=line, linewidth=1.8, capsize=2,
                          label=method)
        axis.set_title(PROP_NAMES[t], fontsize=10)
        axis.grid(color='#e6e6e6', linewidth=0.6)
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_ylim(bottom=0)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.suptitle('Change of the prediction when atoms lose their node features', fontsize=12)
    figure.supxlabel('fraction of atoms removed', fontsize=10, y=0.045)
    figure.supylabel('mean |change| (training standard deviations)', fontsize=10)
    figure.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    figure.savefig(os.path.join(folder, 'faithfulness.png'), dpi=150)
    plt.close(figure)


def load_members(folder, names):
    loaded = []
    for name in names:
        path = os.path.join(folder, f'{name}.pt')
        if not os.path.exists(path):
            raise FileNotFoundError(f'{path} not found. Run xai/run.py first.')
        loaded.append(torch.load(path, weights_only=False))
        if loaded[-1]['ids'] != loaded[0]['ids']:
            raise ValueError(f'{name} explains other molecules than {names[0]}')
    return loaded


def report(set_name, names, folder, maps=True):
    members = load_members(folder, names)
    ids, fractions = members[0]['ids'], members[0]['fractions']
    cache = load_cache()
    scaler = EnergyTermScaler(torch.zeros(2), torch.ones(2))  # only atoms and bonds are used
    graphs = list(QM9Graphs(cache, ids, scaler))
    heavy = [g.x[:, HYDROGEN] == 0 for g in graphs]

    out = analyse(members, heavy)
    write_tables(out, fractions, folder)
    n_random = len(members[0]['random_models'][RANDOMISATIONS[0]]['atoms'])
    with open(os.path.join(folder, 'summary.md'), 'w', encoding='utf-8') as f:
        f.write(summary(out, fractions, set_name, len(ids), n_random, len(members)))
    draw_figures(out, fractions, folder)
    if maps:
        chosen = range(min(MAP_MOLECULES, len(ids)))
        mean = [torch.stack([m['atoms'][i] for m in members]).mean(0) for i in chosen]
        draw_grid(ids[:len(mean)], graphs[:len(mean)],
                  [as_values(v, MAP_PROPERTIES, PROP_NAMES) for v in mean], MAP_PROPERTIES,
                  os.path.join(folder, 'atom_maps.png'))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--set', default='test', dest='set_name')
    parser.add_argument('--members', nargs='+', default=MEMBERS, choices=MEMBERS)
    args = parser.parse_args()
    folder = os.path.join(RESULTS_DIR, 'xai', args.set_name)
    report(args.set_name, args.members, folder)
    with open(os.path.join(folder, 'summary.md'), encoding='utf-8') as f:
        print(f.read().encode('ascii', 'replace').decode())
    print(f'written to {folder}')


if __name__ == '__main__':
    main()
