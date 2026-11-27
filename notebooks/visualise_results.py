import os
import sys
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

mpl.rcParams.update({
    'font.family':        'serif',
    'font.size':          11,
    'axes.titlesize':     13,
    'axes.labelsize':     11,
    'xtick.labelsize':    10,
    'ytick.labelsize':    10,
    'figure.dpi':         300,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          True,
    'grid.alpha':         0.3,
    'grid.linestyle':     '--',
})

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)
os.chdir(PROJ_ROOT)

PROP_NAMES   = ['dipole', 'polar', 'homo', 'lumo', 'gap', 'r2',
                'zpve', 'u0', 'u298', 'h298', 'g298', 'cv']
PROP_UNITS   = ['Debye', 'Bohr³', 'eV', 'eV', 'eV', 'Bohr²',
                'eV', 'kcal/mol', 'kcal/mol', 'kcal/mol', 'kcal/mol', 'cal/mol·K']
STREAM_NAMES = ['cov', 'conj', 'ncov', 'geom']

EXPECTED_STREAM = {0: 3, 2: 1, 3: 1, 4: 1, 6: 0, 7: 2, 8: 2, 9: 2, 10: 2}

STREAM_COLOURS = {
    'cov':  '#2ECBA8',
    'conj': '#7B6FDE',
    'ncov': '#D95A30',
    'geom': '#F7A828',
}

RESULTS = 'results'
os.makedirs(RESULTS, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Training curves
# ---------------------------------------------------------------------------

def plot_training_curves():
    path = os.path.join(RESULTS, 'training_curves.pt')
    data = torch.load(path, map_location='cpu')
    train_losses = np.array(data['train_losses'])
    val_losses   = np.array(data['val_losses'])
    epochs       = np.arange(1, len(train_losses) + 1)

    window    = 5
    val_roll  = np.convolve(val_losses, np.ones(window) / window, mode='valid')
    roll_ep   = np.arange(window, len(val_losses) + 1)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(epochs, train_losses, label='Train', linewidth=1.5, color='#2196f3')
    ax.plot(epochs, val_losses,   label='Val (raw)', linewidth=1.0,
            color='#ff5722', alpha=0.3)
    ax.plot(roll_ep, val_roll, label=f'Val ({window}-ep avg)', linewidth=2.2,
            color='#ff5722')
    ax.fill_between(epochs, train_losses, val_losses, alpha=0.07, color='#607d8b')

    best_epoch = int(np.argmin(val_losses)) + 1
    best_val   = float(val_losses.min())
    ax.axvline(best_epoch, color='#555555', linestyle=':', linewidth=1.2)
    ax.text(best_epoch + 0.4, best_val + 1.5,
            f'best={best_val:.3f}\n(ep {best_epoch})',
            fontsize=8.5, color='#555555', va='bottom')

    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training & Validation Loss')
    ax.legend(fontsize=9.5)
    fig.tight_layout()
    out = os.path.join(RESULTS, 'training_curves.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# 2. MAE per property
# ---------------------------------------------------------------------------

def plot_mae_per_property():
    mae_data = torch.load(os.path.join(RESULTS, 'mae_per_property.pt'), map_location='cpu')
    stats    = torch.load('configs/target_stats.pt', map_location='cpu')
    mae      = mae_data['mae_per_property'].numpy()
    std      = stats['std'].numpy()

    pct = mae / (std + 1e-8) * 100

    colors = ['#4caf50' if p < 15 else ('#ff9800' if p < 30 else '#f44336') for p in pct]

    xlabels = [f'{n}\n({u})' for n, u in zip(PROP_NAMES, PROP_UNITS)]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(xlabels, pct, color=colors, edgecolor='white', linewidth=0.6, zorder=3)

    for bar, p in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(pct) * 0.01,
                f'{p:.1f}%', ha='center', va='bottom', fontsize=8.5)

    ax.axhline(15, color='#4caf50', linestyle='--', linewidth=1.0, zorder=2, label='15 % threshold')
    ax.axhline(30, color='#ff9800', linestyle='--', linewidth=1.0, zorder=2, label='30 % threshold')

    ax.set_ylabel('Relative error  MAE / σ  (%)')
    ax.set_title('MAE per Property (% of training std)')
    ax.set_ylim(0, max(pct) * 1.20)
    ax.tick_params(axis='x', rotation=0)

    legend_patches = [
        mpatches.Patch(color='#4caf50', label='< 15 %'),
        mpatches.Patch(color='#ff9800', label='15 – 30 %'),
        mpatches.Patch(color='#f44336', label='> 30 %'),
    ]
    ax.legend(handles=legend_patches, fontsize=9.5, loc='upper right', frameon=False)
    fig.tight_layout()
    out = os.path.join(RESULTS, 'mae_per_property.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# 3. Alpha heatmap
# ---------------------------------------------------------------------------

def plot_alpha_heatmap():
    xai_data    = torch.load(os.path.join(RESULTS, 'xai_results.pt'), map_location='cpu')
    prop_alphas = xai_data['prop_alphas']

    alpha_matrix = np.stack(
        [prop_alphas[i].mean(dim=0).numpy() for i in range(12)]
    )   # [12, 4]

    cmap = sns.diverging_palette(220, 20, as_cmap=True)

    fig, ax = plt.subplots(figsize=(7, 9))
    sns.heatmap(
        alpha_matrix,
        xticklabels=STREAM_NAMES,
        yticklabels=PROP_NAMES,
        annot=True, fmt='.3f',
        cmap=cmap, vmin=0, vmax=1,
        linewidths=0.5, linecolor='#cccccc',
        ax=ax,
    )

    # Bold annotation of dominant cell per row
    n_streams = len(STREAM_NAMES)
    for row_idx in range(12):
        dom_col = int(alpha_matrix[row_idx].argmax())
        ann_idx = row_idx * n_streams + dom_col
        if ann_idx < len(ax.texts):
            ax.texts[ann_idx].set_fontweight('bold')
            ax.texts[ann_idx].set_fontsize(11)

    # Red border on expected dominant cell
    for prop_idx, stream_idx in EXPECTED_STREAM.items():
        ax.add_patch(mpatches.FancyBboxPatch(
            (stream_idx, prop_idx), 1, 1,
            boxstyle='square,pad=0',
            fill=False, edgecolor='#d32f2f', linewidth=2.2,
            transform=ax.transData, clip_on=False,
        ))

    # Column totals footer
    col_totals = alpha_matrix.sum(axis=0)
    for j, total in enumerate(col_totals):
        ax.text(j + 0.5, 12.55, f'Σ={total:.2f}',
                ha='center', va='center', fontsize=8.5,
                color='#333333', transform=ax.transData)

    ax.set_title(
        'Mean Gate Weight α per Property\n'
        'Values show mean softmax weight α ∈ [0,1], rows sum to 1',
        fontsize=11, pad=14,
    )
    ax.set_xlabel('Stream', labelpad=25)
    ax.set_ylabel('Property')
    fig.tight_layout()
    out = os.path.join(RESULTS, 'alpha_heatmap.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# 4. Stream ablation chart
# ---------------------------------------------------------------------------

def _run_ablation(model, test_loader, device, stream_idx, mean_t, std_t):
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch  = batch.to(device)
            h_cov  = model.stream_cov(batch.x, batch.edge_index, batch.edge_attr)
            h_conj = model.stream_conj(batch.x, batch.edge_index, batch.edge_attr_conj)
            h_ncov = model.stream_ncov(batch.x, batch.edge_index_ncov, batch.edge_attr_ncov)
            h_geom = model.stream_geom(batch.x, batch.edge_index_geom, batch.edge_attr_geom)
            if stream_idx == 0:
                h_cov  = torch.zeros_like(h_cov)
            elif stream_idx == 1:
                h_conj = torch.zeros_like(h_conj)
            elif stream_idx == 2:
                h_ncov = torch.zeros_like(h_ncov)
            else:
                h_geom = torch.zeros_like(h_geom)
            preds_list = []
            for task_idx in range(12):
                h_fused, _ = model.fusion(h_cov, h_conj, h_ncov, h_geom, task_idx)
                h_fused    = model.norm(h_fused)
                h_graph    = model.pool(h_fused, batch.batch)
                preds_list.append(model.heads.heads[task_idx](h_graph))
            preds = torch.cat(preds_list, dim=-1)
            all_preds.append(preds)
            all_targets.append(batch.y)
    preds_norm   = torch.cat(all_preds,   dim=0)
    targets_norm = torch.cat(all_targets, dim=0)
    preds_orig   = preds_norm   * std_t + mean_t
    targets_orig = targets_norm * std_t + mean_t
    return (preds_orig - targets_orig).abs().mean(dim=0).cpu().numpy()


def plot_ablation_chart():
    from model.qe_gnn import QEGNN
    from data.dataset_loader import load_qm9_cached

    baseline_data = torch.load(os.path.join(RESULTS, 'mae_per_property.pt'), map_location='cpu')
    baseline_mae  = baseline_data['mae_per_property'].numpy()

    ckpt   = torch.load(os.path.join(RESULTS, 'best_model.pt'), map_location='cpu')
    config = ckpt['config']
    stats  = torch.load('configs/target_stats.pt', map_location='cpu')

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')

    model = QEGNN(
        hidden_dim=config['hidden_dim'],
        num_layers=config['num_layers'],
        dropout=config['dropout'],
        activation=config['activation'],
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    mean_t = stats['mean'].to(device)
    std_t  = stats['std'].to(device)

    test_loader = load_qm9_cached(config['root'], 'test')

    delta_maes = {}
    for si, sname in enumerate(STREAM_NAMES):
        print(f'  ablating stream: {sname} ...')
        delta_maes[sname] = _run_ablation(model, test_loader, device, si, mean_t, std_t) - baseline_mae

    small_props = [0, 1, 2, 3, 4, 6, 11]
    large_props = [5, 7, 8, 9, 10]
    width = 0.18

    stream_colors = [STREAM_COLOURS[s] for s in STREAM_NAMES]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(14, 8),
        gridspec_kw={'hspace': 0.60},
    )

    for ax, prop_indices in [(ax_top, small_props), (ax_bot, large_props)]:
        x      = np.arange(len(prop_indices))
        labels = [PROP_NAMES[i] for i in prop_indices]

        for si, sname in enumerate(STREAM_NAMES):
            vals   = np.array([delta_maes[sname][i] for i in prop_indices])
            offset = (si - 1.5) * width
            bars   = ax.bar(x + offset, vals, width,
                            label=f'zero {sname}',
                            color=stream_colors[si], alpha=0.88,
                            edgecolor='white', linewidth=0.5)

            for bar, v, pi in zip(bars, vals, prop_indices):
                if baseline_mae[pi] > 0 and v > 0:
                    pct = v / baseline_mae[pi] * 100
                    ax.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + abs(vals).max() * 0.02,
                            f'+{pct:.0f}%',
                            ha='center', va='bottom', fontsize=6.5, color='#333333')

        ax.axhline(0, color='black', linewidth=0.8, zorder=5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, ha='center')
        ax.set_ylabel('Δ MAE  (ablated − baseline)')
        ax.legend(fontsize=9.5, frameon=False)

    ax_top.set_title('Stream Ablation — small-scale properties  (dipole · polar · homo · lumo · gap · zpve · cv)')
    ax_bot.set_title('Stream Ablation — large-scale properties  (r2 · u0 · u298 · h298 · g298)')

    fig.suptitle(
        'MAE increase when each stream is zeroed out  (higher = stream is more important)',
        fontsize=12,
    )
    fig.tight_layout()
    out = os.path.join(RESULTS, 'ablation_chart.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# 5. Per-atom alpha map (molecule SVG drawings)
# ---------------------------------------------------------------------------

def plot_atom_alpha_map():
    try:
        from model.qe_gnn import QEGNN
        from data.dataset_loader import _normalize_targets
        from torch_geometric.datasets import QM9
        from rdkit.Chem import rdDepictor

        STREAM_RGB = {
            0: (0x2E / 255, 0xCB / 255, 0xA8 / 255),
            1: (0x7B / 255, 0x6F / 255, 0xDE / 255),
            2: (0xD9 / 255, 0x5A / 255, 0x30 / 255),
            3: (0xF7 / 255, 0xA8 / 255, 0x28 / 255),
        }
        STREAM_LABEL = {0: 'cov', 1: 'conj', 2: 'ncov', 3: 'geom'}

        if not os.path.exists('results/best_model.pt'):
            print('plot_atom_alpha_map: results/best_model.pt not found, skipping')
            return
        if not os.path.exists('data/cache/edges_test.pt'):
            print('plot_atom_alpha_map: data/cache/edges_test.pt not found, skipping')
            return
        sdf_path = 'qm9_data/raw/gdb9.sdf'
        if not os.path.exists(sdf_path):
            print(f'plot_atom_alpha_map: {sdf_path} not found, skipping')
            return

        ckpt   = torch.load('results/best_model.pt', map_location='cpu')
        config = ckpt['config']

        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = torch.device('cuda:0')
        else:
            device = torch.device('cpu')

        model = QEGNN(
            hidden_dim=config['hidden_dim'],
            num_layers=config['num_layers'],
            dropout=config['dropout'],
            activation=config['activation'],
        ).to(device)
        model.load_state_dict(ckpt['model_state_dict'])
        model.eval()

        dataset    = QM9(root=config['root'])
        edge_cache = torch.load('data/cache/edges_test.pt', map_location='cpu')
        stats      = torch.load('configs/target_stats.pt', map_location='cpu')
        mean, std  = stats['mean'], stats['std']

        suppl = Chem.SDMolSupplier(sdf_path, removeHs=False)
        valid_mols = []
        for mol in suppl:
            if mol is None:
                continue
            try:
                Chem.SanitizeMol(mol)
                Chem.FastFindRings(mol)
                valid_mols.append(mol)
                if len(valid_mols) >= 500:
                    break
            except Exception:
                continue

        candidates = {'no': None, 'aromatic': None, 'simple': None}
        mol_labels  = {'no': 'N/O molecule', 'aromatic': 'aromatic', 'simple': 'simple hydrocarbon'}

        for sdf_idx, mol in enumerate(valid_mols):
            if all(v is not None for v in candidates.values()):
                break
            z      = [a.GetAtomicNum() for a in mol.GetAtoms()]
            heavy  = [zi for zi in z if zi != 1]
            has_NO = any(zi in (7, 8) for zi in z)
            all_C  = all(zi == 6 for zi in heavy)
            Chem.FastFindRings(mol)
            is_aro = mol.GetRingInfo().NumRings() > 0
            if candidates['no'] is None and has_NO:
                candidates['no'] = (sdf_idx, mol)
            if candidates['aromatic'] is None and is_aro:
                candidates['aromatic'] = (sdf_idx, mol)
                mol_labels['aromatic'] = 'aromatic'
            if candidates['simple'] is None and all_C and not is_aro and 2 <= len(heavy) <= 3:
                candidates['simple'] = (sdf_idx, mol)

        os.makedirs(RESULTS, exist_ok=True)
        TEST_START = 120000

        for key, val in candidates.items():
            if val is None:
                print(f'plot_atom_alpha_map: no molecule found for "{key}", skipping')
                continue

            sdf_idx, mol = val
            try:
                cache_idx = min(sdf_idx, len(edge_cache) - 1)
                cached = edge_cache[cache_idx]
                raw    = dataset[TEST_START + cache_idx]

                raw.x               = cached['x']
                raw.edge_attr       = cached['edge_attr']
                raw.edge_attr_conj  = cached['edge_attr_conj']
                raw.edge_index_ncov = cached['edge_index_ncov']
                raw.edge_attr_ncov  = cached['edge_attr_ncov']
                raw.edge_index_geom = cached['edge_index_geom']
                raw.edge_attr_geom  = cached['edge_attr_geom']
                raw = _normalize_targets(raw, mean, std)
                raw.batch = torch.zeros(raw.x.shape[0], dtype=torch.long)
                raw = raw.to(device)

                with torch.no_grad():
                    _, alphas = model(raw)

                alpha_mean = alphas.mean(dim=0).cpu()
                dominant   = alpha_mean.argmax(dim=-1)
                N          = min(alpha_mean.shape[0], mol.GetNumAtoms())

                atom_colours = {i: STREAM_RGB[dominant[i].item()] for i in range(N)}

                try:
                    rdDepictor.Compute2DCoords(mol)
                except Exception:
                    pass

                drawer_svg = rdMolDraw2D.MolDraw2DSVG(500, 350)
                drawer_svg.drawOptions().addAtomIndices = False
                drawer_svg.DrawMolecule(
                    mol,
                    highlightAtoms=list(range(N)),
                    highlightAtomColors=atom_colours,
                )
                drawer_svg.FinishDrawing()
                out_svg = os.path.join(RESULTS, f'atom_alpha_{key}.svg')
                with open(out_svg, 'w') as f:
                    f.write(drawer_svg.GetDrawingText())

                drawer_png = rdMolDraw2D.MolDraw2DCairo(400, 300)
                drawer_png.drawOptions().addAtomIndices = False
                drawer_png.DrawMolecule(
                    mol,
                    highlightAtoms=list(range(N)),
                    highlightAtomColors=atom_colours,
                )
                drawer_png.FinishDrawing()
                out_png = os.path.join(RESULTS, f'atom_alpha_{key}.png')
                with open(out_png, 'wb') as f:
                    f.write(drawer_png.GetDrawingText())

                dom = [STREAM_LABEL[dominant[i].item()] for i in range(N)]
                print(f'Saved {out_svg} + {out_png}  ({mol_labels[key]}, {N} atoms, dominant: {dom})')
            except Exception as e:
                print(f'plot_atom_alpha_map: error for "{key}" mol at sdf_idx {sdf_idx}: {e}')

    except Exception as e:
        print(f'plot_atom_alpha_map: {e}')


# ---------------------------------------------------------------------------
# 6. Alpha comparison heatmap — 4-stream
# ---------------------------------------------------------------------------

def plot_alpha_comparison():
    print('=== Plot 6: Alpha comparison ===')
    path = os.path.join(RESULTS, 'alpha_per_property.pt')
    if not os.path.exists(path):
        print(f'plot_alpha_comparison: {path} not found — run xai_attribution.py first')
        return

    d = torch.load(path, map_location='cpu')
    if isinstance(d, dict) and 'prop_alphas' in d:
        d = d['prop_alphas']
    alpha_matrix = np.stack([d[i].mean(dim=0).numpy() for i in range(12)])  # [12, 4]

    cmap = sns.diverging_palette(220, 20, as_cmap=True)

    fig, ax = plt.subplots(figsize=(7, 9))
    sns.heatmap(
        alpha_matrix,
        xticklabels=STREAM_NAMES,
        yticklabels=PROP_NAMES,
        annot=True, fmt='.3f',
        cmap=cmap, vmin=0, vmax=1,
        linewidths=0.5, linecolor='#cccccc',
        ax=ax,
    )

    n_streams = len(STREAM_NAMES)
    for row_idx in range(12):
        dom_col = int(alpha_matrix[row_idx].argmax())
        ann_idx = row_idx * n_streams + dom_col
        if ann_idx < len(ax.texts):
            ax.texts[ann_idx].set_fontweight('bold')
            ax.texts[ann_idx].set_fontsize(11)

    ax.set_title('Alpha per Property — 4-stream QE-GNN', fontsize=11, pad=14)
    ax.set_xlabel('Stream', labelpad=25)
    ax.set_ylabel('Property')
    fig.tight_layout()
    out = os.path.join(RESULTS, 'alpha_comparison.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------
# 7. IG attribution bar charts (top-8 per property)
# ---------------------------------------------------------------------------

def plot_ig_bars():
    path = os.path.join(RESULTS, 'ig_attributions.pt')
    if not os.path.exists(path):
        path = os.path.join(RESULTS, 'xai_results.pt')
        if not os.path.exists(path):
            print('plot_ig_bars: ig_attributions.pt and xai_results.pt not found, skipping')
            return

    raw        = torch.load(path, map_location='cpu')
    ig_results = raw.get('ig_results', raw)

    TARGET_INDICES = [0, 2, 3, 4, 6]
    TARGET_NAMES   = {0: 'dipole', 2: 'homo', 3: 'lumo', 4: 'gap', 6: 'zpve'}

    DIM_NAMES = {
        0: 'C-type',     1: 'N-type',     2: 'O-type',    3: 'F-type',
        4: 'H-type',     5: 'other-type',
        6: 'sp',         7: 'sp2',        8: 'sp3',
        9: 'aromatic',  10: 'H-count',   11: 'charge',   12: 'in-ring',
        13: 'degree',   14: 'valence',   15: 'mass',
        16: 'gasteiger',17: 'EN',        18: 'donor',    19: 'acceptor',
        20: 'radical',  21: 'dim21',
    }

    def _dim_colour(d):
        if d <= 5:  return '#4472C4'
        if d <= 8:  return '#70AD47'
        if d <= 12: return '#ED7D31'
        if d <= 15: return '#C00000'
        return '#7030A0'

    plot_indices = [i for i in TARGET_INDICES if i in ig_results]
    if not plot_indices:
        print('plot_ig_bars: no valid IG data found, skipping')
        return

    # Precompute all top-8 data to find shared x-axis max
    panels_data = []
    global_max  = 0.0
    for prop_idx in plot_indices:
        valid = [a for a in ig_results[prop_idx] if a is not None]
        if not valid:
            panels_data.append(None)
            continue
        mean_abs = torch.stack([a.abs().mean(dim=0) for a in valid]).mean(dim=0)
        top8     = mean_abs.topk(8)
        dims     = top8.indices.tolist()
        vals     = top8.values.tolist()
        order    = sorted(range(8), key=lambda k: vals[k])
        panels_data.append({
            'names':  [DIM_NAMES.get(dims[i], f'dim{dims[i]}') for i in order],
            'vals':   [vals[i] for i in order],
            'colors': [_dim_colour(dims[i]) for i in order],
        })
        global_max = max(global_max, max(vals))

    n   = len(plot_indices)
    fig, axes = plt.subplots(1, n, figsize=(16, 6))
    fig.subplots_adjust(wspace=0.45)
    if n == 1:
        axes = [axes]

    for ax, prop_idx, pd in zip(axes, plot_indices, panels_data):
        if pd is None:
            ax.set_title(f'{TARGET_NAMES[prop_idx]}\n(no data)')
            continue

        bars = ax.barh(pd['names'], pd['vals'], color=pd['colors'],
                       edgecolor='white', linewidth=0.5)

        for bar, v in zip(bars, pd['vals']):
            ax.text(v + global_max * 0.01, bar.get_y() + bar.get_height() / 2,
                    f'{v:.4f}', va='center', fontsize=7.5)

        ax.set_xlim(0, global_max * 1.18)
        ax.set_title(TARGET_NAMES[prop_idx])
        ax.set_xlabel('Mean |IG|')

    legend_patches = [
        mpatches.Patch(color='#4472C4', label='atom type (0–5)'),
        mpatches.Patch(color='#70AD47', label='hybridisation (6–8)'),
        mpatches.Patch(color='#ED7D31', label='structural (9–12)'),
        mpatches.Patch(color='#C00000', label='size/mass (13–15)'),
        mpatches.Patch(color='#7030A0', label='electronic (16–21)'),
    ]
    fig.legend(handles=legend_patches, loc='lower center', ncol=5,
               fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle('IG Feature Attribution — top-8 node features per property')
    out = os.path.join(RESULTS, 'ig_bars.png')
    fig.savefig(out, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out}')


# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print('=== Plot 1: Training curves ===')
    plot_training_curves()

    print('=== Plot 2: MAE per property ===')
    plot_mae_per_property()

    print('=== Plot 3: Alpha heatmap ===')
    plot_alpha_heatmap()

    print('=== Plot 4: Ablation chart ===')
    plot_ablation_chart()

    print('=== Plot 5: Per-atom alpha map ===')
    plot_atom_alpha_map()

    plot_alpha_comparison()

    print('=== Plot 7: IG attribution bars ===')
    plot_ig_bars()

    print('\nAll plots saved to results/')
