import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)
os.chdir(PROJ_ROOT)
os.makedirs('results', exist_ok=True)

plt.rcParams.update({'font.size': 9})
plt.rcParams['font.family'] = 'DejaVu Sans'

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
TEAL   = '#2ECBA8'
PURPLE = '#7B6FDE'
CORAL  = '#D95A30'
AMBER  = '#F5A623'
BLUE   = '#3A7BD5'
GREY   = '#E2E2E2'
OUT_BG = '#EAF0FB'
DARK   = '#1A1A1A'
WHITE  = '#FFFFFF'
ARROWC = '#555555'

# ASCII-safe helpers
_IN    = 'in'
_R     = 'R'
_TIMES = 'x'
_MID   = '.'
_ARR_L = '<-'
_ARR_R = '->'
_ALPHA = 'alpha'
_SIGMA = 'sum'
_PI    = 'pi'
_DELTA = 'delta'
_NORM  = '||'
_DOTS  = '...'
_MU    = 'mu'

# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 16))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')
fig.patch.set_facecolor('white')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def draw_box(xc, yc, w, h, fc, lines, tc=WHITE,
             rc=0.010, ec='white', lw=1.4, alpha=1.0):
    """
    Draw a rounded box.  lines = [(text, fontsize, bold), ...]
    Returns (top_y, bot_y) for this box.
    """
    x0, y0 = xc - w / 2, yc - h / 2
    patch = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle=f'round,pad=0,rounding_size={rc}',
        facecolor=fc, edgecolor=ec, linewidth=lw,
        alpha=alpha, zorder=3, transform=ax.transAxes, clip_on=False,
    )
    ax.add_patch(patch)
    n   = len(lines)
    pad = 0.007
    stp = (h - 2 * pad) / n
    for i, (txt, fs, bold) in enumerate(lines):
        ty = yc + h / 2 - pad - stp * (i + 0.5)
        ax.text(xc, ty, txt,
                ha='center', va='center',
                color=tc, fontsize=fs,
                fontweight='bold' if bold else 'normal',
                transform=ax.transAxes, zorder=4, clip_on=False)
    return yc + h / 2, yc - h / 2   # top_y, bot_y


def draw_arrow(x0, y0, x1, y1, rad=0.0, lw=1.35):
    ax.annotate('',
        xy=(x1, y1), xytext=(x0, y0),
        xycoords='axes fraction', textcoords='axes fraction',
        zorder=2,
        arrowprops=dict(
            arrowstyle='->', color=ARROWC, lw=lw,
            mutation_scale=13,
            connectionstyle=f'arc3,rad={rad}',
        ),
    )


# ---------------------------------------------------------------------------
# Row y-centres  (top → bottom)
# ---------------------------------------------------------------------------
YC = {
    'title':  0.970,
    'input':  0.920,
    'stream': 0.775,
    'embed':  0.635,
    'fusion': 0.518,
    'ln':     0.411,
    'pool':   0.309,
    'mth':    0.188,
    'out':    0.061,
}
H = {
    'input':  0.058,
    'stream': 0.118,
    'embed':  0.042,
    'fusion': 0.095,
    'ln':     0.040,
    'pool':   0.060,
    'mth':    0.078,
    'out':    0.046,
}
XS      = (0.170, 0.500, 0.830)
OUT_XS  = (0.155, 0.365, 0.575, 0.785)

# ---------------------------------------------------------------------------
# Figure title
# ---------------------------------------------------------------------------
ax.text(0.500, YC['title'],
        'QE-GNN  —  Architecture Overview',
        ha='center', va='center', fontsize=14, fontweight='bold',
        color=DARK, transform=ax.transAxes, zorder=4)

# ---------------------------------------------------------------------------
# Row 1 · Input
# ---------------------------------------------------------------------------
top_input, bot_input = draw_box(
    0.500, YC['input'], 0.610, H['input'], GREY,
    [
        ('QM9 Molecule', 11.0, True),
        ('x in R^(N x 22)  .  edge_index  .  3 edge feature sets', 8.5, False),
    ],
    tc=DARK, ec='#BBBBBB', lw=1.2,
)

# ---------------------------------------------------------------------------
# Row 2 · Three parallel streams
# ---------------------------------------------------------------------------
STREAM_SPECS = [
    (TEAL,   'Covalent Stream',
              'GINEConv x 3',
              'edge_dim = 11',
              'bond order . hybridisation . stereo'),
    (PURPLE, 'Conjugation Stream',
              'GINEConv x 3',
              'edge_dim = 4',
              'Wiberg proxy . pi-system . aromaticity'),
    (CORAL,  'Non-covalent Stream',
              'GINEConv x 3',
              'edge_dim = 5',
              'H-bond . Gasteiger delta . EN diff'),
]
stream_tops, stream_bots = [], []
for xc, (col, t1, t2, t3, t4) in zip(XS, STREAM_SPECS):
    top, bot = draw_box(
        xc, YC['stream'], 0.275, H['stream'], col,
        [(t1, 9.5, True), (t2, 8.5, False), (t3, 8.0, False), (t4, 7.5, False)],
    )
    stream_tops.append(top)
    stream_bots.append(bot)

# ---------------------------------------------------------------------------
# Row 3 · Node embeddings
# ---------------------------------------------------------------------------
EMBED_LABELS = [
    'h_cov  in R^(N x 128)',
    'h_conj  in R^(N x 128)',
    'h_ncov  in R^(N x 128)',
]
EMBED_COLS = [TEAL, PURPLE, CORAL]
emb_tops, emb_bots = [], []
for xc, label, col in zip(XS, EMBED_LABELS, EMBED_COLS):
    top, bot = draw_box(
        xc, YC['embed'], 0.228, H['embed'], col,
        [(label, 8.5, False)],
        alpha=0.82,
    )
    emb_tops.append(top)
    emb_bots.append(bot)

# ---------------------------------------------------------------------------
# Row 4 · Orbital Attention Gate
# ---------------------------------------------------------------------------
top_fus, bot_fus = draw_box(
    0.500, YC['fusion'], 0.845, H['fusion'], AMBER,
    [
        ('Property-Conditioned Orbital Attention Gate', 10.0, True),
        ('alpha = softmax( MLP( [h_cov || h_conj || h_ncov || e_task] ) )',
         8.5, False),
        ('h_fused = sum alpha_k . h_k',
         8.5, False),
    ],
    tc=DARK,
)
# XAI annotation — right of fusion box
ann_x = 0.500 + 0.845 / 2 + 0.013
ax.text(ann_x, YC['fusion'] + 0.014,
        'alpha in R^(N x 3)',
        ha='left', va='center', fontsize=7.5, fontstyle='italic',
        color='#7A4800', transform=ax.transAxes, zorder=4, clip_on=False)
ax.text(ann_x, YC['fusion'] - 0.014,
        '<- XAI attribution',
        ha='left', va='center', fontsize=7.5, fontstyle='italic',
        color='#7A4800', transform=ax.transAxes, zorder=4, clip_on=False)

# ---------------------------------------------------------------------------
# Row 5 · LayerNorm + Residual
# ---------------------------------------------------------------------------
top_ln, bot_ln = draw_box(
    0.500, YC['ln'], 0.490, H['ln'], GREY,
    [('LayerNorm + Residual', 9.0, False)],
    tc=DARK, ec='#BBBBBB', lw=1.2,
)

# ---------------------------------------------------------------------------
# Row 6 · Global Attention Pooling
# ---------------------------------------------------------------------------
top_pool, bot_pool = draw_box(
    0.500, YC['pool'], 0.560, H['pool'], GREY,
    [
        ('Global Attention Pooling', 9.5, False),
        ('h_graph  in R^(B x 128)', 8.5, False),
    ],
    tc=DARK, ec='#BBBBBB', lw=1.2,
)

# ---------------------------------------------------------------------------
# Row 7 · Multi-task heads
# ---------------------------------------------------------------------------
top_mth, bot_mth = draw_box(
    0.500, YC['mth'], 0.845, H['mth'], BLUE,
    [
        ('Multi-Task Output Heads', 10.0, True),
        ('12 x MLP Head  (128 -> 64 -> 1)', 8.5, False),
    ],
)

# ---------------------------------------------------------------------------
# Row 8 · Output property boxes
# ---------------------------------------------------------------------------
OUT_LABELS = ['mu (Debye)', 'HOMO (eV)', 'LUMO (eV)', '(x12)']
out_tops = []
for xc, label in zip(OUT_XS, OUT_LABELS):
    top, _ = draw_box(
        xc, YC['out'], 0.168, H['out'], OUT_BG,
        [(label, 8.5, False)],
        tc=BLUE, ec=BLUE, lw=1.2,
    )
    out_tops.append(top)

# ---------------------------------------------------------------------------
# Arrows
# ---------------------------------------------------------------------------

# Input → 3 streams  (fan out)
for xc in XS:
    rad = 0.0 if xc == 0.500 else (0.13 if xc < 0.500 else -0.13)
    draw_arrow(0.500, bot_input, xc, stream_tops[XS.index(xc)], rad=rad)

# Streams → embeddings
for xc, s_bot, e_top in zip(XS, stream_bots, emb_tops):
    draw_arrow(xc, s_bot, xc, e_top)

# Embeddings → fusion gate  (converge)
CONV_DST_X = (0.285, 0.500, 0.715)
for src_x, dst_x, e_bot in zip(XS, CONV_DST_X, emb_bots):
    draw_arrow(src_x, e_bot, dst_x, top_fus)

# Fusion → LayerNorm
draw_arrow(0.500, bot_fus, 0.500, top_ln)

# LayerNorm → Pool
draw_arrow(0.500, bot_ln, 0.500, top_pool)

# Pool → Multi-task heads
draw_arrow(0.500, bot_pool, 0.500, top_mth)

# Multi-task heads → outputs  (fan out)
for xc, o_top in zip(OUT_XS, out_tops):
    rad = 0.0 if abs(xc - 0.500) < 0.05 else (0.09 if xc < 0.500 else -0.09)
    draw_arrow(0.500, bot_mth, xc, o_top, rad=rad)

# ---------------------------------------------------------------------------
# Section labels on left margin
# ---------------------------------------------------------------------------
LABELS = [
    (YC['input'],  'INPUT'),
    (YC['stream'], 'STREAMS'),
    (YC['embed'],  'EMBEDDINGS'),
    (YC['fusion'], 'FUSION'),
    (YC['ln'],     'NORM'),
    (YC['pool'],   'POOLING'),
    (YC['mth'],    'OUTPUT'),
]
for yc, label in LABELS:
    ax.text(0.022, yc, label,
            ha='center', va='center', fontsize=6.5,
            color='#888888', fontweight='bold',
            rotation=90, transform=ax.transAxes, zorder=4, clip_on=False)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out_path = 'results/architecture_flowchart.png'
fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)
print(f'Saved {out_path}')


if __name__ == '__main__':
    pass
