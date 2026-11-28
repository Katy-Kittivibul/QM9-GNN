"""Compute every explanation for E0-E4 on one fixed set of molecules.

    python xai/run.py                          # 500 test molecules
    python xai/run.py --set val --molecules 50

Writes results/xai/<set>/E<seed>.pt (raw values, not committed). A finished member is
skipped unless --overwrite is given. Then run: python xai/report.py
"""
import argparse
import os
import random
import sys
import time

import torch  # noqa: I001  (must be imported before numpy)
from torch_geometric.data import Batch

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import EnergyTermScaler, QM9Graphs, load_cache, load_split  # noqa: E402
from data.targets import TargetTransform  # noqa: E402
from model.qe_gnn import QEGNN  # noqa: E402
from training.train import save  # noqa: E402
from xai.gate import molecule_weights  # noqa: E402
from xai.integrated_gradients import converged, explain  # noqa: E402
from xai.occlusion import occlude  # noqa: E402
from xai.tests import RANDOMISATIONS, faithfulness, randomised  # noqa: E402

RESULTS_DIR = os.path.join(PROJ_ROOT, 'results')
MEMBERS = {f'E{seed}': f'main_seed{seed}' for seed in range(5)}
SAMPLE_SEED = 42
FRACTIONS = [0.1, 0.2, 0.3, 0.5]  # of each molecule's atoms
DRAWS = 10
RANDOM_MODEL_IG_MOLECULES = 100  # the first of the sample; IG is the slow part


def sample_ids(ids, size):
    """The same molecules for every method and member."""
    return random.Random(SAMPLE_SEED).sample(list(ids), min(size, len(ids)))


def stream_effects(model, graphs, device, batch_size=256):
    """Gate weights [N, P, S], full [N, P] and occluded [N, S, P] means."""
    weights, full, dropped = [], [], []
    for start in range(0, len(graphs), batch_size):
        batch = Batch.from_data_list(graphs[start:start + batch_size]).to(device)
        weights.append(molecule_weights(model, batch).cpu())
        f, d = occlude(model, batch)
        full.append(f.cpu())
        dropped.append(d.permute(1, 0, 2).cpu())
    return torch.cat(weights), torch.cat(full), torch.cat(dropped)


def atom_scores(attributions):
    """Signed attribution per atom, summed over features: list of [properties, atoms]."""
    return [a.sum(dim=2) for a in attributions]


def explain_model(model, graphs, device, ig_molecules=None):
    """Gate and occlusion on all graphs, IG on the first ig_molecules (default: all)."""
    weights, full, dropped = stream_effects(model, graphs, device)
    attributions, delta, gap, steps = explain(model, graphs[:ig_molecules], device)
    return {
        'weights': weights, 'full': full, 'dropped': dropped,
        'atoms': atom_scores(attributions),
        # mean |attribution| of each node feature, per molecule: [N, P, F]
        'features': torch.stack([a.abs().mean(dim=1) for a in attributions]),
        'delta': delta, 'gap': gap, 'steps': steps,
    }


def explain_member(run_dir, ids, cache, device):
    best = torch.load(os.path.join(run_dir, 'best.pt'), map_location='cpu', weights_only=False)
    config = best['config']
    scaler = EnergyTermScaler.from_state_dict(best['scaler'])
    transform = TargetTransform.from_state_dict(best['transform'])
    graphs = list(QM9Graphs(cache, ids, scaler))
    model = QEGNN(**config['model']).to(device).eval()
    model.load_state_dict(best['model'])
    model.requires_grad_(False)  # only inputs need gradients

    start = time.time()

    def progress(what):
        print(f'  {what} done at {time.time() - start:.0f} s', flush=True)

    out = explain_model(model, graphs, device)
    progress('gate, occlusion and IG')
    batch = Batch.from_data_list(graphs)
    out.update(ids=list(ids), std=transform.std,
               target=transform.transform(batch.y, batch.counts).float(),
               fractions=FRACTIONS)
    out['faithfulness'] = faithfulness(model, graphs, [a.abs() for a in out['atoms']],
                                       FRACTIONS, DRAWS, device)
    progress('faithfulness')
    out['random_models'] = {}
    for stage in RANDOMISATIONS:
        other = randomised(model, config['model'], stage, seed=1000 + best['seed'])
        other.requires_grad_(False)
        result = explain_model(other, graphs, device, RANDOM_MODEL_IG_MOLECULES)
        del result['features']
        out['random_models'][stage] = result
        progress(f'random {stage}')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--set', default='test', dest='set_name')
    parser.add_argument('--molecules', type=int, default=500)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache = load_cache()
    ids = sample_ids(load_split('main')[args.set_name], args.molecules)
    folder = os.path.join(RESULTS_DIR, 'xai', args.set_name)
    os.makedirs(folder, exist_ok=True)
    for member, run in MEMBERS.items():
        path = os.path.join(folder, f'{member}.pt')
        if os.path.exists(path) and not args.overwrite:
            if torch.load(path, weights_only=False)['ids'] != ids:
                raise ValueError(f'{path} holds other molecules; use --overwrite')
            print(f'{member}: already done', flush=True)
            continue
        start = time.time()
        out = explain_member(os.path.join(RESULTS_DIR, run), ids, cache, device)
        save(out, path)
        passed = converged(out['gap'], out['delta']).float().mean()
        print(f"{member}: {len(ids)} molecules, completeness passed for {passed:.1%}, "
              f"median steps {int(out['steps'].median())}, max {int(out['steps'].max())}, "
              f"{time.time() - start:.0f} s", flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()
