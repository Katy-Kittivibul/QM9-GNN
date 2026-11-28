"""Save what trained runs predict.

    python training/evaluate.py results/main_seed0 results/main_seed1 --sets val cal test

Writes results/<run>/predictions.pt: for each set the molecule ids, targets, predicted
means and predicted variances in physical units, from best.pt. Set names refer to the
split the run was trained on, so a model is never scored on another split's sets.
"""
import argparse
import os
import sys

import torch  # noqa: I001  (must be imported before numpy)
from torch_geometric.loader import DataLoader

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.dataset import EnergyTermScaler, QM9Graphs, load_cache, load_split  # noqa: E402
from data.targets import TargetTransform  # noqa: E402
from model.qe_gnn import QEGNN  # noqa: E402
from training.train import save  # noqa: E402

PREDICTIONS_FILE = 'predictions.pt'
REPRODUCE_TOLERANCE = 1e-4  # standardised validation MAE, against the value in best.pt


@torch.no_grad()
def predict(model, loader, transform, device):
    """Targets, means and variances [N, 12] in physical units, in the loader's order."""
    model.eval()
    parts = {'ids': [], 'y': [], 'mean': [], 'var': []}
    for batch in loader:
        batch = batch.to(device)
        mean, var, _ = model(batch)
        parts['ids'].append(batch.mol_id.cpu())
        parts['y'].append(batch.y.double().cpu())
        parts['mean'].append(transform.inverse_mean(mean, batch.counts).cpu())
        parts['var'].append(transform.inverse_var(var).cpu())
    return {key: torch.cat(value) for key, value in parts.items()}


def evaluate_run(run_dir, sets, cache, splits=None, device=None):
    """Predict the named sets with the run's best checkpoint and save them."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best = torch.load(os.path.join(run_dir, 'best.pt'), map_location='cpu', weights_only=False)
    config = best['config']
    data = config['data']
    splits = load_split(data['split']) if splits is None else splits
    unknown = [name for name in sets if name not in splits]
    if unknown:
        raise KeyError(f"split '{data['split']}' has no set {', '.join(unknown)}")
    transform = TargetTransform.from_state_dict(best['transform'])
    scaler = EnergyTermScaler.from_state_dict(best['scaler'])
    model = QEGNN(**config['model']).to(device)
    model.load_state_dict(best['model'])

    result = {'seed': best['seed'], 'commit': best['commit'], 'epoch': best['epoch'],
              'split': data['split'], 'std': transform.std, 'sets': {}}
    for name in sets:
        loader = DataLoader(QM9Graphs(cache, splits[name], scaler),
                            batch_size=config['train']['eval_batch_size'])
        out = predict(model, loader, transform, device)
        result['sets'][name] = out
        # the validation set checks that checkpoint, features and transform still agree
        if name == data['val_set'] and data['val_subset'] is None:
            mae = float(((out['y'] - out['mean']).abs() / transform.std).mean())
            if abs(mae - best['best_mae']) > REPRODUCE_TOLERANCE:
                raise RuntimeError(f"{run_dir}: validation MAE {mae:.5f} differs from the "
                                   f"checkpoint's {best['best_mae']:.5f}")
    save(result, os.path.join(run_dir, PREDICTIONS_FILE))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='+', help='run folders, e.g. results/main_seed0')
    parser.add_argument('--sets', nargs='+', required=True, help='e.g. val cal test')
    args = parser.parse_args()

    cache = load_cache()
    for run_dir in args.runs:
        result = evaluate_run(run_dir, args.sets, cache)
        sizes = ', '.join(f"{name} {len(out['ids'])}" for name, out in result['sets'].items())
        print(f"{run_dir}: epoch {result['epoch']}, {sizes}", flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()
