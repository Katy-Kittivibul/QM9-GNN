"""Featurize every eligible molecule once and save a single cache file.

    python data/build_cache.py            # writes data/cache/qm9_features.pt
    python data/build_cache.py --force

Splits select molecules from this cache by their dataset index. Any failure stops the
build and names the molecule; nothing is replaced by placeholder values.
"""
import argparse
import json
import os
import sys

# torch must be imported before numpy and rdkit, or its DLLs fail to load on Windows.
import torch  # noqa: I001
from rdkit import Chem, RDLogger
from tqdm import tqdm

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.features import CONJ_FEATURES, COV_FEATURES, NODE_FEATURES, featurize  # noqa: E402
from data.targets import element_counts  # noqa: E402

CACHE_PATH = os.path.join(PROJ_ROOT, 'data', 'cache', 'qm9_features.pt')

# edge stream -> tensors stored per edge, in addition to its edge_index
STREAMS = {
    'edge_index': ['edge_attr'],
    'edge_index_conj': ['edge_attr_conj'],
    'edge_index_ncov': ['edge_attr_ncov', 'dist_ncov'],
    'edge_index_geom': ['dist_geom'],
}


def load_molecule(mol, numbers):
    """Check one SDF entry against its PyG atoms and sanitize it."""
    if [a.GetAtomicNum() for a in mol.GetAtoms()] != numbers:
        raise ValueError('atoms in gdb9.sdf do not match the PyG entry')
    Chem.SanitizeMol(mol)
    return mol


def pack(molecules):
    """List of per-molecule dicts -> concatenated tensors with offsets."""
    packed, offsets = {}, {}
    sizes = torch.tensor([len(m['x']) for m in molecules])
    offsets['node'] = torch.cat([torch.zeros(1, dtype=torch.long), sizes.cumsum(0)])
    packed['x'] = torch.cat([m['x'] for m in molecules])
    for index_key, value_keys in STREAMS.items():
        sizes = torch.tensor([m[index_key].shape[1] for m in molecules])
        offsets[index_key] = torch.cat([torch.zeros(1, dtype=torch.long), sizes.cumsum(0)])
        # local atom indices are below 256, so one byte each is enough
        packed[index_key] = torch.cat([m[index_key].to(torch.uint8) for m in molecules], dim=1)
        for key in value_keys:
            packed[key] = torch.cat([m[key] for m in molecules])
    for key in ('y', 'counts'):
        packed[key] = torch.stack([m[key] for m in molecules])
    return packed, offsets


def build(root, eligible):
    from torch_geometric.datasets import QM9

    dataset = QM9(root=root)
    wanted = {}
    for i in eligible:
        data = dataset[i]
        wanted[data.name] = (i, data.z.clone(), data.y[0, :12].clone())

    RDLogger.DisableLog('rdApp.*')
    results = {}
    supplier = Chem.SDMolSupplier(os.path.join(root, 'raw', 'gdb9.sdf'),
                                  removeHs=False, sanitize=False)
    progress = tqdm(total=len(wanted), desc='featurize', mininterval=10)
    for mol in supplier:
        if mol is None or mol.GetProp('_Name') not in wanted:
            continue
        name = mol.GetProp('_Name')
        index, z, y = wanted[name]
        try:
            features = featurize(load_molecule(mol, z.tolist()))
        except Exception as error:
            raise RuntimeError(f'featurization failed for {name} (index {index})') from error
        features['y'] = y
        features['counts'] = element_counts(z).float()
        results[index] = features
        progress.update()
    progress.close()

    missing = [i for i in eligible if i not in results]
    if missing:
        raise RuntimeError(f'{len(missing)} eligible molecules were not found, e.g. {missing[:5]}')
    packed, offsets = pack([results[i] for i in eligible])
    return {
        'indices': torch.tensor(eligible),
        'data': packed,
        'offsets': offsets,
        'feature_names': {'x': NODE_FEATURES, 'edge_attr': COV_FEATURES,
                          'edge_attr_conj': CONJ_FEATURES,
                          'edge_attr_ncov': ['elec', 'vdw', 'h_bond', 'is_14']},
    }


def report(cache):
    """Print sizes, and constant feature columns on the main training set."""
    with open(os.path.join(PROJ_ROOT, 'splits', 'main.json'), encoding='utf-8') as f:
        train = set(json.load(f)['sets']['train'])
    in_train = torch.tensor([i in train for i in cache['indices'].tolist()])
    data, offsets = cache['data'], cache['offsets']
    print(f"molecules {len(cache['indices'])} | atoms {len(data['x'])}")
    for index_key in STREAMS:
        counts = offsets[index_key].diff()
        print(f'{index_key:16s} edges {int(counts.sum()):>10d} | molecules with none '
              f'{int((counts == 0).sum())}')
    for key, names in cache['feature_names'].items():
        stream = {'x': 'node', 'edge_attr': 'edge_index', 'edge_attr_conj': 'edge_index_conj',
                  'edge_attr_ncov': 'edge_index_ncov'}[key]
        mask = in_train.repeat_interleave(offsets[stream].diff())
        values = data[key][mask]
        low, high = values.min(0).values, values.max(0).values
        constant = [(names[i], float(low[i])) for i in range(len(names)) if low[i] == high[i]]
        print(f'{key}: constant on main train: {constant or "none"}')
        if not torch.isfinite(data[key]).all():
            raise RuntimeError(f'non-finite values in {key}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=os.path.join(PROJ_ROOT, 'qm9_data'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    if os.path.exists(CACHE_PATH) and not args.force:
        raise SystemExit(f'{CACHE_PATH} already exists. Use --force to rebuild it.')

    with open(os.path.join(PROJ_ROOT, 'splits', 'eligibility.json'), encoding='utf-8') as f:
        eligible = json.load(f)['eligible']
    cache = build(args.root, eligible)
    report(cache)
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    torch.save(cache, CACHE_PATH + '.tmp')
    os.replace(CACHE_PATH + '.tmp', CACHE_PATH)
    print(f'saved {CACHE_PATH} ({os.path.getsize(CACHE_PATH) / 1e6:.0f} MB)')


if __name__ == '__main__':
    main()
