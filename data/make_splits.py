"""Create the eligible-molecule list and the committed split files.

    python data/make_splits.py            # writes splits/, refuses to overwrite
    python data/make_splits.py --force

All indices are positions in the processed PyG QM9 dataset.
"""
import argparse
import json
import os
import sys

# torch must be imported before numpy and rdkit, or its DLLs fail to load on Windows.
import torch  # noqa: F401, I001
import numpy as np
from rdkit import Chem, RDLogger

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)
SPLIT_DIR = os.path.join(PROJ_ROOT, 'splits')
SEED = 42

MAIN_FRACTION = 0.6
MAIN_SHARES = {'train': 0.70, 'val': 0.10, 'cal': 0.05}      # test takes the rest
SMALL_SHARES = {'small_train': 0.70, 'small_val': 0.10, 'small_cal': 0.05}  # small_test the rest
LARGE_SIZES = {'large_test': 12000, 'large_finetune': 1000,
               'large_finetune_val': 500, 'large_recal': 1000}
SMALL_MAX_HEAVY = 8
LARGE_HEAVY = 9


def _partition(indices, shares, rest_name):
    """Cut an already shuffled list by shares; the last set takes the remainder."""
    sets, start = {}, 0
    for name, share in shares.items():
        n = round(share * len(indices))
        sets[name] = indices[start:start + n]
        start += n
    sets[rest_name] = indices[start:]
    return sets


def make_main_split(eligible, seed=SEED):
    rng = np.random.default_rng(seed)
    n = round(MAIN_FRACTION * len(eligible))
    chosen = rng.permutation(np.asarray(eligible))[:n].tolist()
    sets = _partition(chosen, MAIN_SHARES, 'test')
    return {name: sorted(ids) for name, ids in sets.items()}


def make_size_split(eligible, heavy_atoms, seed=SEED):
    """eligible: dataset indices. heavy_atoms: dict index -> number of non-H atoms."""
    rng = np.random.default_rng(seed)
    small = [i for i in eligible if heavy_atoms[i] <= SMALL_MAX_HEAVY]
    large = [i for i in eligible if heavy_atoms[i] == LARGE_HEAVY]
    needed = sum(LARGE_SIZES.values())
    if len(large) < needed:
        raise ValueError(f'need {needed} large molecules, found {len(large)}')

    sets = _partition(rng.permutation(np.asarray(small)).tolist(), SMALL_SHARES, 'small_test')
    large = rng.permutation(np.asarray(large)).tolist()
    start = 0
    for name, n in LARGE_SIZES.items():
        sets[name] = large[start:start + n]
        start += n
    return {name: sorted(ids) for name, ids in sets.items()}


def find_eligible(root):
    """Split the PyG dataset into molecules that pass RDKit sanitization and the rest."""
    from data.qm9 import load_qm9

    dataset = load_qm9(root)
    entries = {}
    for i in range(len(dataset)):
        data = dataset[i]
        entries[data.name] = (i, data.z.tolist())

    RDLogger.DisableLog('rdApp.*')
    sdf = os.path.join(root, 'raw', 'gdb9.sdf')
    eligible, excluded, heavy, seen = [], [], {}, set()
    for mol in Chem.SDMolSupplier(sdf, removeHs=False, sanitize=False):
        if mol is None or mol.GetProp('_Name') not in entries:
            continue
        name = mol.GetProp('_Name')
        index, numbers = entries[name]
        if [a.GetAtomicNum() for a in mol.GetAtoms()] != numbers:
            raise ValueError(f'{name}: atoms in gdb9.sdf do not match the PyG entry')
        seen.add(name)
        try:
            Chem.SanitizeMol(mol)
        except Chem.MolSanitizeException as error:
            excluded.append({'index': index, 'name': name, 'reason': str(error)})
            continue
        eligible.append(index)
        heavy[index] = sum(z > 1 for z in numbers)

    missing = set(entries) - seen
    if missing:
        raise ValueError(f'{len(missing)} dataset molecules not found in gdb9.sdf, '
                         f'e.g. {sorted(missing)[:5]}')
    return sorted(eligible), sorted(excluded, key=lambda e: e['index']), heavy, len(dataset)


def _write(path, content):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(content, f, separators=(',', ':'))
        f.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=os.path.join(PROJ_ROOT, 'qm9_data'))
    parser.add_argument('--force', action='store_true', help='overwrite existing split files')
    args = parser.parse_args()

    paths = {name: os.path.join(SPLIT_DIR, f'{name}.json')
             for name in ('eligibility', 'main', 'size')}
    existing = [p for p in paths.values() if os.path.exists(p)]
    if existing and not args.force:
        raise SystemExit(f'Split files already exist ({existing[0]}). Use --force to replace them.')

    eligible, excluded, heavy, total = find_eligible(args.root)
    main_sets = make_main_split(eligible)
    size_sets = make_size_split(eligible, heavy)

    os.makedirs(SPLIT_DIR, exist_ok=True)
    _write(paths['eligibility'], {'total': total, 'eligible': eligible, 'excluded': excluded})
    _write(paths['main'], {'seed': SEED, 'sets': main_sets})
    _write(paths['size'], {'seed': SEED, 'sets': size_sets})

    print(f'total {total} | eligible {len(eligible)} | excluded {len(excluded)}')
    for label, sets in (('main', main_sets), ('size', size_sets)):
        print(label, {name: len(ids) for name, ids in sets.items()})


if __name__ == '__main__':
    main()
