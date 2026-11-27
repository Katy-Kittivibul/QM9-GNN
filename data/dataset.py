"""Read the feature cache and serve one split set as PyG graphs.

    cache = load_cache()
    train_ids = load_split('main')['train']
    scaler = EnergyTermScaler.fit(cache, train_ids)       # training set only
    loader = DataLoader(QM9Graphs(cache, train_ids, scaler), batch_size=64, shuffle=True)

`y` stays in physical units; training applies `data.targets.TargetTransform`.
"""
import json
import os

import torch
from torch_geometric.data import Data

from data.features import ELEMENT_SYMBOLS

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_PATH = os.path.join(PROJ_ROOT, 'data', 'cache', 'qm9_features.pt')
ENERGY_COLUMNS = [0, 1]  # electrostatic and van der Waals terms of edge_attr_ncov


def load_cache(path=CACHE_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found. Run: python data/build_cache.py')
    cache = torch.load(path)
    cache['position'] = {index: k for k, index in enumerate(cache['indices'].tolist())}
    return cache


def load_split(name):
    with open(os.path.join(PROJ_ROOT, 'splits', f'{name}.json'), encoding='utf-8') as f:
        return json.load(f)['sets']


def _slice(cache, key, position):
    start, end = cache['offsets'][key][position:position + 2].tolist()
    return slice(start, end)


def targets_and_counts(cache, ids):
    rows = torch.tensor([cache['position'][i] for i in ids])
    return cache['data']['y'][rows], cache['data']['counts'][rows]


def _compress(values):
    """Signed log: short-range energy terms are orders of magnitude above the rest."""
    return values.sign() * values.abs().log1p()


class EnergyTermScaler:
    """Signed log, then standardise with the training set's mean and spread."""

    def __init__(self, mean, std):
        self.mean, self.std = mean.float(), std.float()

    @classmethod
    def fit(cls, cache, train_ids):
        keep = torch.zeros(len(cache['indices']), dtype=torch.bool)
        keep[[cache['position'][i] for i in train_ids]] = True
        mask = keep.repeat_interleave(cache['offsets']['edge_index_ncov'].diff())
        values = _compress(cache['data']['edge_attr_ncov'][mask][:, ENERGY_COLUMNS].double())
        return cls(values.mean(0), values.std(0).clamp_min(1e-8))

    def __call__(self, edge_attr):
        out = edge_attr.clone()
        out[:, ENERGY_COLUMNS] = (_compress(edge_attr[:, ENERGY_COLUMNS]) - self.mean) / self.std
        return out

    def state_dict(self):
        return {'mean': self.mean, 'std': self.std}

    @classmethod
    def from_state_dict(cls, state):
        return cls(state['mean'], state['std'])


class QM9Graphs(torch.utils.data.Dataset):
    """One set of a split. Non-covalent edge features are
    [elec, vdw, h_bond, is_14, element of source (5), element of target (5)]."""

    def __init__(self, cache, ids, scaler):
        self.cache, self.scaler = cache, scaler
        self.ids = list(ids)
        self.positions = [cache['position'][i] for i in self.ids]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, item):
        cache, k = self.cache, self.positions[item]
        data = cache['data']
        x = data['x'][_slice(cache, 'node', k)]
        graph = Data(x=x, y=data['y'][k:k + 1], counts=data['counts'][k:k + 1],
                     mol_index=torch.tensor([self.ids[item]]))
        # PyG offsets every attribute whose name contains "index" when batching
        for key, attr in (('edge_index', 'edge_attr'), ('edge_index_conj', 'edge_attr_conj'),
                          ('edge_index_ncov', 'edge_attr_ncov'), ('edge_index_geom', None)):
            part = _slice(cache, key, k)
            graph[key] = data[key][:, part].long()
            if attr:
                graph[attr] = data[attr][part]
        graph.dist_ncov = data['dist_ncov'][_slice(cache, 'edge_index_ncov', k)]
        graph.dist_geom = data['dist_geom'][_slice(cache, 'edge_index_geom', k)]

        elements = x[:, :len(ELEMENT_SYMBOLS)]
        source, target = graph.edge_index_ncov
        graph.edge_attr_ncov = torch.cat(
            [self.scaler(graph.edge_attr_ncov), elements[source], elements[target]], dim=1)
        return graph
