import contextlib
import csv
import io
import os
import sys
import tempfile
import unittest

import torch  # noqa: I001  (before rdkit)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.build_cache import pack
from data.features import featurize
from data.targets import PROP_NAMES, element_counts
from tests.test_features import embed
from training.config import load_config
from training.losses import gaussian_nll, nll_weight, training_loss
from training.train import learning_rate_factor, train

CONFIG_DIR = os.path.join(PROJ_ROOT, 'configs')
SMILES = ['C', 'O', 'N', 'CC#N', 'CC', 'CO', 'CN', 'CF', 'CCO', 'C=C', 'C#N', 'C=O', 'CCN', 'NO']
OVERRIDES = ['model.hidden_dim=16', 'model.num_layers=1', 'train.epochs=4',
             'train.batch_size=4', 'train.lr_warmup_epochs=1', 'train.mse_warmup_epochs=2',
             'data.train_set=train', 'data.val_set=val']


def tiny_data():
    generator = torch.Generator().manual_seed(1)
    molecules = []
    for smiles in SMILES:
        mol = embed(smiles)
        features = featurize(mol)
        features['y'] = torch.randn(12, generator=generator)
        features['counts'] = element_counts(
            torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()])).float()
        molecules.append(features)
    packed, offsets = pack(molecules)
    ids = list(range(len(SMILES)))
    cache = {'indices': torch.tensor(ids), 'data': packed, 'offsets': offsets,
             'position': {i: i for i in ids}}
    return cache, {'train': ids[:10], 'val': ids[10:]}


def config(*extra):
    return load_config(os.path.join(CONFIG_DIR, 'main.yaml'), OVERRIDES + list(extra))


class Config(unittest.TestCase):
    def test_run_files_inherit_from_base(self):
        base = load_config(os.path.join(CONFIG_DIR, 'base.yaml'))
        equal = load_config(os.path.join(CONFIG_DIR, 'gate_equal.yaml'))
        self.assertEqual(equal['model']['gate_mode'], 'equal')
        self.assertEqual(equal['train'], base['train'])
        size = load_config(os.path.join(CONFIG_DIR, 'size.yaml'))
        self.assertEqual((size['data']['split'], size['data']['train_set']),
                         ('size', 'small_train'))

    def test_numbers_are_numbers(self):
        for name in os.listdir(CONFIG_DIR):
            settings = load_config(os.path.join(CONFIG_DIR, name))['train']
            for key, value in settings.items():
                self.assertIsInstance(value, (int, float), f'{name}: {key}')

    def test_overrides_and_typos(self):
        path = os.path.join(CONFIG_DIR, 'main.yaml')
        self.assertEqual(load_config(path, ['train.epochs=7'])['train']['epochs'], 7)
        for bad in ('train.epoch=7', 'trian.epochs=7'):
            with self.assertRaises(KeyError):
                load_config(path, [bad])
        with self.assertRaises(ValueError):
            load_config(path, ['train.epochs'])


class Schedules(unittest.TestCase):
    def test_learning_rate(self):
        settings = {'epochs': 10, 'lr': 1e-3, 'lr_end': 1e-6, 'lr_warmup_epochs': 2,
                    'lr_start_factor': 0.1}
        factors = [learning_rate_factor(s, 5, settings) for s in range(50)]
        self.assertAlmostEqual(factors[0], 0.1)
        self.assertAlmostEqual(factors[10], 1.0)
        self.assertAlmostEqual(factors[-1], 1e-3)
        self.assertEqual(factors[:11], sorted(factors[:11]))
        self.assertEqual(factors[10:], sorted(factors[10:], reverse=True))

    def test_nll_ramp(self):
        self.assertEqual([nll_weight(e, 2, 0) for e in (2, 3)], [0.0, 1.0])
        self.assertEqual([nll_weight(e, 2, 3) for e in range(2, 8)],
                         [0.0, 0.25, 0.5, 0.75, 1.0, 1.0])
        mean, var, target = torch.randn(4, 12), torch.rand(4, 12) + 0.1, torch.randn(4, 12)
        halfway = training_loss(mean, var, target, 2, 1, 1)
        expected = 0.5 * ((mean - target) ** 2).mean() + 0.5 * gaussian_nll(mean, var, target).mean()
        self.assertTrue(torch.allclose(halfway, expected))


class Training(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache, cls.splits = tiny_data()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name

    def run_dir(self, name):
        return os.path.join(self.root, name)

    def train(self, name, settings=None, seed=0, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return train(settings or config(), seed, self.run_dir(name), cache=self.cache,
                         splits=self.splits, device=torch.device('cpu'), **kwargs)

    def load(self, name, file='last.pt'):
        return torch.load(os.path.join(self.run_dir(name), file), weights_only=False)

    def assert_same_weights(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]), key)

    def test_same_seed_same_run_different_seed_differs(self):
        self.train('a')
        self.train('b')
        self.train('c', seed=1)
        self.assert_same_weights(self.load('a')['model'], self.load('b')['model'])
        first = 'stream_cov.input_proj.weight'
        self.assertFalse(torch.equal(self.load('a')['model'][first],
                                     self.load('c')['model'][first]))

    def test_resumed_run_equals_uninterrupted_run(self):
        settings = config('model.dropout=0.2')  # dropout makes the random state matter
        full = self.train('full', settings)
        self.assertEqual(len(self.train('split', settings, stop_after=2)), 2)
        torch.manual_seed(999)  # a new session starts from another random state
        resumed = self.train('split', settings, resume=True)
        self.assertEqual([r['epoch'] for r in resumed], [1, 2, 3, 4])
        for key in ('lr', 'train_loss', 'val_mae_std', 'val_nll'):
            self.assertEqual([r[key] for r in full], [r[key] for r in resumed], key)
        a, b = self.load('full'), self.load('split')
        self.assert_same_weights(a['model'], b['model'])
        self.assertEqual(a['scheduler'], b['scheduler'])
        for index, moments in a['optimiser']['state'].items():
            for key, value in moments.items():
                self.assertTrue(torch.equal(value, b['optimiser']['state'][index][key]), key)
        self.assert_same_weights(self.load('full', 'best.pt')['model'],
                                 self.load('split', 'best.pt')['model'])

    def test_best_checkpoint_has_the_lowest_validation_mae(self):
        history = self.train('a')
        best = self.load('a', 'best.pt')
        lowest = min(history, key=lambda row: row['val_mae_std'])
        self.assertEqual((best['epoch'], best['best_mae']),
                         (lowest['epoch'], lowest['val_mae_std']))
        self.assertEqual(set(best['transform']), {'refs', 'mean', 'std'})
        self.assertEqual(set(best['scaler']), {'mean', 'std'})

    def test_resume_rewrites_a_missing_best_checkpoint(self):
        self.train('a', stop_after=1)
        os.remove(os.path.join(self.run_dir('a'), 'best.pt'))
        self.train('a', resume=True, stop_after=2)
        self.assertTrue(os.path.exists(os.path.join(self.run_dir('a'), 'best.pt')))

    def test_log_has_one_row_per_epoch_with_every_property(self):
        self.train('a', stop_after=2)
        self.train('a', resume=True)
        with open(os.path.join(self.run_dir('a'), 'log.csv'), newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r['epoch'] for r in rows], ['1', '2', '3', '4'])
        for name in PROP_NAMES:
            self.assertIn(f'mae_{name}', rows[0])
            self.assertIn(f'nll_{name}', rows[0])

    def test_existing_run_is_protected(self):
        self.train('a', stop_after=1)
        before = self.load('a')['model']
        with self.assertRaises(FileExistsError):
            self.train('a', seed=1)
        self.assert_same_weights(before, self.load('a')['model'])
        notes = os.path.join(self.run_dir('a'), 'notes.txt')
        open(notes, 'w').close()
        self.assertEqual(len(self.train('a', seed=1, overwrite=True, stop_after=1)), 1)
        self.assertEqual(self.load('a')['seed'], 1)
        self.assertTrue(os.path.exists(notes))

    def test_resume_refuses_mistakes(self):
        with self.assertRaises(FileNotFoundError):
            self.train('missing', resume=True)
        self.train('a', stop_after=1)
        with self.assertRaises(ValueError):
            self.train('a', seed=1, resume=True)
        with self.assertRaises(ValueError):
            changed = config()
            changed['train']['lr'] *= 2
            self.train('a', changed, resume=True)
        with self.assertRaises(ValueError):
            self.train('a', resume=True, overwrite=True)


if __name__ == '__main__':
    unittest.main()
