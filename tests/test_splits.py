import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.make_splits import SPLIT_DIR, make_main_split, make_size_split


def load(name):
    with open(os.path.join(SPLIT_DIR, f'{name}.json'), encoding='utf-8') as f:
        return json.load(f)


class SplitFunctions(unittest.TestCase):
    eligible = list(range(0, 60000, 2))
    heavy = {i: (9 if i % 10 else 8) for i in eligible}

    def test_same_seed_gives_same_split(self):
        self.assertEqual(make_main_split(self.eligible), make_main_split(self.eligible))

    def test_other_seed_gives_other_split(self):
        self.assertNotEqual(make_main_split(self.eligible, seed=1),
                            make_main_split(self.eligible, seed=2))

    def test_size_split_fails_without_enough_large_molecules(self):
        with self.assertRaises(ValueError):
            make_size_split(self.eligible[:100], self.heavy)


class CommittedSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = load('eligibility')
        cls.eligible = set(cls.info['eligible'])
        cls.main = load('main')['sets']
        cls.size = load('size')['sets']

    def test_eligibility_counts(self):
        excluded = {e['index'] for e in self.info['excluded']}
        self.assertEqual(len(self.eligible), 128972)
        self.assertEqual(len(excluded), 1819)
        self.assertFalse(self.eligible & excluded)
        self.assertEqual(len(self.eligible | excluded), self.info['total'])

    def test_main_sizes(self):
        self.assertEqual({k: len(v) for k, v in self.main.items()},
                         {'train': 54168, 'val': 7738, 'cal': 3869, 'test': 11608})

    def test_size_sizes(self):
        self.assertEqual({k: len(v) for k, v in self.size.items()},
                         {'small_train': 15057, 'small_val': 2151, 'small_cal': 1076,
                          'small_test': 3226, 'large_test': 12000, 'large_finetune': 1000,
                          'large_finetune_val': 500, 'large_recal': 1000})

    def test_sets_are_disjoint_and_eligible(self):
        for sets in (self.main, self.size):
            combined = [i for ids in sets.values() for i in ids]
            self.assertEqual(len(combined), len(set(combined)))
            self.assertTrue(set(combined) <= self.eligible)

    def test_size_rule(self):
        from torch_geometric.datasets import QM9
        root = os.path.join(os.path.dirname(SPLIT_DIR), 'qm9_data')
        if not os.path.isdir(root):
            self.skipTest('qm9_data not present')
        dataset = QM9(root=root)
        for name, ids in self.size.items():
            heavy = [int((dataset[i].z > 1).sum()) for i in ids]
            if name.startswith('small'):
                self.assertLessEqual(max(heavy), 8, name)
            else:
                self.assertEqual(set(heavy), {9}, name)

    def test_committed_files_match_the_code(self):
        self.assertEqual(make_main_split(self.info['eligible']), self.main)


if __name__ == '__main__':
    unittest.main()
