import os
import sys
import unittest

import torch  # noqa: F401, I001  (before rdkit)

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ_ROOT)

from data.qm9 import extended_skip_list  # noqa: E402


class SkipList(unittest.TestCase):
    def test_the_loader_reads_old_and_added_entries(self):
        header = [f'header {k}' for k in range(9)]
        text = '\n'.join(header + ['  5  gdb_5', '  9  gdb_9', 'footer', ''])
        out = extended_skip_list(text, [0, 11])
        # the exact expression torch-geometric 2.7.0 applies to this file
        skipped = [int(x.split()[0]) - 1 for x in out.split('\n')[9:-2]]
        self.assertEqual(skipped, [4, 8, 0, 11])
        self.assertEqual(out.split('\n')[:9], header)

    def test_nothing_added_changes_nothing(self):
        text = '\n'.join(['h'] * 9 + ['3 x', 'footer', ''])
        self.assertEqual(extended_skip_list(text, []), text)


if __name__ == '__main__':
    unittest.main()
