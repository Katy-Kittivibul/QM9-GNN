"""PyTorch Geometric's QM9, made to process the raw files as they are downloaded.

The QM9 loader of torch-geometric 2.7.0 asks the RDKit SDF reader for its length (through
its progress bar) before reading it. With RDKit 2026.03.1 the reader then returns None
for 41 entries of gdb9.sdf, and the loader stops with an AttributeError on the first.
The loader already skips the molecules listed in uncharacterized.txt, so during
processing it is given a copy of that list with those entries added. Downloaded files
are not changed, and nothing in the installed package needs editing.

One of the 41 is already listed, so the dataset has 130,791 molecules: 40 fewer than
the list alone would give. Reading the file without asking for its length returns all of
them, but this project's splits were made with the 130,791, so that is kept.
"""
import os

import torch  # noqa: I001  (before rdkit)
from rdkit import Chem, RDLogger
from torch_geometric.datasets import QM9

SKIP_FILE = 'skip_during_processing.txt'
HEADER_LINES, FOOTER_PARTS = 9, 2  # the loader reads lines[9:-2] of the list


def unreadable(sdf):
    """Positions in the SDF file of the entries the loader gets as None."""
    RDLogger.DisableLog('rdApp.*')
    supplier = Chem.SDMolSupplier(sdf, removeHs=False, sanitize=False)
    len(supplier)  # as the loader's progress bar does; it changes what is returned
    return [i for i, mol in enumerate(supplier) if mol is None]


def extended_skip_list(text, positions):
    """uncharacterized.txt with the molecules at `positions` (from 0) added to its list."""
    lines = text.split('\n')
    entries = lines[HEADER_LINES:-FOOTER_PARTS]
    entries += [f'{i + 1}' for i in positions]  # the list counts from 1
    return '\n'.join(lines[:HEADER_LINES] + entries + lines[-FOOTER_PARTS:])


class ReadableQM9(QM9):
    _skip_list = None

    @property
    def raw_paths(self):
        paths = list(super().raw_paths)
        if self._skip_list:
            paths[2] = self._skip_list
        return paths

    def process(self):
        sdf, _, listed = self.raw_paths
        with open(listed, encoding='utf-8') as f:
            text = extended_skip_list(f.read(), unreadable(sdf))
        path = os.path.join(self.processed_dir, SKIP_FILE)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        self._skip_list = path
        try:
            super().process()
        finally:
            self._skip_list = None


def load_qm9(root):
    """Downloads and processes QM9 on first use; afterwards only loads it."""
    assert torch  # imported first on purpose
    return ReadableQM9(root=root)
