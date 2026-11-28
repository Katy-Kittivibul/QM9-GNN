"""Draw atom attributions on the molecule the model was given.

The molecule comes from gdb9.sdf, the same entry the features were built from, and is
checked atom by atom and bond by bond against the cached graph before it is drawn.
"""
import io
import os

import torch  # noqa: I001  (before rdkit)
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from data.features import ELEMENT_SYMBOLS

PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSITIVE = (0.93, 0.27, 0.28)  # red: raises the prediction relative to the baseline
NEGATIVE = (0.15, 0.49, 0.88)  # blue: lowers it


def load_molecules(ids, root=os.path.join(PROJ_ROOT, 'qm9_data')):
    """{dataset index: sanitized molecule with explicit H} in the cache's atom order."""
    from torch_geometric.datasets import QM9

    dataset = QM9(root=root)
    names = {dataset[i].name: i for i in ids}
    RDLogger.DisableLog('rdApp.*')
    supplier = Chem.SDMolSupplier(os.path.join(root, 'raw', 'gdb9.sdf'), removeHs=False,
                                  sanitize=False)
    found = {}
    for mol in supplier:
        if mol is not None and mol.GetProp('_Name') in names:
            Chem.SanitizeMol(mol)
            found[names[mol.GetProp('_Name')]] = mol
            if len(found) == len(names):
                break
    missing = set(ids) - set(found)
    if missing:
        raise RuntimeError(f'molecules not found in gdb9.sdf: {sorted(missing)}')
    return found


def check_same_molecule(mol, graph):
    """Raise unless elements and bonds match the model's input graph."""
    symbols = [ELEMENT_SYMBOLS[k] for k in
               graph.x[:, :len(ELEMENT_SYMBOLS)].argmax(dim=1).tolist()]
    if [a.GetSymbol() for a in mol.GetAtoms()] != symbols:
        raise ValueError('atoms differ from the model input')
    bonds = {(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()}
    bonds |= {(j, i) for i, j in bonds}
    if bonds != set(map(tuple, graph.edge_index.t().tolist())):
        raise ValueError('bonds differ from the model input')


def draw_molecule(mol, values, size=(420, 360)):
    """PNG bytes: each atom shaded by its value, scaled to the molecule's largest."""
    drawing = Chem.Mol(mol)
    rdDepictor.Compute2DCoords(drawing)  # a flat layout; atom order is unchanged
    scale = float(values.abs().max()) or 1.0
    colours = {}
    for i, value in enumerate(values.tolist()):
        strength = abs(value) / scale
        pole = POSITIVE if value >= 0 else NEGATIVE
        colours[i] = tuple(1.0 - strength * (1.0 - channel) for channel in pole)
    canvas = rdMolDraw2D.MolDraw2DCairo(*size)
    canvas.drawOptions().useBWAtomPalette()
    rdMolDraw2D.PrepareAndDrawMolecule(
        canvas, drawing, highlightAtoms=list(colours), highlightAtomColors=colours,
        highlightBonds=[])
    canvas.FinishDrawing()
    return canvas.GetDrawingText()


def draw_grid(ids, graphs, attributions, properties, path):
    """attributions: per molecule {property name: values [atoms]}."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    molecules = load_molecules(ids)
    figure, axes = plt.subplots(len(ids), len(properties), squeeze=False,
                                figsize=(3.4 * len(properties), 3.1 * len(ids)))
    for row, (index, graph, values) in enumerate(zip(ids, graphs, attributions)):
        mol = molecules[index]
        check_same_molecule(mol, graph)
        smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
        for column, name in enumerate(properties):
            axis = axes[row][column]
            axis.imshow(plt.imread(io.BytesIO(draw_molecule(mol, values[name]))))
            axis.axis('off')
            axis.set_title(f'{name}: largest |a| = {float(values[name].abs().max()):.2g}\n'
                           f'{smiles}', fontsize=8)
    figure.suptitle('Integrated Gradients per atom, mean of E0-E4 (red raises, blue '
                    'lowers the prediction; shade is relative within each panel)',
                    fontsize=10)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def as_values(scores, names, property_names):
    """[properties, atoms] -> {property name: [atoms]} for the chosen names."""
    return {name: torch.as_tensor(scores[property_names.index(name)]) for name in names}
