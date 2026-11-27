"""Node features and the four edge streams of one molecule (see implementation_plan.md, 3.6-3.7).

`featurize` expects a sanitized RDKit molecule with explicit hydrogens and a 3D
conformer. All edges are stored in both directions.
"""
# torch must be imported before numpy and rdkit, or its DLLs fail to load on Windows.
import torch  # noqa: I001
from rdkit import Chem
from rdkit.Chem import AllChem, rdchem

ELEMENT_SYMBOLS = ['H', 'C', 'N', 'O', 'F']
ELECTRONEGATIVITY = {'H': 2.20, 'C': 2.55, 'N': 3.04, 'O': 3.44, 'F': 3.98}
HYBRIDIZATIONS = [rdchem.HybridizationType.SP,
                  rdchem.HybridizationType.SP2,
                  rdchem.HybridizationType.SP3]
BOND_TYPES = [rdchem.BondType.SINGLE, rdchem.BondType.DOUBLE,
              rdchem.BondType.TRIPLE, rdchem.BondType.AROMATIC]

NODE_FEATURES = ([f'element_{s}' for s in ELEMENT_SYMBOLS]
                 + ['hyb_sp', 'hyb_sp2', 'hyb_sp3', 'hyb_other',
                    'aromatic', 'num_h', 'formal_charge', 'in_ring', 'degree', 'valence',
                    'mass', 'mmff_charge', 'electronegativity', 'h_donor', 'h_acceptor'])
BOND_NAMES = ['single', 'double', 'triple', 'aromatic']
COV_FEATURES = BOND_NAMES + ['in_ring', 'conjugated', 'stereo_none', 'stereo_e', 'stereo_z']
CONJ_FEATURES = BOND_NAMES + ['in_ring']

GEOMETRY_CUTOFF = 5.0        # angstrom
COULOMB_CONSTANT = 332.0716  # kcal angstrom / (mol e^2)
ELE_BUFFER = 0.05            # MMFF94 buffered Coulomb term, angstrom
ELE_14_SCALE = 0.75          # MMFF94 scales 1-4 electrostatics; van der Waals is unscaled
ACCEPTOR_NUMBERS = {7, 8, 9}
DONOR_NUMBERS = {7, 8}


def conjugated_bonds(mol):
    """Indices of conjugated bonds: RDKit's flag with the cumulene correction.

    A double bond whose only flagged neighbours are double bonds (that is, cumulated
    with it, so their pi systems are perpendicular) is not treated as conjugated.
    """
    flagged = {b.GetIdx() for b in mol.GetBonds() if b.GetIsConjugated()}
    result = set()
    for index in flagged:
        bond = mol.GetBondWithIdx(index)
        if bond.GetBondType() == rdchem.BondType.DOUBLE:
            neighbours = [other for atom in (bond.GetBeginAtom(), bond.GetEndAtom())
                          for other in atom.GetBonds()
                          if other.GetIdx() != index and other.GetIdx() in flagged]
            if neighbours and all(o.GetBondType() == rdchem.BondType.DOUBLE for o in neighbours):
                continue
        result.add(index)
    return result


def _node_features(mol, charges):
    rows = []
    for atom in mol.GetAtoms():
        symbol, number = atom.GetSymbol(), atom.GetAtomicNum()
        element = [float(symbol == s) for s in ELEMENT_SYMBOLS]
        if sum(element) != 1:
            raise ValueError(f'unsupported element {symbol}')
        hyb = [float(atom.GetHybridization() == h) for h in HYBRIDIZATIONS]
        hyb.append(float(sum(hyb) == 0))
        # QM9 hydrogens are explicit atoms, so they have to be counted as neighbours.
        num_h = atom.GetTotalNumHs(includeNeighbors=True)
        rows.append(element + hyb + [
            float(atom.GetIsAromatic()),
            num_h / 4.0,
            float(atom.GetFormalCharge()),
            float(atom.IsInRing()),
            atom.GetDegree() / 4.0,
            atom.GetTotalValence() / 4.0,
            atom.GetMass() / 20.0,
            charges[atom.GetIdx()],
            ELECTRONEGATIVITY[symbol] / 4.0,
            float(number in DONOR_NUMBERS and num_h > 0),
            float(number in ACCEPTOR_NUMBERS),
        ])
    return torch.tensor(rows, dtype=torch.float)


def _edges(pairs, features, width):
    """List of (i, j) and feature rows -> edge_index [2, E], edge_attr [E, width]."""
    edge_index = torch.tensor(pairs, dtype=torch.long).reshape(-1, 2).t().contiguous()
    edge_attr = torch.tensor(features, dtype=torch.float).reshape(len(pairs), width)
    return edge_index, edge_attr


def _bond_edges(mol):
    conjugated = conjugated_bonds(mol)
    cov_pairs, cov_feats, conj_pairs, conj_feats = [], [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        order = [float(bond.GetBondType() == t) for t in BOND_TYPES]
        if sum(order) != 1:
            raise ValueError(f'unsupported bond type {bond.GetBondType()}')
        in_ring = float(bond.IsInRing())
        is_conj = bond.GetIdx() in conjugated
        stereo = bond.GetStereo()
        is_e, is_z = stereo == rdchem.BondStereo.STEREOE, stereo == rdchem.BondStereo.STEREOZ
        feat = order + [in_ring, float(is_conj),
                        float(not (is_e or is_z)), float(is_e), float(is_z)]
        for pair in ((i, j), (j, i)):
            cov_pairs.append(pair)
            cov_feats.append(feat)
            if is_conj:
                conj_pairs.append(pair)
                conj_feats.append(order + [in_ring])
    return (_edges(cov_pairs, cov_feats, len(COV_FEATURES)),
            _edges(conj_pairs, conj_feats, len(CONJ_FEATURES)))


def _noncovalent_edges(mol, mmff, charges, distances):
    """All pairs three or more bonds apart. Features: [elec, vdw, h_bond, is_14]."""
    topological = Chem.GetDistanceMatrix(mol)
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    polar_h = [a.GetAtomicNum() == 1
               and any(n.GetAtomicNum() in DONOR_NUMBERS for n in a.GetNeighbors())
               for a in mol.GetAtoms()]
    dist = distances.tolist()

    pairs, feats, lengths = [], [], []
    for i in range(len(numbers)):
        for j in range(i + 1, len(numbers)):
            if topological[i][j] < 3:
                continue
            r = dist[i][j]
            is_14 = topological[i][j] == 3
            elec = COULOMB_CONSTANT * charges[i] * charges[j] / (r + ELE_BUFFER)
            if is_14:
                elec *= ELE_14_SCALE
            # values 3 and 4 include MMFF94's donor-acceptor scaling
            _, _, r_star, epsilon = mmff.GetMMFFVdWParams(i, j)
            vdw = (epsilon * (1.07 * r_star / (r + 0.07 * r_star)) ** 7
                   * (1.12 * r_star ** 7 / (r ** 7 + 0.12 * r_star ** 7) - 2))
            h_bond = ((polar_h[i] and numbers[j] in ACCEPTOR_NUMBERS)
                      or (polar_h[j] and numbers[i] in ACCEPTOR_NUMBERS))
            feat = [elec, vdw, float(h_bond), float(is_14)]
            for pair in ((i, j), (j, i)):
                pairs.append(pair)
                feats.append(feat)
                lengths.append(r)
    edge_index, edge_attr = _edges(pairs, feats, 4)
    return edge_index, edge_attr, torch.tensor(lengths, dtype=torch.float)


def _geometry_edges(distances):
    """All ordered pairs closer than the cutoff, bonded or not."""
    close = (distances <= GEOMETRY_CUTOFF) & ~torch.eye(len(distances), dtype=torch.bool)
    edge_index = close.nonzero().t().contiguous()
    return edge_index, distances[edge_index[0], edge_index[1]].float()


def featurize(mol):
    """Sanitized molecule with explicit H and 3D coordinates -> dict of tensors."""
    mol = Chem.Mol(mol)
    Chem.AssignStereochemistryFrom3D(mol)
    # MMFF re-assigns aromaticity on the molecule it is given, so give it a copy.
    mmff = AllChem.MMFFGetMoleculeProperties(Chem.Mol(mol), mmffVariant='MMFF94')
    if mmff is None:
        raise ValueError('MMFF94 has no parameters for this molecule')
    charges = [mmff.GetMMFFPartialCharge(i) for i in range(mol.GetNumAtoms())]

    pos = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float64)
    distances = torch.cdist(pos, pos, compute_mode='donot_use_mm_for_euclid_dist')

    (cov_index, cov_attr), (conj_index, conj_attr) = _bond_edges(mol)
    ncov_index, ncov_attr, ncov_dist = _noncovalent_edges(mol, mmff, charges, distances)
    geom_index, geom_dist = _geometry_edges(distances)

    return {
        'x': _node_features(mol, charges),
        'edge_index': cov_index, 'edge_attr': cov_attr,
        'edge_index_conj': conj_index, 'edge_attr_conj': conj_attr,
        'edge_index_ncov': ncov_index, 'edge_attr_ncov': ncov_attr, 'dist_ncov': ncov_dist,
        'edge_index_geom': geom_index, 'dist_geom': geom_dist,
    }
