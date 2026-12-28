"""Tautomer score from aromaticity and functional group features."""

from rdkit import Chem

from .aromaticity import aromatic_bonds, atoms_of, bonds_of, kekule, smallest_rings

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
# In summation order
WEIGHTS = {"arom_single_double": 2.0, "arom_single": 1.9, "amide": 2.0, "diamide": 10, "keto": 1, "enol": -1,
           "imine": 1, "enamine": -1, "thioamide": 1, "diene": 0.5, "exocyclic": -0.5, "arom_n6_single": -0.5}


def score(mol):
    """Score of a molecule, on its Kekulé form if it has aromatic flags."""
    total = 0.0
    for k, v in features(mol).items():
        total += WEIGHTS[k] * v
    return total


def features(mol):
    """Counts of the scored features, over explicit bonds only."""
    mol = kekule(mol)
    Chem.FastFindRings(mol)
    f = dict.fromkeys(WEIGHTS, 0)
    arom = set()
    for i in aromatic_bonds(mol):
        b = mol.GetBondWithIdx(i)
        arom |= {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}
    sizes = smallest_rings(mol)
    for atom in atoms_of(mol):
        i, z = atom.GetIdx(), atom.GetAtomicNum()
        types = [b.GetBondType() for b in atom.GetBonds()]
        if i in arom and SINGLE in types:
            f["arom_single_double" if DOUBLE in types else "arom_single"] += 1
        if z == 7:
            if i in arom and sizes.get(i, 0) > 5 and all(t == SINGLE for t in types):
                f["arom_n6_single"] += 1
            if sum(_carbonyl(n) for n in atom.GetNeighbors()) >= 2:
                f["diamide"] += 1
            elif is_amide_n(atom):
                f["amide"] += 1
            elif any(b.GetBondType() == DOUBLE and _plain_c(b.GetOtherAtom(atom), arom)
                     and _alpha_h(b.GetOtherAtom(atom)) for b in atom.GetBonds()):
                f["imine"] += 1
            elif all(t == SINGLE for t in types) and _h(atom) and any(
                    _plain_c(n, arom) and _has_cc(n) for n in atom.GetNeighbors()):
                f["enamine"] += 1
        elif z == 8:
            if _h(atom) == 1 and any(_plain_c(n, arom) and _has_cc(n) for n in atom.GetNeighbors()):
                f["enol"] += 1
            elif types == [DOUBLE] and atom.GetNeighbors()[0].GetAtomicNum() == 6 \
                    and _alpha_h(atom.GetNeighbors()[0]):
                f["keto"] += 1
        elif z == 16:
            c = atom.GetNeighbors()[0] if types == [DOUBLE] else None
            if c is not None and c.GetAtomicNum() == 6 and any(
                    b.GetBondType() == SINGLE and b.GetOtherAtom(c).GetAtomicNum() == 7 for b in c.GetBonds()):
                f["thioamide"] += 1
        if z == 6 and i not in arom and _diene(atom, arom):
            f["diene"] += 1
    f["exocyclic"] = sum(1 for b in bonds_of(mol) if b.GetBondType() == DOUBLE
                         and b.GetBeginAtom().IsInRing() != b.GetEndAtom().IsInRing())
    return f


def _h(atom):
    """Implicit H plus explicit natural H atoms."""
    return atom.GetTotalNumHs() + sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 1 and not n.GetIsotope())


def _primary(atom, z):
    """Terminal neighbours of element z, whatever the bond order."""
    return sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == z and (
        n.GetDegree() == 1 or n.GetDegree() - sum(m.GetAtomicNum() == 1 and not m.GetIsotope()
                                                  for m in n.GetNeighbors()) == 1))


def _double_to(atom, z):
    return any(b.GetBondType() == DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == z for b in atom.GetBonds())


def is_amide_n(atom):
    """N on a carbon with exactly one terminal O and a C=O."""
    return atom.GetAtomicNum() == 7 and any(
        n.GetAtomicNum() == 6 and _primary(n, 8) == 1 and _double_to(n, 8) for n in atom.GetNeighbors())


def _carbonyl(c):
    return c.GetAtomicNum() == 6 and (_primary(c, 8) == 1 or _primary(c, 16) == 1) and (
        _double_to(c, 8) or _double_to(c, 16))


def _plain_c(atom, arom):
    return atom.GetAtomicNum() == 6 and atom.GetIdx() not in arom


def _alpha_h(c):
    """A C neighbour with H and only single bonds."""
    return any(n.GetAtomicNum() == 6 and _h(n) and all(b.GetBondType() == SINGLE for b in n.GetBonds())
               for n in c.GetNeighbors())


def _has_cc(c):
    return any(b.GetBondType() == DOUBLE and b.GetOtherAtom(c).GetAtomicNum() == 6 for b in c.GetBonds())


def _diene(a, arom):
    """A in X=A-B=C-Y, with X, A, B and C non-aromatic and Y on an explicit single bond."""
    if not any(b.GetBondType() == DOUBLE and b.GetOtherAtomIdx(a.GetIdx()) not in arom for b in a.GetBonds()):
        return False
    for ab in a.GetBonds():
        b = ab.GetOtherAtom(a)
        if ab.GetBondType() != SINGLE or not _plain_c(b, arom):
            continue
        for bc in b.GetBonds():
            c = bc.GetOtherAtom(b)
            if bc.GetBondType() == DOUBLE and _plain_c(c, arom) and any(
                    x.GetBondType() == SINGLE for x in c.GetBonds()):
                return True
    return False
