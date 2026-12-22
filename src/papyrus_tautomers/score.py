"""Tautomer score from aromaticity and functional group features."""

from rdkit import Chem

from .enumerate import aromatic_atoms as _aromatic_atoms

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
WEIGHTS = {"aromatic_atom": 2, "aromatic_5": -0.1, "amide": 2, "thioamide": 1, "keto": 1, "imine": 1,
           "imide_OO": 6, "imide_OS": 8, "imide_SS": 10, "conjugated": 0.5, "enol": -1, "enamine": -1,
           "exocyclic": -0.5, "fused_single": -0.5}
IMIDE = Chem.MolFromSmarts("[O,S]=C-[NX3]-C=[O,S]")
CONJUGATED = Chem.MolFromSmarts("[C;!H2]=C-C=[C,N,O,S]")


def score(mol):
    return sum(WEIGHTS[k] * v for k, v in features(mol).items())


def features(mol):
    """Counts of the scored features of a sanitized molecule."""
    f = dict.fromkeys(WEIGHTS, 0)
    arom = aromatic_atoms(mol)
    f["aromatic_atom"] = len(arom)
    f["aromatic_5"] = sum(1 for r in mol.GetRingInfo().AtomRings() if len(r) == 5 and set(r) <= arom)
    # Ring fusion bonds left single between aromatic atoms
    info = mol.GetRingInfo()
    rings = [set(r) for r in info.AtomRings() if set(r) <= arom]
    # Rings RDKit leaves aliphatic, such as bridged furans, count as aromatic bonds
    missed = {b for r, bonds in zip(info.AtomRings(), info.BondRings()) if set(r) <= arom
              and not any(mol.GetBondWithIdx(b).GetIsAromatic() for b in bonds) for b in bonds}
    f["fused_single"] = sum(1 for b in mol.GetBonds()
                            if b.IsInRing() and not b.GetIsAromatic() and b.GetIdx() not in missed
                            and any({b.GetBeginAtomIdx(), b.GetEndAtomIdx()} <= r for r in rings))
    mol = Chem.Mol(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    for a in mol.GetAtoms():
        if a.GetAtomicNum() != 6 or len(_doubles(a)) != 1:
            continue
        x = _doubles(a)[0].GetOtherAtom(a)
        el = x.GetAtomicNum()
        if el not in (7, 8, 16) or {a.GetIdx(), x.GetIdx()} <= arom:
            continue
        others = [n for n in a.GetNeighbors() if n.GetIdx() != x.GetIdx()]
        nitrogens = sum(n.GetAtomicNum() == 7 for n in others)
        if el == 8 and not _is_acid(a):
            f["amide"] += nitrogens
        elif el == 16 and nitrogens:
            f["thioamide"] += 1
        # N-acyl imines get no imine bonus
        if el == 7 and any(n.GetIdx() != a.GetIdx() and n.GetAtomicNum() == 6 and len(_doubles(n)) == 1
                           and _doubles(n)[0].GetOtherAtom(n).GetAtomicNum() == 8 for n in x.GetNeighbors()):
            continue
        if el != 16 and any(n.GetAtomicNum() == 6 and n.GetTotalNumHs() and not _doubles(n) and n.GetIdx() not in arom
                            for n in others):
            f["keto" if el == 8 else "imine"] += 1
    for m in mol.GetSubstructMatches(IMIDE):
        if not _is_acid(mol.GetAtomWithIdx(m[1])) and not _is_acid(mol.GetAtomWithIdx(m[3])):
            f["imide_" + "".join(sorted(mol.GetAtomWithIdx(i).GetSymbol() for i in (m[0], m[4])))] += 1
    enamines = set()
    for b in mol.GetBonds():
        c1, c2 = b.GetBeginAtom(), b.GetEndAtom()
        if (b.GetBondType() != DOUBLE or c1.GetAtomicNum() != 6 or c2.GetAtomicNum() != 6
                or {c1.GetIdx(), c2.GetIdx()} <= arom):
            continue
        side = [n for c in (c1, c2) for n in c.GetNeighbors() if n.GetIdx() not in (c1.GetIdx(), c2.GetIdx())]
        f["enol"] += sum(1 for n in side if n.GetAtomicNum() == 8 and n.GetTotalNumHs())
        enamines.update(n.GetIdx() for n in side if n.GetAtomicNum() == 7 and n.GetTotalNumHs()
                        and not _doubles(n) and not _is_amide_n(n))
    f["enamine"] = len(enamines)
    # Once per atom whose double bond is conjugated with a C=C
    f["conjugated"] = len({m[2] for m in mol.GetSubstructMatches(CONJUGATED, uniquify=False)
                           if not {m[0], m[1]} <= arom and not {m[2], m[3]} <= arom})
    f["exocyclic"] = sum(1 for b in mol.GetBonds() if b.GetBondType() == DOUBLE and not b.IsInRing()
                         and b.GetBeginAtom().IsInRing() != b.GetEndAtom().IsInRing())
    return f


def aromatic_atoms(mol):
    """Aromatic atoms of a sanitized molecule."""
    kek = Chem.Mol(mol)
    Chem.Kekulize(kek, clearAromaticFlags=True)
    return _aromatic_atoms(kek)


def _doubles(atom):
    return [b for b in atom.GetBonds() if b.GetBondType() == DOUBLE]


def _is_acid(c):
    return any(n.GetAtomicNum() == 8 and n.GetTotalNumHs() and not _doubles(n) for n in c.GetNeighbors())


def _is_amide_n(n):
    return any(m.GetAtomicNum() == 6 and any(b.GetOtherAtom(m).GetAtomicNum() == 8 for b in _doubles(m))
               for m in n.GetNeighbors())
