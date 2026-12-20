"""Daylight-style canonical SMILES, used to break score ties."""

import sys

from rdkit import Chem

from .score import aromatic_atoms

BOND = {Chem.BondType.SINGLE: "", Chem.BondType.DOUBLE: "=", Chem.BondType.TRIPLE: "#", Chem.BondType.AROMATIC: ""}
ORGANIC = {5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}
VALENCE = {5: (3,), 6: (4,), 7: (3, 5), 8: (2,), 9: (1,), 15: (3, 5), 16: (2, 4, 6), 17: (1,), 35: (1,), 53: (1,)}


def canonical_smiles(mol):
    """Stereo-free canonical SMILES with ring aromaticity, Daylight-style atom ranks and branch order."""
    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    mol = _ring_aromatic(mol)
    return _write(mol, _ranks(mol))


def _ring_aromatic(mol):
    """Kekulé form with only the aromatic rings marked aromatic."""
    arom = aromatic_atoms(mol)
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if set(r) <= arom]
    Chem.Kekulize(mol, clearAromaticFlags=True)
    for a in mol.GetAtoms():
        a.SetIsAromatic(a.GetIdx() in arom)
    for b in mol.GetBonds():
        if any({b.GetBeginAtomIdx(), b.GetEndAtomIdx()} <= r for r in rings):
            b.SetIsAromatic(True)
            b.SetBondType(Chem.BondType.AROMATIC)
    return mol


def _invariant(atom):
    # Aromatic oxygen counts its bonds as single
    bonds = sum(1.0 if b.GetIsAromatic() and atom.GetAtomicNum() == 8 else 1.5 if b.GetIsAromatic()
                else b.GetBondTypeAsDouble() for b in atom.GetBonds())
    q = atom.GetFormalCharge()
    return (atom.GetDegree(), bonds, atom.GetAtomicNum(), abs(q), q, atom.GetTotalNumHs(),
            int(atom.IsInRing()), int(atom.GetIsAromatic()), -atom.GetIsotope())


def _ranks(mol):
    """CANON-like ranks: invariants refined by neighbour ranks, ties broken by doubling."""
    n = mol.GetNumAtoms()
    nbrs = [[x.GetIdx() for x in mol.GetAtomWithIdx(i).GetNeighbors()] for i in range(n)]

    def rerank(keys):
        pos = {k: i + 1 for i, k in enumerate(sorted(set(keys)))}
        return [pos[k] for k in keys]

    def refine(ranks):
        while True:
            new = rerank([(ranks[i], tuple(sorted(ranks[j] for j in nbrs[i]))) for i in range(n)])
            if len(set(new)) == len(set(ranks)):
                return new
            ranks = new

    ranks = refine(rerank([_invariant(mol.GetAtomWithIdx(i)) for i in range(n)]))
    while len(set(ranks)) < n:
        ranks = [2 * r for r in ranks]
        tied = min(r for r in ranks if ranks.count(r) > 1)
        ranks[ranks.index(tied)] -= 1
        ranks = refine(rerank(ranks))
    return ranks


def _atom_text(atom):
    z, arom = atom.GetAtomicNum(), atom.GetIsAromatic()
    text = atom.GetSymbol().lower() if arom else atom.GetSymbol()
    hs, q, iso = atom.GetTotalNumHs(), atom.GetFormalCharge(), atom.GetIsotope()
    if z in ORGANIC and not q and not iso:
        heavy = sum(b.GetValenceContrib(atom) for b in atom.GetBonds())
        if arom:
            if not (z == 7 and hs):
                return text
        elif hs == min((v for v in VALENCE[z] if v >= heavy), default=-1) - heavy:
            return text
    inner = (str(iso) if iso else "") + text + ("H" if hs == 1 else f"H{hs}" if hs else "")
    if q:
        inner += ("+" if q > 0 else "-") + (str(abs(q)) if abs(q) > 1 else "")
    return f"[{inner}]"


def _write(mol, ranks):
    """Depth-first from the lowest ranked atom; double and triple bonds branch first, then lowest rank."""
    n = mol.GetNumAtoms()
    visited, parts, digit = [False] * n, [], [0]
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4 * n + 100))

    def key(a, j):
        b = mol.GetBondBetweenAtoms(a, j)
        order = 0 if b.GetIsAromatic() else int(b.GetBondTypeAsDouble())
        return -order if order > 1 else 0, ranks[j]

    for start in sorted(range(n), key=lambda i: ranks[i]):
        if visited[start]:
            continue
        order, tree, closures = [], {}, []

        def visit(a, parent):
            visited[a] = True
            order.append(a)
            tree[a] = []
            for j in sorted((x.GetIdx() for x in mol.GetAtomWithIdx(a).GetNeighbors() if x.GetIdx() != parent),
                            key=lambda j: key(a, j)):
                if visited[j]:
                    if not any({a, j} == set(c) for c in closures):
                        closures.append((j, a))
                else:
                    tree[a].append(j)
                    visit(j, a)

        visit(start, -1)
        pos = {a: i for i, a in enumerate(order)}
        opens = {}
        for x, y in closures:
            o, c = (x, y) if pos[x] < pos[y] else (y, x)
            opens.setdefault(o, []).append(c)
        labels = {}

        def ring(o, c, d):
            return BOND[mol.GetBondBetweenAtoms(o, c).GetBondType()] + (str(d) if d < 10 else f"%{d}")

        def text(a):
            s = _atom_text(mol.GetAtomWithIdx(a))
            for c in sorted(opens.get(a, []), key=lambda j: pos[j]):
                digit[0] += 1
                labels[(a, c)] = digit[0]
                s += ring(a, c, digit[0])
            for (o, c), d in sorted(labels.items(), key=lambda x: x[1]):
                if c == a:
                    s += ring(o, c, d)
            kids = tree[a]
            for k, j in enumerate(kids):
                sub = BOND[mol.GetBondBetweenAtoms(a, j).GetBondType()] + text(j)
                s += f"({sub})" if k < len(kids) - 1 else sub
            return s

        parts.append(text(start))
    return ".".join(parts)
