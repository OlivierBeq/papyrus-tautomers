"""Ring-based Hückel aromaticity on Kekulé bond orders."""

from rdkit import Chem

SINGLE, DOUBLE, TRIPLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE
RANK = "_bond_rank"
KEKULE = "_kekule_order"  # bond order of the Kekulé form built for aromatic input
ORDERS = {1: SINGLE, 2: DOUBLE, 3: TRIPLE}
LONE_PAIR_TYPES = {7, 8, 15, 16, 33, 34, 52, 83}
GROUPS = {1: 1, 3: 1, 11: 1, 19: 1, 37: 1, 55: 1, 4: 2, 12: 2, 20: 2, 38: 2, 56: 2, 5: 13, 13: 13, 31: 13, 49: 13,
          6: 14, 14: 14, 32: 14, 50: 14, 7: 15, 15: 15, 33: 15, 51: 15, 83: 15, 8: 16, 16: 16, 34: 16, 52: 16,
          9: 17, 17: 17, 35: 17, 53: 17, 85: 17}


def kekule(mol):
    """Copy in its own Kekulé form if it has one stored, else RDKit's."""
    mol = Chem.Mol(mol)
    if any(b.GetIsAromatic() for b in mol.GetBonds()):
        if all(b.HasProp(KEKULE) for b in mol.GetBonds() if b.GetIsAromatic()):
            for b in mol.GetBonds():
                if b.GetIsAromatic():
                    b.SetBondType(ORDERS[b.GetIntProp(KEKULE)])
                    b.SetIsAromatic(False)
            for a in mol.GetAtoms():
                a.SetIsAromatic(False)
        else:
            Chem.Kekulize(mol, clearAromaticFlags=True)
    return mol


def kekulize(mol):
    """Bond orders for the aromatic bonds of a parsed molecule, with the atoms that get an H.

    Returns ({bond index: order}, {atom index}) or None if a fragment cannot be kekulized.
    """
    arom = [b.GetIdx() for b in mol.GetBonds() if b.GetIsAromatic()]
    if not arom:
        return {}, set()
    arom.sort(key=lambda i: _rank(mol.GetBondWithIdx(i)))
    sizes = {}
    for ring in Chem.GetSymmSSSR(Chem.Mol(mol)):
        for a in ring:
            sizes[a] = min(sizes.get(a, 99), len(ring))
    orders, hydrogens, left = {}, set(), set(arom)
    while left:
        # Fragments of aromatic bonds, breadth first from the lowest bond
        start = next(b for b in arom if b in left)
        frag, queue = [], [start]
        left.discard(start)
        while queue:
            b = queue.pop(0)
            frag.append(b)
            bond = mol.GetBondWithIdx(b)
            for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
                for nb in atom.GetBonds():
                    if nb.GetIdx() in left:
                        left.discard(nb.GetIdx())
                        queue.append(nb.GetIdx())
        frag.sort(key=lambda i: _rank(mol.GetBondWithIdx(i)))
        result = _kekulize_fragment(mol, frag, hydrogens)
        if result is None:
            n = next((a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 7 and a.GetDegree() == 2
                      and sizes.get(a.GetIdx(), 0) % 2), None)
            if n is None:
                return None
            hydrogens.add(n)
            result = _kekulize_fragment(mol, frag, hydrogens)
            if result is None:
                return None
        orders.update(result)
    return orders, hydrogens


def _kekulize_fragment(mol, frag, hydrogens):
    fixed = {}
    # Nitro groups written aromatic: the lower bond double
    for atom in {mol.GetBondWithIdx(b).GetBeginAtomIdx() for b in frag} | {mol.GetBondWithIdx(b).GetEndAtomIdx()
                                                                          for b in frag}:
        oxo = [b for b in frag if atom in (mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx())
               and mol.GetBondWithIdx(b).GetOtherAtom(mol.GetAtomWithIdx(atom)).GetAtomicNum() == 8
               and mol.GetBondWithIdx(b).GetOtherAtom(mol.GetAtomWithIdx(atom)).GetDegree() == 1]
        if len(oxo) == 2 and not any(b in fixed for b in oxo):
            fixed[oxo[0]], fixed[oxo[1]] = 2, 1
    bonds = [b for b in frag if b not in fixed]
    if len(bonds) > 100:
        bonds = _breadth_first(mol, bonds)
    fragset = set(frag)
    limits = {}
    for b in frag:
        bond = mol.GetBondWithIdx(b)
        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
            if atom.GetIdx() not in limits:
                limits[atom.GetIdx()] = _limits(atom, fragset, atom.GetIdx() in hydrogens)
    singles = dict.fromkeys(limits, 0)
    doubles = dict.fromkeys(limits, 0)
    for b, order in fixed.items():
        bond = mol.GetBondWithIdx(b)
        for a in (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()):
            (doubles if order == 2 else singles)[a] += 1
    ends = [(mol.GetBondWithIdx(b).GetBeginAtomIdx(), mol.GetBondWithIdx(b).GetEndAtomIdx()) for b in bonds]
    choice = [0] * len(bonds)
    i, calls = 0, 0
    # Depth-first: each bond double first, then single
    while 0 <= i < len(bonds):
        calls += 1
        if calls > 10 ** 8:
            return None
        u, v = ends[i]
        if choice[i]:
            (doubles if choice[i] == 2 else singles)[u] -= 1
            (doubles if choice[i] == 2 else singles)[v] -= 1
        nxt = None
        for order in ((2, 1) if choice[i] == 0 else (1,) if choice[i] == 2 else ()):
            count, cap = (doubles, 1) if order == 2 else (singles, 0)
            if count[u] < limits[u][cap] and count[v] < limits[v][cap]:
                nxt = order
                break
        if nxt is None:
            choice[i] = 0
            i -= 1
            continue
        choice[i] = nxt
        (doubles if nxt == 2 else singles)[u] += 1
        (doubles if nxt == 2 else singles)[v] += 1
        i += 1
    if i < 0:
        return None
    fixed.update(zip(bonds, choice))
    return fixed


def _breadth_first(mol, bonds):
    left, out = set(bonds), []
    for start in bonds:
        if start not in left:
            continue
        left.discard(start)
        queue = [start]
        while queue:
            b = queue.pop(0)
            out.append(b)
            bond = mol.GetBondWithIdx(b)
            for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
                for nb in atom.GetBonds():
                    if nb.GetIdx() in left:
                        left.discard(nb.GetIdx())
                        queue.append(nb.GetIdx())
    return out


def _limits(atom, frag, added_h):
    """Most single and double aromatic bonds the atom may take."""
    a = sum(b.GetIdx() in frag for b in atom.GetBonds())
    others = [b.GetBondType() for b in atom.GetBonds() if b.GetIdx() not in frag]
    h = 1 if added_h else atom.GetNumExplicitHs()
    s = others.count(SINGLE) + (h if h > 0 else 0)
    d, t = others.count(DOUBLE), others.count(TRIPLE)
    deg = atom.GetDegree()
    t_iso = iso_type(atom)
    z, q = (t_iso, 0) if t_iso is not None else (atom.GetAtomicNum(), atom.GetFormalCharge())
    if t > 0:
        return 1, 0
    if a == 1:
        return (1, 0) if d else (0, 1)
    if a >= 4:
        return (3, 1) if z == 15 and deg == 4 and a == 4 and q == 0 else (a, 0)
    if z > 104:
        return a, 0
    if z in (0, 6, 14, 32, 104):
        if q == -2:
            return a, 0
        if q == 0:
            return (a - 1, 1) if d != 1 and s < 2 else (a, 0)
        return (1, a - 1) if a != 3 and s != 1 else (a, 0)
    if z == 5:
        if deg == 2 and a == 2:
            return (2, 0) if s == 1 else (1, 1)
        if deg == 3 and q == -1:
            return (1, 1) if a == 2 else (2, 1) if a == 3 else (a, 0)
        return a, 0
    if z == 7:
        if q == 1:
            return (a, 0) if s > 1 or d > 0 else (a - 1, 1)
        if q == 0:
            return (a, 0) if d != 1 and (a == 3 or s > 0) else (a - 1, 1)
        return a, 0
    if z == 8:
        return (a - 1, 1) if q == 1 and s == 0 else (a, 0)
    if z in (15, 33, 51, 83):
        if deg == 2 and a == 2:
            return (2, 0) if s == 1 else (1, 1)
        if deg == 4:
            if a == 2:
                return (2, 0) if s == 1 and d == 1 else (1, 1)
            return (2, 1) if a == 3 and s == 1 else (a, 0)
        return (1, 1) if a == 2 and s in (2, 3) else (a, 0)
    if z in (16, 34, 52):
        if q == 1:
            return (2, 0) if s == 1 and a == 2 else (a - 1, 1)
        return (a - 1, 1) if s + a == 3 else (a, 0)
    return a, 0


def iso_type(atom):
    """The element an atom is judged as: Z minus its charge, or None."""
    z, q = atom.GetAtomicNum(), atom.GetFormalCharge()
    if not q:
        return z if z in GROUPS else None
    if abs(q) >= 8:
        return None
    if z in (35, 53) and q == -1 and sum(b.GetBondType() == SINGLE for b in atom.GetBonds()) == 2:
        return z - 1
    return z - q if z - q in GROUPS and z in GROUPS else None


def sbo(atom):
    return sum({SINGLE: 1, DOUBLE: 2, TRIPLE: 3}.get(b.GetBondType(), 1) for b in atom.GetBonds())


def _rank(bond):
    return bond.GetIntProp(RANK) if bond.HasProp(RANK) else bond.GetIdx()


def ring_bonds(mol):
    """Smallest rings as bond index lists, in ring order."""
    out = []
    for atoms in Chem.GetSSSR(Chem.Mol(mol)):
        atoms = list(atoms)
        ring = set(atoms)
        bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in ring and b.GetEndAtomIdx() in ring
                 and _on_cycle(atoms, b)]
        out.append(sorted(bonds, key=lambda i: _rank(mol.GetBondWithIdx(i))))
    # Each ring bond not yet covered, in bond order, brings in its smallest ring
    ordered, covered = [], set()
    for b in sorted((b for r in out for b in r), key=lambda i: _rank(mol.GetBondWithIdx(i))):
        if b in covered:
            continue
        ring = min((r for r in out if b in r and r not in ordered), key=len, default=None)
        if ring is not None:
            ordered.append(ring)
            covered.update(ring)
    return ordered + [r for r in out if r not in ordered]


def _on_cycle(atoms, bond):
    i, j = atoms.index(bond.GetBeginAtomIdx()), atoms.index(bond.GetEndAtomIdx())
    return abs(i - j) in (1, len(atoms) - 1)


def _valid(atom):
    t = iso_type(atom)
    if t is None or t in (1, 9, 17, 35, 53, 85):
        return False
    deg, s = atom.GetDegree(), sbo(atom)
    doubles = [b for b in atom.GetBonds() if b.GetBondType() == DOUBLE]
    if t in (5, 13, 31):
        return deg < 4 and s < 4
    if t == 6:
        return deg < 4 and len(doubles) <= 1 and s < 5
    if t == 7:
        if deg >= 3 and len(doubles) == 1:
            return False
        if deg == 3 and len(doubles) == 2:
            return any(b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in list(atom.GetBonds())[:3]
                       if b.GetBondType() == DOUBLE) or s < 5
        return s < 5
    if t == 8:
        return deg == 2 and not doubles and s < 5
    if t in (15, 83):
        h = atom.GetTotalNumHs()
        if deg == 2 and (len(doubles) == 1 and h == 1 or not doubles and h == 0):
            return False
        if deg == 3 and len(doubles) == 1:
            return False
        if deg == 4 and len(doubles) == 1:
            return True
        return s < 5
    if t in (16, 34, 52):
        return not (deg == 2 and len(doubles) in (1, 2))
    return s < 5


def _pi_electrons(atom, aromatic):
    if atom.GetDegree() >= 4 and atom.GetAtomicNum() != 15:
        return 0
    for b in atom.GetBonds():
        if b.GetBondType() in (DOUBLE, TRIPLE) and b.IsInRing() or b.GetIdx() in aromatic:
            return 1
    if iso_type(atom) in LONE_PAIR_TYPES and 4 - sbo(atom) - atom.GetTotalNumHs() > 0:
        return 2
    return 0


def _lone_pairs(atom):
    if atom.GetAtomicNum() not in (7, 8, 15, 16):
        return 0
    return max(0, 4 - sbo(atom) - atom.GetTotalNumHs() - atom.GetFormalCharge())


def _is_pi(bond, aromatic):
    if bond.GetBondType() in (DOUBLE, TRIPLE) or bond.GetIdx() in aromatic:
        return True
    for h, other in ((bond.GetBeginAtom(), bond.GetEndAtom()), (bond.GetEndAtom(), bond.GetBeginAtom())):
        if h.GetAtomicNum() in (7, 8, 15, 16):
            return (_lone_pairs(h) >= 1 and _pi_electrons(h, aromatic) == 0 and any(
                b.GetBondType() == DOUBLE and b.GetOtherAtom(other).GetAtomicNum() in (7, 8, 15, 16)
                and not b.GetOtherAtom(other).IsInRing() for b in other.GetBonds()))
    return False


def _test(mol, bonds, aromatic):
    """True if aromatic, False if not yet, None if the ring has no pi electrons."""
    ring = set(bonds)
    seen = set()
    n, p, lone, radicals, empty, total = len(bonds), 0, 0, 0, 0, 0
    for idx in bonds:
        bond = mol.GetBondWithIdx(idx)
        pi = _is_pi(bond, aromatic)
        p += pi
        for first, atom in ((True, bond.GetBeginAtom()), (False, bond.GetEndAtom())):
            if atom.GetIdx() in seen:
                continue
            seen.add(atom.GetIdx())
            if not _valid(atom):
                return None
            if pi:
                e = 1
            elif bond.GetBeginAtom().GetNumRadicalElectrons() == 1 if not first else atom.GetNumRadicalElectrons() == 1:
                # The second atom reads the first atom's radical state
                e = 1
                radicals += 1
            else:
                e = _pi_electrons(atom, aromatic)
            if e == 0 and first and atom.GetAtomicNum() > 9:
                nxt = next((b for b in atom.GetBonds() if b.GetIdx() != idx and b.GetIdx() in ring), None)
                if nxt is not None and _is_pi(nxt, aromatic):
                    e = 1
            if e == 0:
                if atom.GetFormalCharge() > 0 and atom.GetDegree() < 4 and iso_type(atom) in (5, 13, 31):
                    empty += 1
                else:
                    return None
            lone += e >= 2
            total += e
    if total == 0:
        return None
    return total % 4 == 2 and (n - radicals - empty) // 2 <= p + lone // 2


def aromatic_bonds(mol):
    """Aromatic bonds of a Kekulé molecule."""
    mol = Chem.Mol(mol)
    Chem.FastFindRings(mol)
    rings = ring_bonds(mol)
    aromatic = set()
    candidate = [True] * len(rings)
    done = [False] * len(rings)
    while True:
        added = True
        while added:
            added = False
            for i, ring in enumerate(rings):
                if not candidate[i] or done[i]:
                    continue
                res = _test(mol, ring, aromatic)
                if res is None:
                    candidate[i] = False
                elif res:
                    done[i] = added = True
                    aromatic.update(ring)
        # Fused pairs, tested on their envelope
        marked = set()
        for i in range(len(rings)):
            for j in range(i + 1, len(rings)):
                if not (candidate[i] and candidate[j]) or done[i] or done[j] or {i, j} <= marked:
                    continue
                shared = set(rings[i]) & set(rings[j])
                if not shared:
                    continue
                env = sorted((set(rings[i]) | set(rings[j])) - shared, key=lambda b: _rank(mol.GetBondWithIdx(b)))
                if _test(mol, env, aromatic):
                    marked |= {i, j}
        if not marked:
            return aromatic
        for i in marked:
            done[i] = True
            aromatic.update(rings[i])


def aromatic_atoms(mol):
    """Atoms on any aromatic bond."""
    atoms = set()
    for idx in aromatic_bonds(mol):
        b = mol.GetBondWithIdx(idx)
        atoms |= {b.GetBeginAtomIdx(), b.GetEndAtomIdx()}
    return atoms


def smallest_rings(mol):
    """Size of each ring atom's smallest ring."""
    sizes = {}
    for ring in Chem.GetSSSR(Chem.Mol(mol)):
        for a in ring:
            sizes[a] = min(sizes.get(a, 99), len(ring))
    return sizes
