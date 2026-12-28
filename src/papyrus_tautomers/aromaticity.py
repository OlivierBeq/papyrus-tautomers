"""Ring-based Hückel aromaticity on Kekulé bond orders."""

from collections import deque
from functools import lru_cache

from rdkit import Chem

SINGLE, DOUBLE, TRIPLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE
RANK = "_bond_rank"
KEKULE = "_kekule_order"  # bond order of the Kekulé form built for aromatic input
H_ATOMS = "_h_atoms"  # explicit H atoms an atom had before they were removed
ORDERS = {1: SINGLE, 2: DOUBLE, 3: TRIPLE}
LONE_PAIR_TYPES = {7, 8, 15, 16, 33, 34, 52, 83}
GROUPS = {1: 1, 3: 1, 11: 1, 19: 1, 37: 1, 55: 1, 4: 2, 12: 2, 20: 2, 38: 2, 56: 2, 5: 13, 13: 13, 31: 13, 49: 13,
          6: 14, 14: 14, 32: 14, 50: 14, 7: 15, 15: 15, 33: 15, 51: 15, 83: 15, 8: 16, 16: 16, 34: 16, 52: 16,
          9: 17, 17: 17, 35: 17, 53: 17, 85: 17}


def atoms_of(mol):
    """Atoms of a molecule, without the per-item checks of mol.GetAtoms()."""
    return list(map(mol.GetAtomWithIdx, range(mol.GetNumAtoms())))


def bonds_of(mol):
    """Bonds of a molecule, without the per-item checks of mol.GetBonds()."""
    return list(map(mol.GetBondWithIdx, range(mol.GetNumBonds())))


def kekule(mol):
    """Copy in its own Kekulé form if it has one stored, else RDKit's."""
    mol = Chem.Mol(mol)
    if any(b.GetIsAromatic() for b in bonds_of(mol)):
        if all(b.HasProp(KEKULE) for b in bonds_of(mol) if b.GetIsAromatic()):
            for b in bonds_of(mol):
                if b.GetIsAromatic():
                    b.SetBondType(ORDERS[b.GetIntProp(KEKULE)])
                    b.SetIsAromatic(False)
            for a in atoms_of(mol):
                a.SetIsAromatic(False)
        else:
            Chem.Kekulize(mol, clearAromaticFlags=True)
    return mol


def kekulize(mol):
    """Bond orders for the aromatic bonds of a parsed molecule, with the atoms that get an H.

    Returns ({bond index: order}, {atom index}, [bonds of fragments that failed]).
    """
    # The SMILES reader also takes a single bond between aromatic atoms as aromatic
    smiles = not mol.GetNumConformers()
    arom = [b.GetIdx() for b in bonds_of(mol) if b.GetIsAromatic() or smiles and b.GetBondType() == SINGLE
            and b.GetBeginAtom().GetIsAromatic() and b.GetEndAtom().GetIsAromatic()]
    if not arom:
        return {}, set(), []
    arom.sort(key=lambda i: _rank(mol.GetBondWithIdx(i)))
    orders, hydrogens, failed, left = {}, set(), [], set(arom)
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
            n = _odd_ring_n(mol, frag)
            if n is not None:
                hydrogens.add(n)
                result = _kekulize_fragment(mol, frag, hydrogens)
        if result is None:
            failed.extend(frag)
        else:
            orders.update(result)
    return orders, hydrogens, failed


def _odd_ring_n(mol, frag):
    """First N of degree 2 in the fragment whose smallest ring over the fragment's bonds is odd."""
    fragset = set(frag)
    atoms = sorted({a for b in frag for a in (mol.GetBondWithIdx(b).GetBeginAtomIdx(),
                                               mol.GetBondWithIdx(b).GetEndAtomIdx())})
    for i in atoms:
        atom = mol.GetAtomWithIdx(i)
        degree = atom.GetDegree() + (atom.GetIntProp(H_ATOMS) if atom.HasProp(H_ATOMS) else 0)
        if atom.GetAtomicNum() != 7 or degree != 2:
            continue
        first = min(atom.GetBonds(), key=_rank)
        if first.GetIdx() not in fragset:
            continue
        # Shortest way round from one end of the first bond to the other
        u, v = first.GetBeginAtomIdx(), first.GetEndAtomIdx()
        dist, queue = {u: 0}, deque([u])
        while queue and v not in dist:
            x = queue.popleft()
            for b in sorted(mol.GetAtomWithIdx(x).GetBonds(), key=_rank):
                y = b.GetOtherAtomIdx(x)
                if b.GetIdx() in fragset and b.GetIdx() != first.GetIdx() and y not in dist:
                    dist[y] = dist[x] + 1
                    queue.append(y)
        if v in dist and (dist[v] + 1) % 2:
            return i
    return None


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
    h = atom.GetNumExplicitHs() + added_h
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


def ring_bonds(mol, ranks=None, ends=None):
    """Ring set for aromaticity, as bond index lists in bond order.

    Bond ranks and (begin, end) atoms can be given when already known.
    """
    bonds = bonds_of(mol) if ranks is None or ends is None else ()
    if ranks is None:
        ranks = [_rank(b) for b in bonds]
    if ends is None:
        ends = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bonds]
    return rings_of(mol.GetNumAtoms(), ranks, ends)


def rings_of(n_atoms, ranks, ends):
    """ring_bonds for n atoms, given bond ranks and (begin, end) atoms."""
    order = sorted(range(len(ranks)), key=ranks.__getitem__)
    rings = _ring_set(n_atoms, tuple(ends[b] for b in order))
    return [[order[i] for i in sorted(r)] for r in rings]


@lru_cache(maxsize=4096)
def _ring_set(n_atoms, ends):
    """ring_bonds over bonds 0..n-1 given in bond order."""
    lists = [[] for _ in range(n_atoms)]
    for i, (u, v) in enumerate(ends):
        lists[u].append(i)
        lists[v].append(i)
    ring_set, n_frags = _ring_bonds(n_atoms, ends, lists)
    expected = len(ends) - n_atoms + n_frags
    rings = []

    def existing(ring):
        return any(r <= ring for r in rings)

    uncovered = set(ring_set)
    for b in sorted(ring_set):
        if len(rings) >= expected:
            break
        if b in uncovered:
            ring = _smallest_ring(b, ring_set, ends, lists)
            if ring:
                rings.append(ring)
                uncovered -= ring
    while len(rings) < expected:
        best = None
        for b in sorted(ring_set):
            ring = _smallest_ring(b, ring_set, ends, lists)
            if ring and existing(ring):
                ring = _smallest_ring(b, ring_set - (ring - {b}), ends, lists)
                if not ring or existing(ring):
                    continue
            if ring and (best is None or len(ring) < len(best)):
                best = ring
        if best is None:
            break
        rings.append(best)
    assemblies = _assemblies(ring_set, ends, lists)
    if len(rings) < 2 or len(rings) <= len(assemblies) or len(assemblies) >= 100:
        return tuple(rings)
    for assembly in assemblies:
        counted = []
        for ring in rings:
            if ring & assembly:
                counted.append(ring)
            if ring >= assembly:
                break
        if len(counted) < 2:
            continue
        max_size = max(len(r) for r in counted)
        single = {b for b in assembly if sum(b in r for r in counted) == 1}
        if len(counted) == 2 and len(assembly - single) <= 1:
            continue
        start = len(single)
        for b in sorted(single):
            if b not in single:
                continue
            ring = _smallest_ring(b, single, ends, lists)
            if not ring or len(ring) < 3:
                continue
            if len(ring) <= max_size and not existing(ring):
                rings.append(ring)
                single -= ring
            if not single or len(ring) == start:
                break
    return tuple(rings)


def _ring_bonds(n_atoms, ends, lists):
    """Bonds on a cycle, and the number of fragments, isolated atoms included."""
    seen_atoms, seen_bonds, ring, frags = set(), set(), set(), 0
    for start in range(len(ends)):
        if start in seen_bonds:
            continue
        frags += 1
        order, depth = _bfs(start, None, ends, lists)
        visited = set()
        for b in order:
            seen_bonds.add(b)
            u, v = ends[b]
            if u in seen_atoms and v in seen_atoms:
                trace = _trace(b, visited, depth, ends, lists, None)
                ring |= trace or {b}
            seen_atoms.update((u, v))
            visited.add(b)
    frags += n_atoms - len(seen_atoms)
    return frozenset(ring), frags


def _bfs(start, allowed, ends, lists):
    """Breadth-first bond order from start: each bond queues its first atom's bonds, then its second's."""
    depth, order, queue = {start: 1}, [], deque([start])
    while queue:
        b = queue.popleft()
        order.append(b)
        for a in ends[b]:
            for nb in lists[a]:
                if nb not in depth and (allowed is None or nb in allowed):
                    depth[nb] = depth[b] + 1
                    queue.append(nb)
    return order, depth


def _trace(closure, visited, depth, ends, lists, allowed):
    """The ring a closure bond makes, walking both ends back along the shallowest visited bonds."""
    ring = {closure}
    x, y = ends[closure]

    def joined(p, q):
        return next((b for b in lists[p] if b in visited and q in ends[b] and b not in ring), None)

    def step(p):
        best = None
        for b in lists[p]:
            if b in visited and b not in ring and (best is None or depth[b] <= depth[best]):
                best = b
        if best is None:
            return None
        ring.add(best)
        u, v = ends[best]
        return v if u == p else u

    for _ in range(len(ends)):
        if x == y:
            return ring
        b = joined(x, y)
        if b is not None:
            ring.add(b)
            return ring
        x = step(x)
        if x is None:
            return None
        if x == y:
            return ring
        b = joined(x, y)
        if b is not None:
            ring.add(b)
            return ring
        y = step(y)
        if y is None:
            return None
    return None


def _smallest_ring(bond, allowed, ends, lists):
    """Smallest ring through bond over the allowed bonds, the first closure winning ties."""
    if bond not in allowed:
        return None
    order, depth = _bfs(bond, allowed, ends, lists)
    seen, visited, best, best_depth = set(), set(), None, None
    for b in order:
        if best is not None and depth[b] > best_depth:
            break
        u, v = ends[b]
        if u in seen and v in seen:
            ring = _trace(b, visited, depth, ends, lists, allowed)
            if ring and bond in ring and (best is None or len(ring) < len(best)):
                best, best_depth = frozenset(ring), depth[b]
        seen.update((u, v))
        visited.add(b)
    return best


def _assemblies(ring_set, ends, lists):
    """Ring bonds joined through shared atoms, from the lowest bond."""
    out, left = [], set(ring_set)
    for start in sorted(ring_set):
        if start not in left:
            continue
        left.discard(start)
        group, queue = {start}, deque([start])
        while queue:
            b = queue.popleft()
            for a in ends[b]:
                for nb in lists[a]:
                    if nb in left:
                        left.discard(nb)
                        group.add(nb)
                        queue.append(nb)
        out.append(frozenset(group))
    return out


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
            return any(b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in sorted(atom.GetBonds(), key=_rank)[:3]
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
                nxt = next((b for b in sorted(atom.GetBonds(), key=_rank) if b.GetIdx() != idx and b.GetIdx() in ring),
                           None)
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
    for ring in ring_bonds(mol):
        atoms = {a for b in ring for a in (mol.GetBondWithIdx(b).GetBeginAtomIdx(),
                                           mol.GetBondWithIdx(b).GetEndAtomIdx())}
        for a in atoms:
            sizes[a] = min(sizes.get(a, 99), len(ring))
    return sizes
