"""Compiled tautomer score: ring aromaticity and score features on bond order and H count arrays."""

from collections import namedtuple

import numpy as np
from numba import njit
from rdkit import Chem

from .aromaticity import GROUPS, atoms_of, bonds_of, ring_bonds, rings_of

# What all tautomers of a molecule share: atom and bond rows, bonds of each atom, and rings then fused ring pair
# envelopes ("units"), in bond rank order. Kernels take the arrays one by one, as numba is slow to pass
# tuples, and arrays to functions it does not inline.
Topology = namedtuple("Topology", "atoms bonds nbr n_rings unit_start unit_bonds unit_atom_start unit_atoms pairs")
Z, Q, RAD, DEG, IN_RING, RING_SIZE, ISO, PRIM_O, PRIM_S, START = range(10)
A0, A1, BOND_RING, NOPS_END = range(4)  # NOPS_END: the first end that is N, O, P or S, else -1

# Scratch rows of the kernel, allocated once per molecule
Work = namedtuple("Work", "atoms bonds units f")
(SBO, ND, N1, IT, AROM_INC, CHANGED, SEEN, DBL_O, DBL_S, DBL_C, SINGLE_N, EXO, RING_MULTIPLE, VALID, AROM_ATOM,
 SINGLE_ONLY, PLAIN_C, CARBONYL, AMIDE_C, SAT_CH, C_OK, ALPHA_H, B_OK, DBL_PLAIN, PI0, PI_AROM) = range(26)
# An atom has PI_AROM pi electrons once on an aromatic bond, else PI0; a bond is pi if PI_STATIC, aromatic, or if its
# atom PI_X (-1 for none) has none
AROM, MARK, PI_STATIC, PI_X = range(4)
CANDIDATE, DONE, TESTED, MARKED = range(4)

ISO_NONE = -1
PLAIN_BONDS = {Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE}
WEIGHTS = np.array([2.0, 1.9, 2.0, 10, 1, -1, 1, -1, 1, 0.5, -0.5, -0.5])


def topology(mol):
    """Arrays of a prepared molecule for the score kernel."""
    bonds, atoms_ = bonds_of(mol), atoms_of(mol)
    rank = [b.GetIntProp("_bond_rank") if b.HasProp("_bond_rank") else b.GetIdx() for b in bonds]
    ends = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bonds]
    start, nbr = [0], []
    for atom in atoms_:
        nbr.extend(sorted((b.GetIdx() for b in atom.GetBonds()), key=rank.__getitem__))
        start.append(len(nbr))
    rings = ring_bonds(mol, rank, ends)
    sizes = {}
    for r in rings:
        for a in {a for b in r for a in ends[b]}:
            sizes[a] = min(sizes.get(a, 99), len(r))
    Chem.FastFindRings(mol)
    info = mol.GetRingInfo()
    n = len(atoms_)
    zs = [a.GetAtomicNum() for a in atoms_]
    deg = [start[i + 1] - start[i] for i in range(n)]
    # Terminal O and S neighbours of each atom
    prim = np.zeros((2, n), np.int64)
    for u, v in ends:
        for x, y in ((u, v), (v, u)):
            if deg[y] == 1 and zs[y] in (8, 16):
                prim[int(zs[y] == 16), x] += 1
    atoms = np.zeros((10, n + 1), np.int64)
    for i, a in enumerate(atoms_):
        z, q = zs[i], a.GetFormalCharge()
        atoms[:PRIM_O, i] = (z, q, a.GetNumRadicalElectrons(), deg[i], info.NumAtomRings(i) > 0, sizes.get(i, 0),
                             _iso(z, q))
    atoms[PRIM_O:START, :n] = prim
    atoms[START] = start
    nops = {7, 8, 15, 16}
    end = [u if zs[u] in nops else v if zs[v] in nops else -1 for u, v in ends]
    bonds = np.array([[e[0] for e in ends], [e[1] for e in ends], [info.NumBondRings(i) > 0 for i in range(len(ends))],
                      end], np.int64).reshape(4, len(ends))
    return _units(atoms, bonds, np.array(nbr, np.int64), rings, rank, ends)


def topology_arrays(arr):
    """topology from the arrays of the compiled path."""
    n = arr.atoms.shape[1]
    rank, ends = arr.rank.tolist(), list(zip(arr.a0.tolist(), arr.a1.tolist()))
    rings = rings_of(n, rank, ends)
    atoms, bonds, nbr = _rows(arr.atoms, arr.a0, arr.a1, arr.rank, _IN_GROUPS)
    for r in rings:
        size = len(r)
        for a in {a for b in r for a in ends[b]}:
            if not atoms[RING_SIZE, a] or atoms[RING_SIZE, a] > size:
                atoms[RING_SIZE, a] = size
    return _units(atoms, bonds, nbr, rings, rank, ends)


def _units(atoms, bonds, nbr, rings, rank, ends):
    pairs, envs = [], []
    sets = [set(r) for r in rings]
    for i in range(len(rings)):
        for j in range(i + 1, len(rings)):
            if sets[i] & sets[j]:
                pairs.append((i, j))
                # Equal ranks in bond index order, as Python iterates a set of small ints
                envs.append(sorted(sets[i] ^ sets[j], key=lambda b: (rank[b], b)))
    units = list(rings) + envs
    unit_atoms = [sorted({a for b in u for a in ends[b]}) for u in units]
    offsets = lambda lists: np.cumsum([0] + [len(x) for x in lists]).astype(np.int64)  # noqa: E731
    flat = lambda lists: np.array([x for y in lists for x in y], np.int64)  # noqa: E731
    return Topology(atoms, bonds, nbr, len(rings), offsets(units), flat(units), offsets(unit_atoms), flat(unit_atoms),
                    np.array(pairs, np.int64).reshape(len(pairs), 2))


_IN_GROUPS = np.zeros(256, np.bool_)
_IN_GROUPS[list(GROUPS)] = True


@njit(cache=True)
def _rows(at, a0, a1, rank, in_groups):
    """Atom and bond rows of topology but ring sizes, and the bonds of each atom by rank, from atom rows Z Q H RAD."""
    n, m = at.shape[1], a0.shape[0]
    start = np.zeros(n + 1, np.int64)
    for b in range(m):
        start[a0[b] + 1] += 1
        start[a1[b] + 1] += 1
    for a in range(n):
        start[a + 1] += start[a]
    fill = start[:n].copy()
    nbr = np.empty(2 * m, np.int64)
    for b in range(m):
        for u in (a0[b], a1[b]):
            j = fill[u]
            # By rank, ties in bond order
            while j > start[u] and rank[nbr[j - 1]] > rank[b]:
                nbr[j] = nbr[j - 1]
                j -= 1
            nbr[j] = b
            fill[u] += 1
    # Bonds on a cycle: all but bridges
    ring = np.ones(m, np.bool_)
    disc, low = np.full(n, -1, np.int64), np.zeros(n, np.int64)
    via, pos, stack = np.full(n, -1, np.int64), np.zeros(n, np.int64), np.empty(n, np.int64)
    clock = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        disc[root] = low[root] = clock
        clock += 1
        stack[0], top, pos[root] = root, 1, start[root]
        while top:
            a = stack[top - 1]
            if pos[a] < start[a + 1]:
                b = nbr[pos[a]]
                pos[a] += 1
                if b == via[a]:
                    continue
                y = a1[b] if a0[b] == a else a0[b]
                if disc[y] < 0:
                    disc[y] = low[y] = clock
                    clock += 1
                    via[y], pos[y] = b, start[y]
                    stack[top] = y
                    top += 1
                elif disc[y] < low[a]:
                    low[a] = disc[y]
            else:
                top -= 1
                if top:
                    p = stack[top - 1]
                    if low[a] < low[p]:
                        low[p] = low[a]
                    if low[a] > disc[p]:
                        ring[via[a]] = False
    atoms = np.zeros((10, n + 1), np.int64)
    bonds = np.zeros((4, m), np.int64)
    for a in range(n):
        z, q = at[0, a], at[1, a]
        atoms[Z, a], atoms[Q, a], atoms[RAD, a], atoms[DEG, a] = z, q, at[3, a], start[a + 1] - start[a]
        if q == 0:
            atoms[ISO, a] = z if in_groups[z] else ISO_NONE
        elif abs(q) >= 8 or z - q < 0 or not in_groups[z - q] or not in_groups[z]:
            atoms[ISO, a] = ISO_NONE
        else:
            atoms[ISO, a] = z - q
    atoms[START] = start
    for b in range(m):
        u, v = a0[b], a1[b]
        bonds[A0, b], bonds[A1, b], bonds[BOND_RING, b] = u, v, ring[b]
        if ring[b]:
            atoms[IN_RING, u] = atoms[IN_RING, v] = 1
        zu, zv = at[0, u], at[0, v]
        bonds[NOPS_END, b] = u if zu == 7 or zu == 8 or zu == 15 or zu == 16 else \
            v if zv == 7 or zv == 8 or zv == 15 or zv == 16 else -1
        # Terminal O and S neighbours of each atom
        for x, y in ((u, v), (v, u)):
            if atoms[DEG, y] == 1:
                if at[0, y] == 8:
                    atoms[PRIM_O, x] += 1
                elif at[0, y] == 16:
                    atoms[PRIM_S, x] += 1
    return atoms, bonds, nbr


def _iso(z, q):
    """Isoelectronic element type, but for Br and I anions with two single bonds."""
    if not q:
        return z if z in GROUPS else ISO_NONE
    if abs(q) >= 8:
        return ISO_NONE
    return z - q if z - q in GROUPS and z in GROUPS else ISO_NONE


def work(t):
    """Scratch arrays for the score kernel on topology t."""
    return Work(np.zeros((26, t.atoms.shape[1]), np.int64), np.zeros((4, t.bonds.shape[1]), np.int64),
                np.zeros((4, len(t.unit_start) - 1), np.int64), np.zeros(12, np.int64))


@njit(cache=True)
def score(t, w, orders, h):
    """Tautomer score of the bond orders and H counts, as score.score gives it."""
    return score_arrays(t.atoms, t.bonds, t.nbr, t.n_rings, t.unit_start, t.unit_bonds, t.unit_atom_start,
                        t.unit_atoms, t.pairs, w.atoms, w.bonds, w.units, w.f, orders, h)


@njit(cache=True)
def _nops(z):
    return z == 7 or z == 8 or z == 15 or z == 16


@njit(cache=True)
def _lone_type(k):
    return k == 7 or k == 8 or k == 15 or k == 16 or k == 33 or k == 34 or k == 52 or k == 83


@njit(cache=True)
def _valid(k, s, d, deg, h, dbl_o):
    """Whether an atom of element type k, bond order sum s, d double bonds and h H can be in an aromatic ring."""
    if k == ISO_NONE or k == 1 or k == 9 or k == 17 or k == 35 or k == 53 or k == 85:
        return False
    if k == 5 or k == 13 or k == 31:
        return deg < 4 and s < 4
    if k == 6:
        return deg < 4 and d <= 1 and s < 5
    if k == 7:
        if deg >= 3 and d == 1:
            return False
        if deg == 3 and d == 2 and dbl_o:
            return True
        return s < 5
    if k == 8:
        return deg == 2 and not d and s < 5
    if k == 15 or k == 83:
        if deg == 2 and (d == 1 and h == 1 or not d and h == 0):
            return False
        if deg == 3 and d == 1:
            return False
        if deg == 4 and d == 1:
            return True
        return s < 5
    if k == 16 or k == 34 or k == 52:
        return not (deg == 2 and (d == 1 or d == 2))
    return s < 5


def aromatic_atoms(t, orders, h):
    """Atoms on any aromatic bond, for the bond orders and H counts."""
    w = work(t)
    arom = _aromatic_bonds(t.atoms, t.bonds, t.nbr, t.n_rings, t.unit_start, t.unit_bonds, t.unit_atom_start,
                           t.unit_atoms, t.pairs, w.atoms, w.bonds, w.units, orders, h)
    return set(t.bonds[A0, arom].tolist()) | set(t.bonds[A1, arom].tolist())


@njit(cache=True)
def _aromatic_bonds(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, orders, h):
    _terms(at, bt, nbr, wa, wb, orders, h)
    _aromatic(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, orders, h)
    return wb[AROM] > 0


@njit(cache=True)
def score_arrays(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, f, orders, h):
    score_counts(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, f, orders, h)
    return total(f)


@njit(cache=True)
def total(f):
    """Score of the feature counts."""
    out = 0.0
    for k in range(12):
        out += WEIGHTS[k] * f[k]
    return out


@njit(cache=True)
def groups(at, bt, nbr, n_rings, uas, ua, zone_bonds, zone_off, site_atom, site_off):
    """Group of each zone; zones join where their reach (two bonds, and ring systems they touch) overlaps."""
    n, nz = at.shape[1] - 1, zone_off.shape[0] - 1
    # Ring systems: rings joined by shared atoms
    system = np.arange(n_rings)
    first = np.full(n, -1, np.int64)
    for r in range(n_rings):
        for i in range(uas[r], uas[r + 1]):
            a = ua[i]
            if first[a] < 0:
                first[a] = r
            else:
                x, y = _root(system, r), _root(system, first[a])
                system[max(x, y)] = min(x, y)
    parent = np.arange(nz)
    owner = np.full(n, -1, np.int64)
    dist = np.full(n, -1, np.int64)
    queue = np.empty(n, np.int64)
    touched = np.zeros(n_rings, np.bool_)
    for k in range(nz):
        dist[:] = -1
        touched[:] = False
        tail = 0
        for i in range(zone_off[k], zone_off[k + 1]):
            for a in (bt[A0, zone_bonds[i]], bt[A1, zone_bonds[i]]):
                if dist[a] < 0:
                    dist[a] = 0
                    queue[tail] = a
                    tail += 1
        for i in range(site_off[k], site_off[k + 1]):
            a = site_atom[i]
            if dist[a] < 0:
                dist[a] = 0
                queue[tail] = a
                tail += 1
        for i in range(tail):
            if first[queue[i]] >= 0:
                touched[_root(system, first[queue[i]])] = True
        for r in range(n_rings):
            if touched[_root(system, r)]:
                for i in range(uas[r], uas[r + 1]):
                    a = ua[i]
                    if dist[a] < 0:
                        dist[a] = 0
                        queue[tail] = a
                        tail += 1
        head = 0
        while head < tail:
            a = queue[head]
            head += 1
            if dist[a] == 2:
                continue
            for j in range(at[START, a], at[START, a + 1]):
                b = nbr[j]
                y = bt[A1, b] if bt[A0, b] == a else bt[A0, b]
                if dist[y] < 0:
                    dist[y] = dist[a] + 1
                    queue[tail] = y
                    tail += 1
        for i in range(tail):
            a = queue[i]
            if owner[a] < 0:
                owner[a] = k
            else:
                x, y = _root(parent, owner[a]), _root(parent, k)
                parent[max(x, y)] = min(x, y)
    out = np.empty(nz, np.int64)
    label = np.full(nz, -1, np.int64)
    g = 0
    for k in range(nz):
        x = _root(parent, k)
        if label[x] < 0:
            label[x] = g
            g += 1
        out[k] = label[x]
    return out


@njit(cache=True)
def _root(parent, x):
    while parent[x] != x:
        x = parent[x]
    return x


@njit(cache=True)
def score_counts(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, f, orders, h):
    """Score feature counts into f."""
    n, m = at.shape[1] - 1, bt.shape[1]
    _terms(at, bt, nbr, wa, wb, orders, h)
    _aromatic(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, orders, h)
    for b in range(m):
        if wb[AROM, b]:
            wa[AROM_ATOM, bt[A0, b]] = wa[AROM_ATOM, bt[A1, b]] = 1
    for a in range(n):
        c = at[Z, a] == 6
        wa[SINGLE_ONLY, a] = wa[N1, a] == at[START, a + 1] - at[START, a]
        wa[PLAIN_C, a] = c and not wa[AROM_ATOM, a]
        wa[CARBONYL, a] = c and (at[PRIM_O, a] == 1 or at[PRIM_S, a] == 1) and (wa[DBL_O, a] or wa[DBL_S, a])
        wa[AMIDE_C, a] = c and at[PRIM_O, a] == 1 and wa[DBL_O, a]
        wa[SAT_CH, a] = c and h[a] > 0 and wa[SINGLE_ONLY, a]
        wa[C_OK, a] = wa[PLAIN_C, a] and wa[N1, a] > 0
    for b in range(m):
        u, v = bt[A0, b], bt[A1, b]
        # A saturated CH neighbour
        if wa[SAT_CH, v]:
            wa[ALPHA_H, u] = 1
        if wa[SAT_CH, u]:
            wa[ALPHA_H, v] = 1
        if orders[b] == 2:
            # Plain C double bonded to a plain C with a single bond
            if wa[PLAIN_C, u] and wa[C_OK, v]:
                wa[B_OK, u] = 1
            if wa[PLAIN_C, v] and wa[C_OK, u]:
                wa[B_OK, v] = 1
            # Double bond to a non-aromatic atom
            if not wa[AROM_ATOM, v]:
                wa[DBL_PLAIN, u] = 1
            if not wa[AROM_ATOM, u]:
                wa[DBL_PLAIN, v] = 1
    f[:] = 0
    for i in range(n):
        z = at[Z, i]
        lo, hi = at[START, i], at[START, i + 1]
        if wa[AROM_ATOM, i] and wa[N1, i]:
            f[0 if wa[ND, i] else 1] += 1
        if z == 7:
            if wa[AROM_ATOM, i] and at[RING_SIZE, i] > 5 and wa[SINGLE_ONLY, i]:
                f[11] += 1
            n_carbonyl, amide, imine, enamine = 0, False, False, False
            for j in range(lo, hi):
                b = nbr[j]
                y = bt[A1, b] if bt[A0, b] == i else bt[A0, b]
                n_carbonyl += wa[CARBONYL, y]
                amide |= wa[AMIDE_C, y] > 0
                imine |= orders[b] == 2 and wa[PLAIN_C, y] > 0 and wa[ALPHA_H, y] > 0
                enamine |= wa[PLAIN_C, y] > 0 and wa[DBL_C, y] > 0
            if n_carbonyl >= 2:
                f[3] += 1
            elif amide:
                f[2] += 1
            elif imine:
                f[6] += 1
            elif wa[SINGLE_ONLY, i] and h[i] and enamine:
                f[7] += 1
        elif z == 8:
            enol = False
            if h[i] == 1:
                for j in range(lo, hi):
                    b = nbr[j]
                    y = bt[A1, b] if bt[A0, b] == i else bt[A0, b]
                    enol |= wa[PLAIN_C, y] > 0 and wa[DBL_C, y] > 0
            if enol:
                f[5] += 1
            elif hi - lo == 1 and orders[nbr[lo]] == 2:
                b = nbr[lo]
                c = bt[A1, b] if bt[A0, b] == i else bt[A0, b]
                if at[Z, c] == 6 and wa[ALPHA_H, c]:
                    f[4] += 1
        elif z == 16:
            if hi - lo == 1 and orders[nbr[lo]] == 2:
                b = nbr[lo]
                c = bt[A1, b] if bt[A0, b] == i else bt[A0, b]
                if at[Z, c] == 6 and wa[SINGLE_N, c]:
                    f[8] += 1
        if wa[PLAIN_C, i] and wa[DBL_PLAIN, i]:
            for j in range(lo, hi):
                b = nbr[j]
                y = bt[A1, b] if bt[A0, b] == i else bt[A0, b]
                if orders[b] == 1 and wa[B_OK, y]:
                    f[9] += 1
                    break
    for b in range(m):
        if orders[b] == 2 and at[IN_RING, bt[A0, b]] != at[IN_RING, bt[A1, b]]:
            f[10] += 1


@njit(cache=True)
def _terms(at, bt, nbr, wa, wb, orders, h):
    """Bond order sums and counts, element types and validity of each atom."""
    n, m = at.shape[1] - 1, bt.shape[1]
    wa[:] = 0
    for b in range(m):
        o = orders[b]
        u, v = bt[A0, b], bt[A1, b]
        x = o if 1 <= o <= 3 else 1
        wa[SBO, u] += x
        wa[SBO, v] += x
        if (o == 2 or o == 3) and bt[BOND_RING, b]:
            wa[RING_MULTIPLE, u] = wa[RING_MULTIPLE, v] = 1
        for k in range(2):
            x, y = (u, v) if k == 0 else (v, u)
            zy = at[Z, y]
            if o == 1:
                wa[N1, x] += 1
                if zy == 7:
                    wa[SINGLE_N, x] = 1
            elif o == 2:
                wa[ND, x] += 1
                if zy == 8:
                    wa[DBL_O, x] = 1
                elif zy == 16:
                    wa[DBL_S, x] = 1
                elif zy == 6:
                    wa[DBL_C, x] = 1
                # Double bond to N, O, P or S outside rings
                if _nops(zy) and not at[IN_RING, y]:
                    wa[EXO, x] = 1
    for a in range(n):
        z, q, k, s = at[Z, a], at[Q, a], at[ISO, a], wa[SBO, a]
        if (z == 35 or z == 53) and q == -1 and wa[N1, a] == 2:
            k = z - 1
        wa[IT, a] = k
        wa[VALID, a] = _valid(k, s, wa[ND, a], at[DEG, a], h[a], wa[DBL_O, a])
        block = at[DEG, a] >= 4 and z != 15
        wa[PI_AROM, a] = 0 if block else 1
        wa[PI0, a] = 0 if block else 1 if wa[RING_MULTIPLE, a] else 2 if _lone_type(k) and 4 - s - h[a] > 0 else 0
    for b in range(m):
        o, x = orders[b], bt[NOPS_END, b]
        wb[PI_STATIC, b] = o == 2 or o == 3
        wb[PI_X, b] = -1
        if not wb[PI_STATIC, b] and x >= 0:
            other = bt[A1, b] if x == bt[A0, b] else bt[A0, b]
            if 4 - wa[SBO, x] - h[x] - at[Q, x] >= 1 and wa[EXO, other] != 0:
                wb[PI_X, b] = x


@njit(cache=True)
def _aromatic(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, orders, h):
    """Aromatic bonds: rings until none turns aromatic, then fused pairs, while pairs do."""
    # A unit is only tested again once an aromatic bond touches its atoms
    wb[AROM] = 0
    wb[MARK] = 0
    if n_rings == 0:
        return
    wu[:] = 0
    wu[CANDIDATE] = 1
    wu[TESTED] = -1
    n_pairs = pairs.shape[0]
    stamp = clock = 0
    pairs_phase, added, any_marked, i = False, False, False, 0
    while True:
        # Next unit to test
        if not pairs_phase:
            if i == n_rings:
                i = 0
                if added:
                    added = False
                else:
                    pairs_phase, any_marked = True, False
                    wu[MARKED] = 0
                continue
            u = i
            i += 1
            if not wu[CANDIDATE, u] or wu[DONE, u]:
                continue
        else:
            if i == n_pairs:
                if not any_marked:
                    return
                for r in range(n_rings):
                    if wu[MARKED, r]:
                        wu[DONE, r] = 1
                        clock += 1
                        for kk in range(us[r], us[r + 1]):
                            b = ub[kk]
                            if not wb[AROM, b]:
                                wb[AROM, b] = 1
                                for a in (bt[A0, b], bt[A1, b]):
                                    wa[AROM_INC, a] += 1
                                    wa[CHANGED, a] = clock
                pairs_phase, i = False, 0
                continue
            r0, r1, u = pairs[i, 0], pairs[i, 1], n_rings + i
            i += 1
            if not (wu[CANDIDATE, r0] and wu[CANDIDATE, r1]) or wu[DONE, r0] or wu[DONE, r1] or (
                    wu[MARKED, r0] and wu[MARKED, r1]):
                continue
        if wu[TESTED, u] >= 0:
            unchanged = True
            for kk in range(uas[u], uas[u + 1]):
                if wa[CHANGED, ua[kk]] > wu[TESTED, u]:
                    unchanged = False
                    break
            if unchanged:
                continue
        # Test the unit: 1 aromatic, 0 not yet, -1 never
        stamp += 1
        wu[TESTED, u] = clock
        lo, hi = us[u], us[u + 1]
        for kk in range(lo, hi):
            wb[MARK, ub[kk]] = stamp
        p = lone = radicals = empty = total = 0
        res = 0
        for kb in range(lo, hi):
            idx = ub[kb]
            x = wb[PI_X, idx]
            pi = wb[PI_STATIC, idx] != 0 or wb[AROM, idx] != 0 or x >= 0 and (
                wa[PI_AROM, x] if wa[AROM_INC, x] else wa[PI0, x]) == 0
            p += pi
            for k in range(2):
                atom = bt[A0, idx] if k == 0 else bt[A1, idx]
                if wa[SEEN, atom] == stamp:
                    continue
                wa[SEEN, atom] = stamp
                if not wa[VALID, atom]:
                    res = -1
                    break
                if pi:
                    e = 1
                elif at[RAD, bt[A0, idx]] == 1:
                    # The second atom reads the first atom's radical state
                    e = 1
                    radicals += 1
                else:
                    e = wa[PI_AROM, atom] if wa[AROM_INC, atom] else wa[PI0, atom]
                if e == 0 and k == 0 and at[Z, atom] > 9:
                    for j in range(at[START, atom], at[START, atom + 1]):
                        c = nbr[j]
                        if c != idx and wb[MARK, c] == stamp:
                            y = wb[PI_X, c]
                            if wb[PI_STATIC, c] != 0 or wb[AROM, c] != 0 or y >= 0 and (
                                    wa[PI_AROM, y] if wa[AROM_INC, y] else wa[PI0, y]) == 0:
                                e = 1
                            break
                if e == 0:
                    it = wa[IT, atom]
                    if at[Q, atom] > 0 and at[DEG, atom] < 4 and (it == 5 or it == 13 or it == 31):
                        empty += 1
                    else:
                        res = -1
                        break
                lone += e >= 2
                total += e
            if res < 0:
                break
        if res == 0:
            if total == 0:
                res = -1
            elif total % 4 == 2 and (hi - lo - radicals - empty) // 2 <= p + lone // 2:
                res = 1
        if pairs_phase:
            if res == 1:
                wu[MARKED, r0] = wu[MARKED, r1] = 1
                any_marked = True
        elif res < 0:
            wu[CANDIDATE, u] = 0
        elif res:
            wu[DONE, u] = 1
            added = True
            clock += 1
            for kk in range(lo, hi):
                b = ub[kk]
                if not wb[AROM, b]:
                    wb[AROM, b] = 1
                    for a in (bt[A0, b], bt[A1, b]):
                        wa[AROM_INC, a] += 1
                        wa[CHANGED, a] = clock
