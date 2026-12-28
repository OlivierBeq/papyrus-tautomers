"""Tautomer SMILES and scores written straight from zone solutions, without building molecules."""

from collections import namedtuple

import numpy as np
from numba import njit
from rdkit import Chem

from .aromaticity import atoms_of, bonds_of
from .fastscore import PLAIN_BONDS, score_arrays, topology, work

ATOM, BOND, RING_OPEN, RING_CLOSE, OPEN, CLOSE, DOT = range(7)
ORGANIC = {5, 6, 7, 8, 9, 15, 16, 17, 35, 53}
CHUNK = 4096

# What the writer needs of a molecule: tokens (kind, atom or bond, other atom or digit), rows of atom and bond values,
# bonds of each atom, the text pieces of atoms with their offsets, and the zone layout
Plan = namedtuple("Plan", "tokens atoms bonds nbr text zone_bonds zone_off site_atom site_off site_donor")
(Z, ORG, CHARGED, CHIRAL, CHIR_CHAR, INV, P_DOUBLE, H0, START, SYM, ISO, CHG, END) = range(13)
A0, A1, ORDER0 = range(3)
# Zone solutions, flat: site states and bond orders of solution s of zone k start at key_off[k] + s * width
Solutions = namedtuple("Solutions", "keys key_off bonds bond_off count seq")


TETRAHEDRAL = {Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
               Chem.ChiralType.CHI_TETRAHEDRAL_CCW}


def scorable(mol, zones):
    """Whether tautomers differ from the molecule only in zone bond orders and H counts."""
    if any(z.kind[a] for z in zones for a in z.nodes):
        return False
    if not {b.GetBondType() for b in bonds_of(mol)} <= PLAIN_BONDS:
        return False
    return not any(a.GetAtomicNum() < 2 or a.HasProp("_iso") or a.HasProp("pentavalent") for a in atoms_of(mol))


def supported(mol, plain):
    """Whether the writer handles a scorable (plain) molecule: from SMILES, valid valences, tetrahedral stereo only."""
    if not plain or mol.GetNumConformers():
        return False
    if not {a.GetChiralTag() for a in atoms_of(mol)} <= TETRAHEDRAL:
        return False
    # Molecules RDKit only takes with relaxed valences give SMILES it cannot read back
    try:
        Chem.Mol(mol).UpdatePropertyCache(strict=True)
    except Chem.rdchem.MolSanitizeException:
        return False
    return True


_NO_TOPOLOGY = []


def no_topology():
    """Topology placeholder for when scores are not wanted."""
    if not _NO_TOPOLOGY:
        _NO_TOPOLOGY.append(topology(Chem.MolFromSmiles("CC")))
    return _NO_TOPOLOGY[0]


def combo(s, sols, i):
    """Solution of each zone for tautomer i."""
    out = [None] * len(sols)
    for k in s.seq[::-1]:
        out[k] = sols[k][i % s.count[k]]
        i //= s.count[k]
    return out


def _odd(perm):
    perm, swaps = list(perm), 0
    for i in range(len(perm)):
        while perm[i] != i:
            j = perm[i]
            perm[i], perm[j] = perm[j], perm[i]
            swaps += 1
    return swaps % 2 == 1


@njit(cache=True)
def _traversal(n, b0, b1):
    """SMILES tokens, each atom's neighbours in written order (from its offset in start) and its parent bond."""
    m = b0.shape[0]
    start = np.zeros(n + 1, np.int64)
    for b in range(m):
        start[b0[b] + 1] += 1
        start[b1[b] + 1] += 1
    for a in range(n):
        start[a + 1] += start[a]
    # Neighbours of each atom by atom then bond index
    nb_atom, nb_bond, fill = np.empty(2 * m, np.int64), np.empty(2 * m, np.int64), start[:n].copy()
    for b in range(m):
        for u, v in ((b0[b], b1[b]), (b1[b], b0[b])):
            j = fill[u]
            while j > start[u] and (nb_atom[j - 1] > v or nb_atom[j - 1] == v and nb_bond[j - 1] > b):
                nb_atom[j], nb_bond[j] = nb_atom[j - 1], nb_bond[j - 1]
                j -= 1
            nb_atom[j], nb_bond[j] = v, b
            fill[u] += 1
    seen, seen_bond = np.zeros(n, np.bool_), np.zeros(m, np.bool_)
    parent = np.full(n, -1, np.int64)
    kids, n_kids = np.empty(2 * m + 1, np.int64), np.zeros(n, np.int64)
    rings, n_rings = np.empty(2 * m + 1, np.int64), np.zeros(n, np.int64)
    roots, n_roots = np.empty(n, np.int64), 0
    stack, pos = np.empty(n, np.int64), np.empty(n, np.int64)
    for root in range(n):
        if seen[root]:
            continue
        roots[n_roots] = root
        n_roots += 1
        seen[root] = True
        top = 0
        stack[0], pos[root] = root, start[root]
        while top >= 0:
            a = stack[top]
            pushed = False
            while pos[a] < start[a + 1]:
                y, b = nb_atom[pos[a]], nb_bond[pos[a]]
                pos[a] += 1
                if seen_bond[b]:
                    continue
                seen_bond[b] = True
                if seen[y]:
                    rings[start[y] + n_rings[y]] = b
                    n_rings[y] += 1
                    rings[start[a] + n_rings[a]] = b
                    n_rings[a] += 1
                    continue
                seen[y] = True
                parent[y] = b
                kids[start[a] + n_kids[a]] = b
                n_kids[a] += 1
                top += 1
                stack[top], pos[y] = y, start[y]
                pushed = True
                break
            if not pushed:
                top -= 1
    size = 4 * (n + m) + 8
    tokens = np.zeros((3, size), np.int64)
    written, n_written = np.empty(2 * m + 1, np.int64), np.zeros(n, np.int64)
    digit = np.full(m, -1, np.int64)
    used = np.zeros(100, np.bool_)
    todo = np.empty((3, size), np.int64)
    t = 0
    for f in range(n_roots):
        if f:
            tokens[0, t] = DOT
            t += 1
        top = 0
        todo[0, 0], todo[1, 0], todo[2, 0] = ATOM, roots[f], -1
        while top >= 0:
            what, a, b = todo[0, top], todo[1, top], todo[2, top]
            top -= 1
            if what == OPEN or what == CLOSE:
                tokens[0, t] = what
                t += 1
                continue
            if b >= 0:
                prev = b1[b] if b0[b] == a else b0[b]
                tokens[0, t], tokens[1, t], tokens[2, t] = BOND, b, prev
                t += 1
                written[start[a] + n_written[a]] = prev
                n_written[a] += 1
            tokens[0, t], tokens[1, t] = ATOM, a
            t += 1
            # Ring bonds closing here go first, so that their digits are free again; each group in bond order
            lo, hi = start[a], start[a] + n_rings[a]
            for i in range(lo + 1, hi):
                c, j = rings[i], i
                while j > lo and rings[j - 1] > c:
                    rings[j] = rings[j - 1]
                    j -= 1
                rings[j] = c
            for closing in (True, False):
                for i in range(lo, hi):
                    c = rings[i]
                    # -2 once closed, so that it is not opened again
                    if (digit[c] >= 0) != closing or digit[c] == -2:
                        continue
                    if closing:
                        d = digit[c]
                        used[d] = False
                        digit[c] = -2
                        tokens[0, t] = RING_CLOSE
                    else:
                        d = 1
                        while used[d]:
                            d += 1
                        used[d] = True
                        digit[c] = d
                        tokens[0, t] = RING_OPEN
                    tokens[1, t], tokens[2, t] = c, d
                    t += 1
                    written[start[a] + n_written[a]] = b1[c] if b0[c] == a else b0[c]
                    n_written[a] += 1
            k = n_kids[a]
            for i in range(k):
                c = kids[start[a] + i]
                written[start[a] + n_written[a]] = b1[c] if b0[c] == a else b0[c]
                n_written[a] += 1
            for i in range(k - 1, -1, -1):
                c = kids[start[a] + i]
                y = b1[c] if b0[c] == a else b0[c]
                last = i == k - 1
                if not last:
                    top += 1
                    todo[0, top] = CLOSE
                top += 1
                todo[0, top], todo[1, top], todo[2, top] = ATOM, y, c
                if not last:
                    top += 1
                    todo[0, top] = OPEN
    return tokens[:, :t].copy(), written, start, parent


_SYMBOLS = {}


def plan(mol, zones, types):
    """Traversal, text pieces and zone layout of a prepared molecule."""
    atoms, bonds = atoms_of(mol), bonds_of(mol)
    n = len(atoms)
    ends = np.array([[b.GetBeginAtomIdx() for b in bonds], [b.GetEndAtomIdx() for b in bonds],
                     [int(b.GetBondTypeAsDouble()) for b in bonds]], np.int64).reshape(3, -1)
    tokens, written, offsets, parent = _traversal(n, ends[A0], ends[A1])
    table = np.zeros((13, n + 1), np.int64)
    # Initial CIP invariants: atomic number, isotope and map number
    inv_keys = [(a.GetAtomicNum(), a.GetIsotope(), a.GetAtomMapNum()) for a in atoms]
    inv_rank = {k: i for i, k in enumerate(sorted(set(inv_keys)))}
    text, nbr = bytearray(), []
    for a, atom in enumerate(atoms):
        z, q, iso = inv_keys[a][0], atom.GetFormalCharge(), inv_keys[a][1]
        tag, hs, own = atom.GetChiralTag(), atom.GetTotalNumHs(), atom.GetBonds()
        chiral, char = tag in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW), 1
        if chiral:
            stored = [b.GetOtherAtomIdx(a) for b in own]
            odd = _odd([stored.index(x) for x in written[offsets[a]:offsets[a + 1]]])
            if hs == 1 and parent[a] < 0:
                # With nothing written before the atom its H comes first
                odd = not odd
            # '@' for CCW when the written order is an even permutation of the bond order
            char = 1 if (tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW) != odd else 2
        table[:START, a] = (z, z in ORGANIC, bool(q or iso or atom.GetNumRadicalElectrons()), chiral, char,
                            inv_rank[inv_keys[a]], z == 15 and len(own) in (3, 4), hs)
        table[START, a] = len(nbr)
        nbr.extend(sorted(b.GetIdx() for b in own))
        # Symbol, isotope and charge, one after the other
        if z not in _SYMBOLS:
            _SYMBOLS[z] = atom.GetSymbol().encode()
        table[SYM, a] = len(text)
        text += _SYMBOLS[z]
        table[ISO, a] = len(text)
        if iso:
            text += str(iso).encode()
        table[CHG, a] = len(text)
        if q:
            text += (b"+" if q > 0 else b"-") + (str(abs(q)).encode() if abs(q) > 1 else b"")
        table[END, a] = len(text)
    table[START, n] = len(nbr)
    zone_bonds, zone_off, site_atom, site_off, site_donor = [], [0], [], [0], []
    for z in zones:
        zone_bonds.extend(z.bonds)
        zone_off.append(len(zone_bonds))
        site_atom.extend(z.nodes)
        site_donor.extend(types[a] == 1 for a in z.nodes)
        site_off.append(len(site_atom))
    i64 = lambda x: np.array(x, np.int64)  # noqa: E731
    return Plan(tokens, table, ends, i64(nbr), np.frombuffer(bytes(text) or b" ", np.uint8).copy(), i64(zone_bonds),
                i64(zone_off), i64(site_atom), i64(site_off), i64(site_donor))


def solutions(zones, sols):
    """Flat zone solutions, with the zone order of the tautomer index (lowest atom fastest, last)."""
    seq = sorted(range(len(zones)), key=lambda i: -min(zones[i].atoms))
    i64 = lambda x: np.array(x, np.int64)  # noqa: E731
    offsets = lambda arrays: np.cumsum([0] + [a.size for a in arrays]).astype(np.int64)  # noqa: E731
    keys, bonds = [s.keys for s in sols], [s.bonds for s in sols]
    return Solutions(np.concatenate([k.ravel() for k in keys]).astype(np.int64), offsets(keys),
                     np.concatenate([b.ravel() for b in bonds]).astype(np.int64), offsets(bonds),
                     i64([len(s) for s in sols]), i64(seq))


def generate(p, s, topo, total, want_smiles=True, want_score=False):
    """SMILES (None where RDKit has to decide the stereo) and scores of tautomers 0..total-1, in chunks."""
    w = work(topo)
    for lo in range(0, total, CHUNK):
        count = min(CHUNK, total - lo)
        buf, end, scores = _generate(p, s, topo, w, lo, count, want_smiles, want_score)
        # One line per tautomer, empty where RDKit has to decide
        smiles = [x or None for x in bytes(buf[:end]).decode("ascii").split("\n")] if want_smiles else [None] * count
        yield from zip(smiles, scores.tolist() if want_score else [None] * count)


@njit(cache=True)
def _generate(p, s, t, w, lo, count, want_smiles, want_score):
    at, bt, nbr, tokens, text = p.atoms, p.bonds, p.nbr, p.tokens, p.text
    n_atoms, n_bonds = at.shape[1] - 1, bt.shape[1]
    buf = np.empty((16 * tokens.shape[1] + 16) * count if want_smiles else 1, np.uint8)
    scores = np.zeros(count)
    orders = np.empty(n_bonds, np.int64)
    h = np.empty(n_atoms, np.int64)
    keep = np.zeros(n_atoms, np.bool_)
    chiral = at[CHIRAL].any()
    nz = s.count.shape[0]
    pos = 0
    for i in range(count):
        # Solution of each zone for tautomer lo + i; the last zone in seq varies fastest
        orders[:] = bt[ORDER0]
        h[:] = at[H0, :n_atoms]
        rest = lo + i
        for kk in range(nz - 1, -1, -1):
            k = s.seq[kk]
            sol = rest % s.count[k]
            rest //= s.count[k]
            nb = p.zone_off[k + 1] - p.zone_off[k]
            ns = p.site_off[k + 1] - p.site_off[k]
            for j in range(nb):
                orders[p.zone_bonds[p.zone_off[k] + j]] = s.bonds[s.bond_off[k] + sol * nb + j]
            for j in range(ns):
                a = p.site_atom[p.site_off[k] + j]
                h[a] = at[H0, a] - p.site_donor[p.site_off[k] + j] + (s.keys[s.key_off[k] + sol * ns + j] == 1)
        if want_smiles:
            keep[:] = False
            if not chiral or _chirality(at, bt, nbr, orders, h, keep):
                pos = _write(tokens, at, nbr, text, orders, h, keep, buf, pos)
            if i < count - 1:
                buf[pos] = 10
                pos += 1
        if want_score:
            scores[i] = score_arrays(t.atoms, t.bonds, t.nbr, t.n_rings, t.unit_start, t.unit_bonds,
                                     t.unit_atom_start, t.unit_atoms, t.pairs, w.atoms, w.bonds, w.units, w.f,
                                     orders, h)
    return buf, pos, scores


@njit(cache=True)
def _implicit_h(z, v):
    if z == 6:
        vals = (4, 4, 4)
    elif z == 7 or z == 15:
        vals = (3, 5, 5)
    elif z == 8:
        vals = (2, 2, 2)
    elif z == 16:
        vals = (2, 4, 6)
    elif z == 5:
        vals = (3, 3, 3)
    else:
        vals = (1, 1, 1)
    for val in vals:
        if v <= val:
            return val - v
    return 0


@njit(cache=True)
def _cip_classes(at, bt, nbr, orders, h):
    """Classes of RDKit's legacy CIP ranks (only equality matters) for the bond orders and H counts."""
    n = at.shape[1] - 1
    cls = at[INV, :n].copy()
    n_cls = np.unique(cls).shape[0]
    max_its = n // 2 + 1
    width = 2
    for a in range(n):
        width = max(width, 6 * (at[START, a + 1] - at[START, a]) + 2)
    keys = np.empty((n, width), np.int64)
    vals = np.empty(width, np.int64)
    its, last = 0, -1
    while n_cls < n and its < max_its and (last < 0 or last < n_cls):
        last = n_cls
        keys[:] = -1
        for a in range(n):
            keys[a, 0] = cls[a]
            m = 0
            for j in range(at[START, a], at[START, a + 1]):
                b = nbr[j]
                y = bt[A1, b] if bt[A0, b] == a else bt[A0, b]
                # Twice the bond order, but once for a double bond to P of degree 3 or 4
                count = 1 if orders[b] == 2 and at[P_DOUBLE, y] else 2 * orders[b]
                for _ in range(count):
                    vals[m] = cls[y] + 1
                    m += 1
            srt = np.sort(vals[:m])
            for i in range(m):
                keys[a, 1 + i] = srt[m - 1 - i]
            keys[a, width - 1] = h[a]
        order = _sort_rows(keys)
        new = np.empty(n, np.int64)
        r = 0
        new[order[0]] = 0
        for i in range(1, n):
            if not _rows_equal(keys, order[i - 1], order[i]):
                r += 1
            new[order[i]] = r
        cls = new
        n_cls = r + 1
        its += 1
    return cls


@njit(cache=True)
def _rows_equal(keys, i, j):
    for k in range(keys.shape[1]):
        if keys[i, k] != keys[j, k]:
            return False
    return True


@njit(cache=True)
def _row_less(keys, i, j):
    for k in range(keys.shape[1]):
        if keys[i, k] != keys[j, k]:
            return keys[i, k] < keys[j, k]
    return False


@njit(cache=True)
def _sort_rows(keys):
    n = keys.shape[0]
    idx = np.arange(n)
    tmp = np.empty(n, np.int64)
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid, hi = min(lo + width, n), min(lo + 2 * width, n)
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if _row_less(keys, idx[j], idx[i]):
                    tmp[k] = idx[j]
                    j += 1
                else:
                    tmp[k] = idx[i]
                    i += 1
                k += 1
            while i < mid:
                tmp[k] = idx[i]
                i += 1
                k += 1
            while j < hi:
                tmp[k] = idx[j]
                j += 1
                k += 1
        idx[:] = tmp
        width *= 2
    return idx


@njit(cache=True)
def _chirality(at, bt, nbr, orders, h, keep):
    """Set keep for the chiral tags RDKit keeps; False if it would need ring stereo or reranking to decide."""
    cls = _cip_classes(at, bt, nbr, orders, h)
    for a in range(at.shape[1] - 1):
        if not at[CHIRAL, a]:
            continue
        deg = at[START, a + 1] - at[START, a]
        tnz = deg + h[a]
        if tnz > 4 or tnz < 3:
            continue
        z = at[Z, a]
        if deg < 3:
            if z == 15 or z == 33:
                return False
            continue
        if deg == 3 and h[a] == 0:
            # N, P, As, S and Se centres without H have their own rules
            if z == 7 or z == 15 or z == 33 or z == 16 or z == 34:
                return False
            continue
        # Equal neighbour classes: RDKit may still keep the tag through ring stereo or reranking
        for j in range(at[START, a], at[START, a + 1]):
            bj = nbr[j]
            yj = bt[A1, bj] if bt[A0, bj] == a else bt[A0, bj]
            for i in range(at[START, a], j):
                bi = nbr[i]
                if cls[bt[A1, bi] if bt[A0, bi] == a else bt[A0, bi]] == cls[yj]:
                    return False
        keep[a] = True
    return True


@njit(cache=True)
def _write(tokens, at, nbr, text, orders, h, keep, buf, n):
    """Kekulé SMILES of one tautomer into buf from n; returns the new end."""
    for t in range(tokens.shape[1]):
        k, a, b = tokens[0, t], tokens[1, t], tokens[2, t]
        if k == ATOM:
            v = 0
            for j in range(at[START, a], at[START, a + 1]):
                v += orders[nbr[j]]
            chiral = at[CHIRAL, a] != 0 and keep[a]
            if at[ORG, a] and not at[CHARGED, a] and not chiral and _implicit_h(at[Z, a], v) == h[a]:
                for i in range(at[SYM, a], at[ISO, a]):
                    buf[n] = text[i]
                    n += 1
                continue
            buf[n] = 91  # [
            n += 1
            # Isotope, then symbol
            for i in range(at[ISO, a], at[CHG, a]):
                buf[n] = text[i]
                n += 1
            for i in range(at[SYM, a], at[ISO, a]):
                buf[n] = text[i]
                n += 1
            if chiral:
                buf[n] = 64  # @
                n += 1
                if at[CHIR_CHAR, a] == 2:
                    buf[n] = 64
                    n += 1
            if h[a]:
                buf[n] = 72  # H
                n += 1
                if h[a] > 1:
                    buf[n] = 48 + h[a]
                    n += 1
            for i in range(at[CHG, a], at[END, a]):
                buf[n] = text[i]
                n += 1
            buf[n] = 93  # ]
            n += 1
            continue
        if k == BOND or k == RING_OPEN:
            if orders[a] == 2:
                buf[n] = 61  # =
                n += 1
            elif orders[a] == 3:
                buf[n] = 35  # #
                n += 1
            if k == BOND:
                continue
        if k == RING_OPEN or k == RING_CLOSE:
            if b >= 10:
                buf[n] = 37  # %
                buf[n + 1] = 48 + b // 10
                n += 2
            buf[n] = 48 + b % 10
            n += 1
        elif k == OPEN:
            buf[n] = 40
            n += 1
        elif k == CLOSE:
            buf[n] = 41
            n += 1
        else:
            buf[n] = 46
            n += 1
    return n
