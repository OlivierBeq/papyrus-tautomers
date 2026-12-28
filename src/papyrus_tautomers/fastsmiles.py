"""Tautomer SMILES and scores written straight from zone solutions, without building molecules."""

from collections import namedtuple

import numpy as np
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic
from rdkit import Chem

from .aromaticity import atoms_of, bonds_of
from .fastscore import PLAIN_BONDS, WEIGHTS, groups, score_counts, topology, work

ATOM, BOND, RING_OPEN, RING_CLOSE, OPEN, CLOSE, DOT = range(7)
ORGANIC = {5, 6, 7, 8, 9, 15, 16, 17, 35, 53}
CHUNK = 4096

# What the writer needs of a molecule: tokens (kind, atom or bond, other atom or digit), rows of atom and bond values,
# bonds of each atom, the text pieces of atoms with their offsets, and the zone layout
# ops, tpl: with stereocentres, the SMILES as template pieces (start, end) and tokens written per tautomer (-1, token)
Plan = namedtuple("Plan", "tokens atoms bonds nbr text zone_bonds zone_off site_atom site_off site_donor ops tpl")
(Z, ORG, CHARGED, CHIRAL, CHIR_CHAR, INV, P_DOUBLE, H0, START, SYM, ISO, CHG, END) = range(13)
A0, A1, ORDER0 = range(3)
# Zone solutions, flat: site states and bond orders of solution s of zone k start at key_off[k] + s * width
Solutions = namedtuple("Solutions", "keys key_off bonds bond_off count seq")
# Score feature counts as base (all zones on solution 0) plus, per group of zones, the change its solutions make:
# zone k adds its solution times mult[k] to the column of its group, from group_off
Scores = namedtuple("Scores", "group mult group_off base table")
# SMILES of molecules without stereocentres as pieces: (-1, start, end) in tpl, or (k, row, 0) for zone k, whose
# solution sol has its text at ptab[:, row + sol] in ztext; width bounds the length of one SMILES
Text = namedtuple("Text", "ops tpl ptab ztext width")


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
    p = Plan(tokens, table, ends, i64(nbr), np.frombuffer(bytes(text) or b" ", np.uint8).copy(), i64(zone_bonds),
             i64(zone_off), i64(site_atom), i64(site_off), i64(site_donor), None, None)
    return _templated(p, i64([a for z in zones for a in z.atoms])) if p.atoms[CHIRAL].any() else p._replace(
        ops=_NO_OPS, tpl=_NO_TPL)


def plan_arrays(arr, zones, types):
    """plan from the arrays of the compiled path."""
    tokens, table, ends, nbr, text, site_donor = _plan_parts(arr.atoms, arr.a0, arr.a1, arr.order, types, zones.nodes,
                                                             _SYMBOL_TABLE)
    p = Plan(tokens, table, ends, nbr, text, zones.bonds, zones.bond_off, zones.nodes, zones.node_off, site_donor,
             _NO_OPS, _NO_TPL)
    return _templated(p, zones.atoms) if table[CHIRAL].any() else p


@njit(cache=True)
def _plan_parts(atoms, a0, a1, order, types, nodes, symbols):
    tokens, written, offsets, parent = _traversal(atoms.shape[1], a0, a1)
    table, nbr, text = _plan_table(atoms, a0, a1, written, offsets, parent, symbols)
    ends = np.empty((3, a0.shape[0]), np.int64)
    ends[0], ends[1], ends[2] = a0, a1, order
    site_donor = np.empty(nodes.shape[0], np.int64)
    for i in range(nodes.shape[0]):
        site_donor[i] = types[nodes[i]] == 1
    return tokens, table, ends, nbr, text, site_donor


_NO_OPS, _NO_TPL = np.zeros((2, 0), np.int64), np.zeros(1, np.uint8)


def _templated(p, zone_atoms):
    """The plan with the text that no tautomer changes written once: all but zone and chiral atoms and zone bonds."""
    n = p.atoms.shape[1] - 1
    dyn_atom = p.atoms[CHIRAL, :n] != 0
    dyn_atom[zone_atoms] = True
    dyn_bond = np.zeros(p.bonds.shape[1], np.bool_)
    dyn_bond[p.zone_bonds] = True
    ops, tpl = _template(p.tokens, p.atoms, p.nbr, p.text, p.bonds[ORDER0], p.atoms[H0, :n], dyn_atom, dyn_bond)
    return p._replace(ops=ops, tpl=tpl)


def _symbol_table():
    table = np.zeros((119, 3), np.uint8)
    pt = Chem.GetPeriodicTable()
    for z in range(119):
        sym = pt.GetElementSymbol(z).encode() if z else b"*"
        table[z, 0] = len(sym)
        table[z, 1:1 + len(sym)] = np.frombuffer(sym, np.uint8)
    return table


_SYMBOL_TABLE = _symbol_table()


@njit(cache=True)
def _digits(x, text, t):
    """Decimal digits of x > 0 into text from t; returns the new end."""
    k = 0
    y = x
    while y:
        k += 1
        y //= 10
    for i in range(k - 1, -1, -1):
        text[t + i] = 48 + x % 10
        x //= 10
    return t + k


@njit(cache=True)
def _plan_table(at, a0, a1, written, offsets, parent, symbols):
    """Atom rows, bonds of each atom in index order and atom text of plan, from atom rows Z Q H RAD ISO MAP CHI."""
    n, m = at.shape[1], a0.shape[0]
    start = np.zeros(n + 1, np.int64)
    for b in range(m):
        start[a0[b] + 1] += 1
        start[a1[b] + 1] += 1
    for a in range(n):
        start[a + 1] += start[a]
    fill = start[:n].copy()
    nbr, other = np.empty(2 * m, np.int64), np.empty(2 * m, np.int64)
    for b in range(m):
        for u, v in ((a0[b], a1[b]), (a1[b], a0[b])):
            nbr[fill[u]], other[fill[u]] = b, v
            fill[u] += 1
    # Initial CIP invariants: atomic number, isotope and map number
    keys = (at[0] << 42) | (at[4] << 21) | at[5]
    order = np.argsort(keys, kind="mergesort")
    inv = np.empty(n, np.int64)
    r = -1
    for i in range(n):
        if i == 0 or keys[order[i]] != keys[order[i - 1]]:
            r += 1
        inv[order[i]] = r
    table = np.zeros((13, n + 1), np.int64)
    text = np.empty(13 * n + 1, np.uint8)
    t = 0
    for a in range(n):
        z, q, hs, rad, iso, tag = at[0, a], at[1, a], at[2, a], at[3, a], at[4, a], at[6, a]
        deg = start[a + 1] - start[a]
        chiral = tag == 1 or tag == 2
        char = 1
        if chiral:
            # Parity of the written neighbour order against the bond order
            swaps = 0
            for i in range(deg):
                x = written[offsets[a] + i]
                for j in range(i + 1, deg):
                    y = written[offsets[a] + j]
                    pi = pj = 0
                    for k in range(deg):
                        if other[start[a] + k] == x:
                            pi = k
                        if other[start[a] + k] == y:
                            pj = k
                    swaps += pi > pj
            odd = swaps % 2 == 1
            if hs == 1 and parent[a] < 0:
                # With nothing written before the atom its H comes first
                odd = not odd
            # '@' for CCW when the written order is an even permutation of the bond order
            char = 1 if (tag == 2) != odd else 2
        table[Z, a] = z
        table[ORG, a] = z == 5 or z == 6 or z == 7 or z == 8 or z == 9 or z == 15 or z == 16 or z == 17 \
            or z == 35 or z == 53
        table[CHARGED, a] = q != 0 or iso != 0 or rad != 0
        table[CHIRAL, a], table[CHIR_CHAR, a], table[INV, a] = chiral, char, inv[a]
        table[P_DOUBLE, a] = z == 15 and (deg == 3 or deg == 4)
        table[H0, a], table[START, a] = hs, start[a]
        # Symbol, isotope and charge, one after the other
        table[SYM, a] = t
        for i in range(symbols[z, 0]):
            text[t] = symbols[z, 1 + i]
            t += 1
        table[ISO, a] = t
        if iso:
            t = _digits(iso, text, t)
        table[CHG, a] = t
        if q:
            text[t] = 43 if q > 0 else 45
            t += 1
            if abs(q) > 1:
                t = _digits(abs(q), text, t)
        table[END, a] = t
    table[START, n] = start[n]
    if t == 0:
        text[0] = 32
        t = 1
    return table, nbr, text[:t].copy()


def solutions(lows, sols):
    """Flat zone solutions, with the zone order of the tautomer index (zone of the lowest atom fastest, last)."""
    lows = list(lows)
    seq = sorted(range(len(lows)), key=lambda i: -lows[i])
    i64 = lambda x: np.array(x, np.int64)  # noqa: E731
    offsets = lambda arrays: np.cumsum([0] + [a.size for a in arrays]).astype(np.int64)  # noqa: E731
    keys, bonds = [s.keys for s in sols], [s.bonds for s in sols]
    return Solutions(np.concatenate([k.ravel() for k in keys]).astype(np.int64), offsets(keys),
                     np.concatenate([b.ravel() for b in bonds]).astype(np.int64), offsets(bonds),
                     i64([len(s) for s in sols]), i64(seq))


def generate(p, s, topo, total, want_smiles=True, want_score=False):
    """SMILES (None where RDKit has to decide the stereo) and scores of tautomers 0..total-1."""
    for smiles, scores in chunks(p, s, topo, total, want_smiles, want_score):
        yield from zip(smiles, scores)


def chunks(p, s, topo, total, want_smiles=True, want_score=False):
    """generate as lists of SMILES and scores for up to CHUNK tautomers at a time."""
    sc = score_tables(p, s, topo) if want_score else _NO_SCORES
    tx = Text(*_zone_text(p, s)) if want_smiles and not p.atoms[CHIRAL].any() else _NO_TEXT
    for lo in range(0, total, CHUNK):
        count = min(CHUNK, total - lo)
        buf, end, scores = _generate(p, s, sc, tx, lo, count, want_smiles, want_score)
        # One line per tautomer, empty where RDKit has to decide
        smiles = bytes(buf[:end]).decode("ascii").split("\n") if want_smiles else [None] * count
        if want_smiles and "" in smiles:
            smiles = [x or None for x in smiles]
        yield smiles, scores.tolist() if want_score else [None] * count


_NO_SCORES = Scores(*(np.zeros(1, np.int64),) * 4, np.zeros((12, 1), np.int64))
_NO_TEXT = Text(np.zeros((3, 0), np.int64), np.zeros(1, np.uint8), np.zeros((2, 0), np.int64), np.zeros(1, np.uint8), 0)


@intrinsic
def _memcpy(typingctx, dst, dst_at, src, src_at, n):
    """Copy n bytes of src from src_at into dst from dst_at; the ranges must not overlap."""
    def codegen(context, builder, sig, args):
        d = context.make_array(sig.args[0])(context, builder, args[0])
        s = context.make_array(sig.args[2])(context, builder, args[2])
        cgutils.raw_memcpy(builder, builder.gep(d.data, [args[1]]), builder.gep(s.data, [args[3]]), args[4], 1)
        return context.get_dummy_value()
    return types.void(dst, dst_at, src, src_at, n), codegen


@njit(cache=True)
def _zone_text(p, s):
    at, bt, tokens = p.atoms, p.bonds, p.tokens
    n, nt, nz = at.shape[1] - 1, tokens.shape[1], s.count.shape[0]
    zone_atom = np.full(n, -1, np.int64)
    zone_bond = np.full(bt.shape[1], -1, np.int64)
    for k in range(nz):
        for i in range(p.zone_off[k], p.zone_off[k + 1]):
            b = p.zone_bonds[i]
            zone_bond[b] = zone_atom[bt[A0, b]] = zone_atom[bt[A1, b]] = k
        for i in range(p.site_off[k], p.site_off[k + 1]):
            zone_atom[p.site_atom[i]] = k
    zt = np.full(nt, -1, np.int64)
    for t in range(nt):
        kind, a = tokens[0, t], tokens[1, t]
        if kind == ATOM:
            zt[t] = zone_atom[a]
        elif kind == BOND or kind == RING_OPEN:
            zt[t] = zone_bond[a]
    # Pieces: runs of tokens of one zone, or of none
    starts = np.empty(nt + 1, np.int64)
    npc = 0
    for t in range(nt):
        if t == 0 or zt[t] != zt[t - 1]:
            starts[npc] = t
            npc += 1
    starts[npc] = nt
    every = np.empty((2, nt), np.int64)
    every[0], every[1] = -1, np.arange(nt)
    keep = np.zeros(n, np.bool_)
    orders = bt[ORDER0].copy()
    h = at[H0, :n].copy()
    for k in range(nz):
        _apply(p, s, k, 0, orders, h)
    base = np.empty(16 * nt + 16, np.uint8)
    bstart = np.empty(npc + 1, np.int64)
    pos = 0
    for i in range(npc):
        bstart[i] = pos
        pos = _write(every, starts[i], starts[i + 1], base, tokens, at, p.nbr, p.text, orders, h, keep, base, pos)
    bstart[npc] = pos
    # Text of each zone piece for every solution of its zone
    row = np.full(npc, -1, np.int64)
    rows = cap = 0
    for i in range(npc):
        k = zt[starts[i]]
        if k >= 0:
            row[i] = rows
            rows += s.count[k]
            cap += s.count[k] * 16 * (starts[i + 1] - starts[i])
    ptab = np.empty((2, rows), np.int64)
    ztext = np.empty(max(cap, 1), np.uint8)
    # Pieces of each zone
    zp_off = np.zeros(nz + 1, np.int64)
    for i in range(npc):
        if zt[starts[i]] >= 0:
            zp_off[zt[starts[i]] + 1] += 1
    zp_off = np.cumsum(zp_off)
    zp = np.empty(zp_off[nz], np.int64)
    fill = zp_off[:nz].copy()
    for i in range(npc):
        k = zt[starts[i]]
        if k >= 0:
            zp[fill[k]] = i
            fill[k] += 1
    zpos = 0
    for k in range(nz):
        for sol in range(s.count[k]):
            _apply(p, s, k, sol, orders, h)
            for q in range(zp_off[k], zp_off[k + 1]):
                i = zp[q]
                ptab[0, row[i] + sol] = zpos
                zpos = _write(every, starts[i], starts[i + 1], base, tokens, at, p.nbr, p.text, orders, h, keep,
                              ztext, zpos)
                ptab[1, row[i] + sol] = zpos
        _apply(p, s, k, 0, orders, h)
    # Pieces whose text no solution changes join the template
    ops = np.empty((3, npc), np.int64)
    tpl = np.empty(max(pos, 1), np.uint8)
    no = tn = width = 0
    for i in range(npc):
        k = zt[starts[i]]
        dynamic = False
        longest = 0
        if k >= 0:
            r0 = row[i]
            l0 = ptab[1, r0] - ptab[0, r0]
            for sol in range(s.count[k]):
                r = r0 + sol
                ln = ptab[1, r] - ptab[0, r]
                longest = max(longest, ln)
                if ln != l0:
                    dynamic = True
                else:
                    for j in range(ln):
                        if ztext[ptab[0, r] + j] != ztext[ptab[0, r0] + j]:
                            dynamic = True
                            break
        if dynamic:
            ops[0, no], ops[1, no], ops[2, no] = k, row[i], 0
            no += 1
            width += longest
            continue
        if no == 0 or ops[0, no - 1] >= 0:
            ops[0, no], ops[1, no], ops[2, no] = -1, tn, tn
            no += 1
        for j in range(bstart[i], bstart[i + 1]):
            tpl[tn] = base[j]
            tn += 1
        ops[2, no - 1] = tn
    return ops[:, :no].copy(), tpl, ptab, ztext, width + tn + 1


def score_tables(p, s, t):
    """Scores of the plan and solutions on topology t."""
    w = work(t)
    group = groups(t.atoms, t.bonds, t.nbr, t.n_rings, t.unit_atom_start, t.unit_atoms, p.zone_bonds, p.zone_off,
                   p.site_atom, p.site_off)
    mult = np.ones(len(group), np.int64)
    size = np.ones(group.max() + 1 if len(group) else 1, np.int64)
    for k, g in enumerate(group.tolist()):
        mult[k] = size[g]
        size[g] *= s.count[k]
    group_off = np.concatenate(([0], np.cumsum(size))).astype(np.int64)
    base, table = _tables(p, s, t.atoms, t.bonds, t.nbr, t.n_rings, t.unit_start, t.unit_bonds, t.unit_atom_start,
                          t.unit_atoms, t.pairs, w.atoms, w.bonds, w.units, w.f, group, mult, group_off)
    return Scores(group, mult, group_off, base, table)


@njit(cache=True)
def _tables(p, s, at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, f, group, mult, group_off):
    orders = p.bonds[ORDER0].copy()
    h = p.atoms[H0, :p.atoms.shape[1] - 1].copy()
    nz = s.count.shape[0]
    for k in range(nz):
        _apply(p, s, k, 0, orders, h)
    score_counts(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, f, orders, h)
    base = f.copy()
    table = np.zeros((12, group_off[-1]), np.int64)
    for g in range(group_off.shape[0] - 1):
        for c in range(group_off[g + 1] - group_off[g]):
            for k in range(nz):
                if group[k] == g:
                    _apply(p, s, k, c // mult[k] % s.count[k], orders, h)
            score_counts(at, bt, nbr, n_rings, us, ub, uas, ua, pairs, wa, wb, wu, f, orders, h)
            table[:, group_off[g] + c] = f - base
        for k in range(nz):
            if group[k] == g:
                _apply(p, s, k, 0, orders, h)
    return base, table


@njit(cache=True)
def _apply(p, s, k, sol, orders, h):
    """Bond orders and H counts of solution sol of zone k."""
    nb = p.zone_off[k + 1] - p.zone_off[k]
    ns = p.site_off[k + 1] - p.site_off[k]
    for j in range(nb):
        orders[p.zone_bonds[p.zone_off[k] + j]] = s.bonds[s.bond_off[k] + sol * nb + j]
    for j in range(ns):
        a = p.site_atom[p.site_off[k] + j]
        h[a] = p.atoms[H0, a] - p.site_donor[p.site_off[k] + j] + (s.keys[s.key_off[k] + sol * ns + j] == 1)


@njit(cache=True)
def _generate(p, s, sc, tx, lo, count, want_smiles, want_score):
    at, bt, nbr, tokens, text = p.atoms, p.bonds, p.nbr, p.tokens, p.text
    n_atoms, n_bonds = at.shape[1] - 1, bt.shape[1]
    chiral = at[CHIRAL].any()
    width = 16 * tokens.shape[1] + 16 if chiral else tx.width
    buf = np.empty(width * count if want_smiles else 1, np.uint8)
    scores = np.zeros(count)
    # Every tautomer sets all zone bonds and sites, the rest stays as in the molecule
    orders = bt[ORDER0].copy()
    h = at[H0, :n_atoms].copy()
    keep = np.zeros(n_atoms, np.bool_)
    ops, tpl = p.ops, p.tpl
    tops, ttpl, ptab, ztext = tx.ops, tx.tpl, tx.ptab, tx.ztext
    nz = s.count.shape[0]
    cur = np.zeros(nz, np.int64)
    col = np.empty(sc.group_off.shape[0], np.int64)
    fc = np.empty(12, np.int64)
    # Pieces up to the first and from the last of the zones from seq[kk] on stay as in the previous SMILES
    nops = tops.shape[1]
    first, last = np.full(nz + 1, nops, np.int64), np.full(nz + 1, -1, np.int64)
    for kk in range(nz - 1, -1, -1):
        first[kk], last[kk] = first[kk + 1], last[kk + 1]
        for o in range(nops):
            if tops[0, o] == s.seq[kk]:
                first[kk], last[kk] = min(first[kk], o), max(last[kk], o)
    at_op = np.zeros(nops + 1, np.int64)  # where each piece starts in the previous SMILES
    place = np.empty(nz, np.int64)  # position of each zone in seq
    for kk in range(nz):
        place[s.seq[kk]] = kk
    prev = 0
    pos = 0
    # Solution of each zone for tautomer lo; the last zone in seq varies fastest
    rest = lo
    for kk in range(nz - 1, -1, -1):
        k = s.seq[kk]
        cur[k] = rest % s.count[k]
        rest //= s.count[k]
    for i in range(count):
        kk = 0
        if i:
            kk = nz - 1
            while kk >= 0:
                k = s.seq[kk]
                cur[k] += 1
                if cur[k] < s.count[k]:
                    break
                cur[k] = 0
                kk -= 1
        if want_score:
            col[:] = sc.group_off
            for k in range(nz):
                col[sc.group[k]] += cur[k] * sc.mult[k]
        for k in range(nz if want_smiles and chiral else 0):
            sol = cur[k]
            nb = p.zone_off[k + 1] - p.zone_off[k]
            ns = p.site_off[k + 1] - p.site_off[k]
            for j in range(nb):
                orders[p.zone_bonds[p.zone_off[k] + j]] = s.bonds[s.bond_off[k] + sol * nb + j]
            for j in range(ns):
                a = p.site_atom[p.site_off[k] + j]
                h[a] = at[H0, a] - p.site_donor[p.site_off[k] + j] + (s.keys[s.key_off[k] + sol * ns + j] == 1)
        if want_smiles and not chiral:
            start = pos
            lo_op, hi_op = (0, nops - 1) if i == 0 else (first[kk], last[kk])
            if lo_op > hi_op:
                lo_op, hi_op = nops, nops - 1
            if i:
                _memcpy(buf, pos, buf, prev, at_op[lo_op])
                pos += at_op[lo_op]
            # Pieces in between that did not change are copied in runs
            run_at = run = 0
            for o in range(lo_op, hi_op + 1):
                k = tops[0, o]
                if i and (k < 0 or place[k] < kk):
                    if not run:
                        run_at = prev + at_op[o]
                    run += at_op[o + 1] - at_op[o]
                    at_op[o] = pos + run - start - (at_op[o + 1] - at_op[o])
                    continue
                if run:
                    _memcpy(buf, pos, buf, run_at, run)
                    pos += run
                    run = 0
                at_op[o] = pos - start
                if k < 0:
                    a, b = tops[1, o], tops[2, o]
                    for j in range(a, b):
                        buf[pos] = ttpl[j]
                        pos += 1
                else:
                    r = tops[1, o] + cur[k]
                    for j in range(ptab[0, r], ptab[1, r]):
                        buf[pos] = ztext[j]
                        pos += 1
            if run:
                _memcpy(buf, pos, buf, run_at, run)
                pos += run
            if i:
                shift = pos - start - at_op[hi_op + 1]
                _memcpy(buf, pos, buf, prev + at_op[hi_op + 1], at_op[nops] - at_op[hi_op + 1])
                pos += at_op[nops] - at_op[hi_op + 1]
                for o in range(hi_op + 1, nops + 1):
                    at_op[o] += shift
            else:
                at_op[nops] = pos - start
            prev = start
            if i < count - 1:
                buf[pos] = 10
                pos += 1
        elif want_smiles:
            keep[:] = False
            if _chirality(at, bt, nbr, orders, h, keep):
                pos = _write(ops, 0, ops.shape[1], tpl, tokens, at, nbr, text, orders, h, keep, buf, pos)
            if i < count - 1:
                buf[pos] = 10
                pos += 1
        if want_score:
            fc[:] = sc.base
            for g in range(col.shape[0] - 1):
                for j in range(12):
                    fc[j] += sc.table[j, col[g]]
            total = 0.0
            for j in range(12):
                total += WEIGHTS[j] * fc[j]
            scores[i] = total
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
def _template(tokens, at, nbr, text, orders, h, dyn_atom, dyn_bond):
    nt = tokens.shape[1]
    every = np.empty((2, nt), np.int64)
    every[0], every[1] = -1, np.arange(nt)
    tpl = np.empty(16 * nt + 16, np.uint8)
    ops = np.empty((2, 2 * nt + 1), np.int64)
    keep = np.zeros(at.shape[1], np.bool_)
    n = k = 0
    t = 0
    while t < nt:
        kind, a = tokens[0, t], tokens[1, t]
        if kind == ATOM and dyn_atom[a] or (kind == BOND or kind == RING_OPEN) and dyn_bond[a]:
            ops[0, k], ops[1, k] = -1, t
            k += 1
            t += 1
            continue
        # A run of tokens no tautomer changes
        end = t + 1
        while end < nt:
            kind, a = tokens[0, end], tokens[1, end]
            if kind == ATOM and dyn_atom[a] or (kind == BOND or kind == RING_OPEN) and dyn_bond[a]:
                break
            end += 1
        s = n
        n = _write(every, t, end, tpl, tokens, at, nbr, text, orders, h, keep, tpl, n)
        ops[0, k], ops[1, k] = s, n
        k += 1
        t = end
    return ops[:, :k].copy(), tpl[:max(n, 1)].copy()


@njit(cache=True, inline="always")
def _write(ops, lo, hi, tpl, tokens, at, nbr, text, orders, h, keep, buf, n):
    """Kekulé SMILES pieces lo..hi of one tautomer into buf from n; returns the new end."""
    for o in range(lo, hi):
        s = ops[0, o]
        if s >= 0:
            for i in range(s, ops[1, o]):
                buf[n] = tpl[i]
                n += 1
            continue
        t = ops[1, o]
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
        else:
            buf[n] = 40 if k == OPEN else 41 if k == CLOSE else 46
            n += 1
    return n
