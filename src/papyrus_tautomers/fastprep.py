"""Atom types and zones in compiled kernels, from arrays read off the input or a prepared molecule."""

from collections import namedtuple
from operator import methodcaller

import numpy as np
from numba import njit
from rdkit import Chem

from .aromaticity import RANK, atoms_of, bonds_of

NON_PLAIN = Chem.MolFromSmarts("*!-;!=;!#*")
AROMATIC_ATOM = Chem.MolFromSmarts("a")
PLAIN, AROMATIC, UNKNOWN = range(3)  # read; aromatic or otherwise rejected; to read through RDKit
CHIRAL_TAGS = {Chem.ChiralType.CHI_UNSPECIFIED: 0, Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
               Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 2}
Z, Q, H, RAD, ISO, MAP, CHI = range(7)
OTHER, DONOR, ACCEPTOR, HYBRID = range(4)
AMIDES = {"All": 0, "Diamides": 1, "None": 2}
WIDE = 1 << 21  # isotopes and map numbers past this go the slow way
_rank = methodcaller("GetIntProp", RANK)

# Atom rows, bond ends, orders and ranks of a molecule with heavy atoms and plain bonds only
Arrays = namedtuple("Arrays", "atoms a0 a1 order rank")
# Per zone (rows of meta: offset in data, atoms, bonds, sites, donors, lowest atom): the search arguments in data,
# and the zone's atoms, bonds and sites as molecule indices
Zones = namedtuple("Zones", "meta data atoms atom_off bonds bond_off nodes node_off")
OFF, NA, NB, NS, DONORS, LOW = range(6)


def extract(mol, atoms=None, bonds=None):
    """Arrays of a prepared molecule, or None unless all its atoms are heavy and its bonds single, double or triple."""
    n = mol.GetNumAtoms()
    if mol.GetNumHeavyAtoms() != n or mol.HasSubstructMatch(NON_PLAIN):
        return None
    if atoms is None:
        atoms, bonds = atoms_of(mol), bonds_of(mol)
    at = np.array([list(map(Chem.Atom.GetAtomicNum, atoms)), list(map(Chem.Atom.GetFormalCharge, atoms)),
                   list(map(Chem.Atom.GetTotalNumHs, atoms)), list(map(Chem.Atom.GetNumRadicalElectrons, atoms)),
                   list(map(Chem.Atom.GetIsotope, atoms)), list(map(Chem.Atom.GetAtomMapNum, atoms)),
                   [CHIRAL_TAGS.get(t, 3) for t in map(Chem.Atom.GetChiralTag, atoms)]], np.int64).reshape(7, n)
    if n and (at[ISO].max() >= WIDE or at[MAP].max() >= WIDE):
        return None
    i64 = lambda x: np.array(x, np.int64)  # noqa: E731
    return Arrays(at, i64(list(map(Chem.Bond.GetBeginAtomIdx, bonds))), i64(list(map(Chem.Bond.GetEndAtomIdx, bonds))),
                  i64(list(map(Chem.Bond.GetBondTypeAsDouble, bonds))), i64(list(map(_rank, bonds))))


def read(mol):
    """Arrays and the pickle of an input molecule that preparing would only strip of H atoms, else None.

    That is a Kekulé molecule without conformers, with plain bonds and valid valences.
    """
    if mol.GetNumConformers():
        return None
    try:
        mol.UpdatePropertyCache(strict=True)
    except Chem.rdchem.MolSanitizeException:
        return None
    binary = mol.ToBinary()
    status, at, a0, a1, order, rank = _parse(np.frombuffer(binary, np.uint8), _N_OUTER, _VALENCES)
    if status == PLAIN:
        return Arrays(at, a0, a1, order, rank), binary
    if status == AROMATIC:
        return None
    mol = Chem.Mol(mol)
    Chem.AssignRadicals(mol)
    if mol.HasSubstructMatch(NON_PLAIN) or mol.HasSubstructMatch(AROMATIC_ATOM):
        return None
    binary = mol.ToBinary()
    at, a0, a1, order = _getters(mol)
    if (at[Z] == 1).any():
        ok, at, a0, a1, order, rank = _strip_h(at, a0, a1, order)
        if not ok:
            mol = Chem.Mol(binary)
            heavy = Chem.RemoveHs(mol, sanitize=False)
            if heavy.GetNumHeavyAtoms() != heavy.GetNumAtoms():
                return None
            heavy.UpdatePropertyCache(strict=False)
            Chem.AssignRadicals(heavy)
            rank = _heavy_ranks(np.array(list(map(Chem.Atom.GetAtomicNum, atoms_of(mol))), np.int64),
                                np.array(list(map(Chem.Bond.GetBeginAtomIdx, bonds_of(mol))), np.int64),
                                np.array(list(map(Chem.Bond.GetEndAtomIdx, bonds_of(mol))), np.int64))
            at, a0, a1, order = _getters(heavy)
    else:
        rank = _ranks(at.shape[1], a0, a1)
    n = at.shape[1]
    if not _plain(at, a0, a1, order) or len(rank) != len(a0) or n and (
            at[ISO].max() >= WIDE or at[MAP].max() >= WIDE):
        return None
    return Arrays(at, a0, a1, order, rank), binary


@njit(cache=True)
def _parse(buf, outer, valences):
    """read on the pickle alone: PLAIN with the arrays, AROMATIC to reject, or UNKNOWN to go through RDKit."""
    status, at, ex, a0, a1, order = _unpickle(buf)
    rank = np.zeros(0, np.int64)
    if status != PLAIN:
        return status, at, a0, a1, order, rank
    if not _no_radicals(at, ex, a0, a1, order, outer, valences):
        return UNKNOWN, at, a0, a1, order, rank
    if (at[Z] == 1).any():
        ok, at, a0, a1, order, rank = _strip_h(at, a0, a1, order)
        if not ok:
            return UNKNOWN, at, a0, a1, order, rank
    else:
        rank = _ranks(at.shape[1], a0, a1)
    if not _plain(at, a0, a1, order) or at.shape[1] and (at[ISO].max() >= WIDE or at[MAP].max() >= WIDE):
        return AROMATIC, at, a0, a1, order, rank
    return PLAIN, at, a0, a1, order, rank


def _element_tables():
    pt = Chem.GetPeriodicTable()
    outer, valences = np.zeros(119, np.int64), np.full((119, 8), -99, np.int64)
    for z in range(1, 119):
        outer[z] = pt.GetNOuterElecs(z)
        vals = list(pt.GetValenceList(z))[:8]
        valences[z, :len(vals)] = vals
    return outer, valences


_N_OUTER, _VALENCES = _element_tables()


@njit(cache=True)
def _no_radicals(at, ex, a0, a1, order, outer, valences):
    """Whether RDKit's radical assignment leaves every atom as it is."""
    v = ex[1].copy()
    for b in range(a0.shape[0]):
        v[a0[b]] += order[b]
        v[a1[b]] += order[b]
    for a in range(at.shape[1]):
        z, q = at[Z, a], at[Q, a]
        # Only atoms with no implicit H and no radicals get some
        if not ex[0, a] or at[RAD, a] or z == 0:
            continue
        if z > 118 or valences[z, 0] == -1 and valences[z, 1] == -99:
            return False
        nr = (2 if z <= 2 else 8) - outer[z] - v[a] + q
        if nr < 0:
            nr = 0
            if valences[z, 1] != -99:
                for val in valences[z]:
                    if val != -99 and val - v[a] + q >= 0:
                        nr = val - v[a] + q
                        break
        if outer[z] - v[a] - q >= 0:
            nr = min(nr, outer[z] - v[a] - q)
        if nr:
            return False
    return True


def _getters(mol):
    """Atom rows, bond ends and orders through RDKit's getters."""
    atoms, bonds = atoms_of(mol), bonds_of(mol)
    n = len(atoms)
    at = np.array([list(map(Chem.Atom.GetAtomicNum, atoms)), list(map(Chem.Atom.GetFormalCharge, atoms)),
                   list(map(Chem.Atom.GetTotalNumHs, atoms)), list(map(Chem.Atom.GetNumRadicalElectrons, atoms)),
                   list(map(Chem.Atom.GetIsotope, atoms)), list(map(Chem.Atom.GetAtomMapNum, atoms)),
                   [CHIRAL_TAGS.get(t, 3) for t in map(Chem.Atom.GetChiralTag, atoms)]], np.int64).reshape(7, n)
    i64 = lambda x: np.array(x, np.int64)  # noqa: E731
    return (at, i64(list(map(Chem.Bond.GetBeginAtomIdx, bonds))), i64(list(map(Chem.Bond.GetEndAtomIdx, bonds))),
            i64(list(map(Chem.Bond.GetBondTypeAsDouble, bonds))))


@njit(cache=True)
def _int(buf, i):
    return np.int64(buf[i]) | np.int64(buf[i + 1]) << 8 | np.int64(buf[i + 2]) << 16 | np.int64(buf[i + 3]) << 24


@njit(cache=True)
def _unpickle(buf):
    """Status, atom rows, no-implicit flags and explicit H counts, bond ends and orders from RDKit's pickle."""
    none = (np.zeros((7, 0), np.int64), np.zeros((2, 0), np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64),
            np.zeros(0, np.int64))
    if buf.shape[0] < 30 or _int(buf, 0) != 0xDEADBEEF or _int(buf, 4) != 0 or _int(buf, 8) != 16:
        return (UNKNOWN,) + none
    n, m = _int(buf, 20), _int(buf, 24)
    wide = n > 255 or m > 255
    if buf[28] != 0x80 or buf[29] != 1:
        return (UNKNOWN,) + none
    at, ex = np.zeros((7, n), np.int64), np.zeros((2, n), np.int64)
    i = 30
    for a in range(n):
        if i + 6 > buf.shape[0]:
            return (UNKNOWN,) + none
        at[Z, a] = buf[i]
        flags = buf[i + 1]
        if flags & 0x40:
            return (AROMATIC,) + none
        # Query, dummy label or monomer info
        if flags & 0x16:
            return (UNKNOWN,) + none
        ex[0, a] = flags & 0x20 != 0
        props = _int(buf, i + 2)
        i += 6
        if props & ~0x1FE:
            return (UNKNOWN,) + none
        if props & 0x2:
            q = np.int64(buf[i])
            at[Q, a] = q - 256 if q > 127 else q
            i += 1
        if props & 0x4:
            at[CHI, a] = buf[i] if buf[i] <= 2 else 3
            i += 1
        if props & 0x8:
            i += 1
        if props & 0x10:
            at[H, a] += buf[i]
            ex[1, a] = buf[i]
            i += 1
        if props & 0x20:
            i += 1
        if props & 0x40:
            at[H, a] += buf[i]
            i += 1
        if props & 0x80:
            at[RAD, a] = buf[i]
            i += 1
        if props & 0x100:
            at[ISO, a] = _int(buf, i)
            i += 4
        if flags & 0x8:
            if buf[i] != 24:
                return (UNKNOWN,) + none
            if buf[i + 1] == 255:
                at[MAP, a] = _int(buf, i + 2)
                i += 6
            else:
                at[MAP, a] = buf[i + 1]
                i += 2
    if i >= buf.shape[0] or buf[i] != 11:
        return (UNKNOWN,) + none
    i += 1
    a0, a1, order = np.empty(m, np.int64), np.empty(m, np.int64), np.ones(m, np.int64)
    for b in range(m):
        if i + (9 if wide else 3) > buf.shape[0]:
            return (UNKNOWN,) + none
        if wide:
            a0[b], a1[b] = _int(buf, i), _int(buf, i + 4)
            i += 8
        else:
            a0[b], a1[b] = buf[i], buf[i + 1]
            i += 2
        flags = buf[i]
        i += 1
        if flags & 0x40:
            return (AROMATIC,) + none
        # Query or end points
        if flags & 0x11:
            return (UNKNOWN,) + none
        if flags & 0x8:
            if buf[i] != 2 and buf[i] != 3:
                return (AROMATIC,) + none
            order[b] = buf[i]
            i += 1
        if flags & 0x4:
            i += 1
        if flags & 0x2:
            k = buf[i + 1]
            i += 2 + k * (4 if wide else 1)
    return PLAIN, at, ex, a0, a1, order


@njit(cache=True)
def _strip_h(at, a0, a1, order):
    """Rows, bonds and ranks without H atoms, where RDKit would remove them all and change nothing else."""
    n, m = at.shape[1], a0.shape[0]
    hs, deg = np.zeros(n, np.int64), np.zeros(n, np.int64)
    fail = False
    for b in range(m):
        u, v = a0[b], a1[b]
        deg[u] += 1
        deg[v] += 1
        hu, hv = at[Z, u] == 1, at[Z, v] == 1
        if hu and hv or (hu or hv) and order[b] != 1:
            fail = True
        elif hu:
            hs[v] += 1
        elif hv:
            hs[u] += 1
    for a in range(n):
        if at[Z, a] == 1 and (deg[a] != 1 or at[Q, a] or at[ISO, a] or at[MAP, a] or at[RAD, a] or at[CHI, a]):
            fail = True
        # Removing an H can turn a stereocentre
        if hs[a] and at[CHI, a]:
            fail = True
    keep = at[Z] != 1
    new = np.cumsum(keep) - 1
    out = at[:, keep].copy()
    out[H] += hs[keep]
    kb = np.empty(m, np.bool_)
    for b in range(m):
        kb[b] = keep[a0[b]] and keep[a1[b]]
    rank = _ranks(n, a0, a1)[kb]
    return not fail, out, new[a0[kb]], new[a1[kb]], order[kb], rank


@njit(cache=True)
def _plain(at, a0, a1, order):
    """Whether sanitizing leaves the elements as they are."""
    valence = at[H].copy()
    for b in range(a0.shape[0]):
        valence[a0[b]] += order[b]
        valence[a1[b]] += order[b]
    for a in range(at.shape[1]):
        z = at[Z, a]
        if not (z == 6 or z == 7 or z == 8 or z == 15 or z == 16 or z == 9 or z == 17 or z == 35 or z == 53
                or z == 5 or z == 14 or z == 34):
            return False
        if (z == 9 or z == 17 or z == 35 or z == 53) and valence[a] > 1:
            return False
    return True


@njit(cache=True)
def _ranks(n, a0, a1):
    """Bond ranks of SMILES input: ring closures at their closing digit."""
    m = a0.shape[0]
    parent = np.arange(n)
    frags = n
    for b in range(m):
        x, y = a0[b], a1[b]
        while parent[x] != x:
            x = parent[x]
        while parent[y] != y:
            y = parent[y]
        if x != y:
            parent[max(x, y)] = min(x, y)
            frags -= 1
    tree = n - frags
    rank = np.empty(m, np.int64)
    for b in range(m):
        rank[b] = 2 * max(a0[b], a1[b]) + (b >= tree)
    return rank


@njit(cache=True)
def _heavy_ranks(z, a0, a1):
    """_ranks of the bonds between heavy atoms."""
    rank = _ranks(z.shape[0], a0, a1)
    keep = np.empty(a0.shape[0], np.bool_)
    for b in range(a0.shape[0]):
        keep[b] = z[a0[b]] != 1 and z[a1[b]] != 1
    return rank[keep]


def types_and_zones(arr, amides, sp2_acceptors):
    """Atom types and zones of the arrays."""
    out = _types_and_zones(arr.atoms, arr.a0, arr.a1, arr.order, arr.rank, AMIDES[amides], sp2_acceptors)
    return out[0], Zones(*out[1:])


@njit(cache=True)
def _types_and_zones(atoms, a0, a1, order, rank, amides, sp2_acceptors):
    types = _types(atoms, a0, a1, order, amides, sp2_acceptors)
    return (types,) + _zones(atoms.shape[1], a0, a1, order, rank, types)


@njit(cache=True)
def _csr(n, a0, a1):
    """Bonds and neighbours of each atom, in bond order."""
    m = a0.shape[0]
    start = np.zeros(n + 1, np.int64)
    for b in range(m):
        start[a0[b] + 1] += 1
        start[a1[b] + 1] += 1
    for a in range(n):
        start[a + 1] += start[a]
    fill = start[:n].copy()
    nb_bond, nb_atom = np.empty(2 * m, np.int64), np.empty(2 * m, np.int64)
    for b in range(m):
        u, v = a0[b], a1[b]
        nb_bond[fill[u]], nb_atom[fill[u]] = b, v
        fill[u] += 1
        nb_bond[fill[v]], nb_atom[fill[v]] = b, u
        fill[v] += 1
    return start, nb_bond, nb_atom


@njit(cache=True)
def _types(at, a0, a1, order, amides, sp2_acceptors):
    """Atom types as TautomerEnumerator._atom_types gives them with no carbon donors."""
    n = at.shape[1]
    start, nb_bond, nb_atom = _csr(n, a0, a1)
    nd, ns, nt = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for b in range(a0.shape[0]):
        for a in (a0[b], a1[b]):
            if order[b] == 1:
                ns[a] += 1
            elif order[b] == 2:
                nd[a] += 1
            else:
                nt[a] += 1
    types = np.zeros(n, np.int64)
    for a in range(n):
        if nt[a]:
            continue
        z, q, hs, deg = at[Z, a], at[Q, a], at[H, a], start[a + 1] - start[a]
        t = OTHER
        if z == 7:
            if q == 0 and nd[a] == 0 and hs:
                t = DONOR
            elif q == 0 and nd[a] == 1 and deg + hs <= 2:
                t = ACCEPTOR
            elif q == 1 and nd[a] == 1 and ns[a] + hs == 2:
                t = HYBRID
        elif z == 8 or z == 16 or z == 34 or z == 52:
            # Oxygens of nitro groups and N-oxides are not tautomeric, those of nitric acid are
            ok = q == 0 and deg == 1
            for j in range(start[a], start[a + 1]):
                y = nb_atom[j]
                if ok and at[Q, y]:
                    oxygens = at[Z, y] == 7
                    for i in range(start[y], start[y + 1]):
                        if at[Z, nb_atom[i]] != 8:
                            oxygens = False
                    if not oxygens:
                        ok = False
            if ok:
                if nd[a] == 0 and hs:
                    t = DONOR
                elif nd[a] == 1:
                    t = ACCEPTOR
        elif z == 6 and nd[a] == 1:
            want = 1 if abs(q) == 1 else 2 if q == 0 else -1
            if ns[a] + hs == want:
                t = HYBRID
        types[a] = t
    # Carbons with two terminal O are not tautomerized
    for a in range(n):
        if at[Z, a] != 6:
            continue
        n_o, ok = 0, True
        for j in range(start[a], start[a + 1]):
            y = nb_atom[j]
            if at[Z, y] == 8 and start[y + 1] - start[y] == 1:
                n_o += 1
                if types[y] == OTHER and at[Q, y] != -1:
                    ok = False
        if n_o == 2 and ok:
            types[a] = OTHER
            for j in range(start[a], start[a + 1]):
                y = nb_atom[j]
                if at[Z, y] == 8 and start[y + 1] - start[y] == 1:
                    types[y] = OTHER
    for a in range(n):
        if types[a] != DONOR:
            continue
        # A donor needs a neighbour with a double bond, so NH2 of hydrazides and alkyl-NH stay put
        sp2 = 0
        for j in range(start[a], start[a + 1]):
            sp2 += nd[nb_atom[j]] > 0
        if not sp2:
            types[a] = OTHER
        elif amides == 2 or amides == 1 and sp2 < 2:
            if at[Z, a] == 7:
                # N on a carbon with exactly one terminal O and a C=O
                amide = False
                for j in range(start[a], start[a + 1]):
                    c = nb_atom[j]
                    if at[Z, c] != 6:
                        continue
                    n_o, dbl_o = 0, False
                    for i in range(start[c], start[c + 1]):
                        y = nb_atom[i]
                        if at[Z, y] == 8:
                            n_o += start[y + 1] - start[y] == 1
                            dbl_o |= order[nb_bond[i]] == 2
                    amide |= n_o == 1 and dbl_o
                if amide:
                    types[a] = OTHER
    # An atom double bonded to a non-tautomeric atom cannot change
    changed = True
    while changed:
        changed = False
        for b in range(a0.shape[0]):
            if order[b] == 2 and (types[a0[b]] == OTHER) != (types[a1[b]] == OTHER):
                types[a0[b]] = types[a1[b]] = OTHER
                changed = True
    if sp2_acceptors:
        for a in range(n):
            if types[a] == HYBRID:
                types[a] = ACCEPTOR
    return types


@njit(cache=True)
def _zones(n, a0, a1, order, rank, types):
    """Zones with sites to move H between, as TautomerEnumerator._zones and search.zone_arrays give them."""
    m = a0.shape[0]
    # Bonds between tautomeric atoms, in bond order
    start = np.zeros(n + 1, np.int64)
    for b in range(m):
        if types[a0[b]] != OTHER and types[a1[b]] != OTHER:
            start[a0[b] + 1] += 1
            start[a1[b] + 1] += 1
    for a in range(n):
        start[a + 1] += start[a]
    fill = start[:n].copy()
    nb_bond, nb_atom = np.empty(start[n], np.int64), np.empty(start[n], np.int64)
    for b in range(m):
        u, v = a0[b], a1[b]
        if types[u] != OTHER and types[v] != OTHER:
            nb_bond[fill[u]], nb_atom[fill[u]] = b, v
            fill[u] += 1
            nb_bond[fill[v]], nb_atom[fill[v]] = b, u
            fill[v] += 1
    comp = np.full(n, -1, np.int64)
    stack = np.empty(n, np.int64)
    local = np.empty(n, np.int64)
    bond_local = np.empty(m, np.int64)
    meta = np.empty((n, 6), np.int64)
    data = np.empty(4 * n + 6 * m + 1, np.int64)
    z_atoms, z_bonds, z_nodes = np.empty(n, np.int64), np.empty(m, np.int64), np.empty(n, np.int64)
    atom_off, bond_off, node_off = np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64), np.zeros(n + 1, np.int64)
    members = np.empty(n, np.int64)
    k = pos = 0
    for root in range(n):
        if types[root] == OTHER or comp[root] >= 0:
            continue
        comp[root] = root
        stack[0], top, size = root, 1, 0
        while top:
            top -= 1
            a = stack[top]
            members[size] = a
            size += 1
            for j in range(start[a], start[a + 1]):
                y = nb_atom[j]
                if comp[y] < 0:
                    comp[y] = root
                    stack[top] = y
                    top += 1
        members[:size].sort()
        n_nodes = donors = 0
        for i in range(size):
            t = types[members[i]]
            n_nodes += t == DONOR or t == ACCEPTOR
            donors += t == DONOR
        if not 0 < donors < n_nodes:
            continue
        # Each bond from its lower atom, in bond order
        ao, bo, no = atom_off[k], bond_off[k], node_off[k]
        nb = 0
        for i in range(size):
            a = members[i]
            local[a] = i
            z_atoms[ao + i] = a
            for j in range(start[a], start[a + 1]):
                if nb_atom[j] > a:
                    bond_local[nb_bond[j]] = nb
                    z_bonds[bo + nb] = nb_bond[j]
                    nb += 1
        ns = 0
        for i in range(size):
            t = types[members[i]]
            if t == DONOR or t == ACCEPTOR:
                z_nodes[no + ns] = members[i]
                ns += 1
        atom_off[k + 1], bond_off[k + 1], node_off[k + 1] = ao + size, bo + nb, no + ns
        meta[k, OFF], meta[k, NA], meta[k, NB], meta[k, NS] = pos, size, nb, ns
        meta[k, DONORS], meta[k, LOW] = donors, members[0]
        # Neighbours of each atom by rank, ties in bond order
        ab, an = pos + size + 1, pos + size + 1 + 2 * nb
        data[pos] = 0
        e = 0
        for i in range(size):
            a = members[i]
            lo = e
            for j in range(start[a], start[a + 1]):
                b, y = nb_bond[j], nb_atom[j]
                c = e
                while c > lo and rank[z_bonds[bo + data[ab + c - 1]]] > rank[b]:
                    data[ab + c], data[an + c] = data[ab + c - 1], data[an + c - 1]
                    c -= 1
                data[ab + c], data[an + c] = bond_local[b], local[y]
                e += 1
            data[pos + i + 1] = e
        sg = an + 2 * nb
        for b in range(nb):
            data[sg + b] = 0
        nd = sg + nb
        for i in range(size):
            t = types[members[i]]
            data[nd + i] = t == DONOR or t == ACCEPTOR
        dbl = nd + size
        for b in range(nb):
            data[dbl + b] = order[z_bonds[bo + b]] == 2
        si = dbl + nb
        for s in range(ns):
            data[si + s] = local[z_nodes[no + s]]
        pos = si + ns
        k += 1
    return (meta[:k].copy(), data[:pos].copy(), z_atoms[:atom_off[k]].copy(), atom_off[:k + 1].copy(),
            z_bonds[:bond_off[k]].copy(), bond_off[:k + 1].copy(), z_nodes[:node_off[k]].copy(),
            node_off[:k + 1].copy())
