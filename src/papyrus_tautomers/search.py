"""Compiled kernels for the depth-first search over one zone."""

from collections import namedtuple

import numpy as np
from numba import njit, types
from numba.typed import Dict, List

# Atom states in the search
FREE, DON, ACC, SP2 = 0, 1, 2, 3

# Zone in arrays: atoms and bonds renumbered from 0, atoms in input order, bonds in output order.
# The search state is one int8 array: atom states, then bond orders (0 open), then the donor and acceptor counts.
ZoneArrays = namedtuple("ZoneArrays", "na nb c0 quota0 quota1 max_to_try start adj_bond adj_nbr single "
                                      "is_node double sites charged charge_donors")


def zone_arrays(zone, types_, max_to_try=0):
    """A zone of the enumerator as arrays for the kernels."""
    atoms = sorted(zone.atoms)
    local = {a: i for i, a in enumerate(atoms)}
    bonds = list(zone.bonds)
    bond_local = {b: i for i, b in enumerate(bonds)}
    start, adj_bond, adj_nbr = [0], [], []
    for a in atoms:
        for b, n in sorted(zone.adj[a], key=lambda bn: zone.rank[bn[0]]):
            adj_bond.append(bond_local[b])
            adj_nbr.append(local[n])
        start.append(len(adj_bond))
    sites = [local[a] for a in zone.nodes]
    donors = sum(types_[a] in (1, 4) for a in zone.nodes)
    kind = zone.kind
    single = [bool(kind.get(u) and kind.get(v)) for u, v in (zone.bonds[b] for b in bonds)]
    na, nb = len(atoms), len(bonds)
    return ZoneArrays(
        na, nb, na + nb, donors, len(sites) - donors, max_to_try,
        np.array(start, np.int64), np.array(adj_bond, np.int64), np.array(adj_nbr, np.int64),
        np.array(single, np.bool_), np.array([a in kind for a in atoms], np.bool_),
        np.array([b in zone.double for b in bonds], np.bool_), np.array(sites, np.int64),
        np.array([local[a] for a in zone.nodes if kind[a]], np.int64), sum(types_[a] == 4 for a in zone.nodes))


def search(z):
    """Site states (1 protonated, 2 not) and zone bond orders of each tautomer, in search order."""
    return _run(z, np.zeros(z.na + z.nb + 2, np.int8))


@njit(cache=True)
def _run(z, st):
    ctx = np.zeros(1, np.int64)
    seen = Dict.empty(types.int64, types.int64)
    keys = List.empty_list(types.int8[::1])
    out_keys = List.empty_list(types.int8[::1])
    out_bonds = List.empty_list(types.int8[::1])
    _descend(st, z, ctx, seen, keys, out_keys, out_bonds)
    k = np.empty((len(out_keys), z.sites.shape[0]), np.int8)
    b = np.empty((len(out_keys), z.nb), np.int8)
    for i in range(len(out_keys)):
        k[i] = out_keys[i]
        b[i] = out_bonds[i]
    return k, b


@njit(cache=True)
def _set(st, off, b, order):
    cur = st[off + b]
    if cur == order:
        return True
    if cur:
        return False
    st[off + b] = order
    return True


@njit(cache=True)
def _has_double(st, z, a):
    for j in range(z.start[a], z.start[a + 1]):
        if st[z.na + z.adj_bond[j]] == 2:
            return True
    return False


@njit(cache=True)
def _double(st, z, b):
    return not z.single[b] and _set(st, z.na, b, 2)


@njit(cache=True)
def _donor(st, z, a):
    if st[a] == DON:
        return True
    if st[a] != FREE or st[z.c0] == z.quota0:
        return False
    for j in range(z.start[a], z.start[a + 1]):
        if not _set(st, z.na, z.adj_bond[j], 1):
            return False
    st[a] = DON
    st[z.c0] += 1
    return True


@njit(cache=True)
def _acceptor(st, z, a, k):
    if st[a] == ACC:
        return k >= 0 and st[z.na + z.adj_bond[z.start[a] + k]] == 2
    if st[a] != FREE or st[z.c0 + 1] == z.quota1:
        return False
    if k >= 0:
        for j in range(z.start[a], z.start[a + 1]):
            b = z.adj_bond[j]
            if j - z.start[a] == k:
                n = z.adj_nbr[j]
                for i in range(z.start[n], z.start[n + 1]):
                    c = z.adj_bond[i]
                    if c != b and st[z.na + c] == 2:
                        return False
                if not _double(st, z, b):
                    return False
            elif not _set(st, z.na, b, 1):
                return False
    st[a] = ACC
    st[z.c0 + 1] += 1
    return True


@njit(cache=True)
def _stopped(z, ctx):
    return 0 < z.max_to_try <= ctx[0]


@njit(cache=True)
def _spread(st, z, a, ctx):
    """Assign the neighbours of a that the bonds now force, depth first."""
    if _stopped(z, ctx):
        return False
    # Explicit stack in place of recursion: atom and its next neighbour
    stack_a = np.empty(z.na + 1, np.int64)
    stack_j = np.empty(z.na + 1, np.int64)
    stack_a[0], stack_j[0], top = a, z.start[a], 1
    while top:
        a, j = stack_a[top - 1], stack_j[top - 1]
        if j == z.start[a + 1]:
            top -= 1
            continue
        stack_j[top - 1] = j + 1
        x = z.adj_nbr[j]
        if st[x] != FREE:
            continue
        double, n_open, ob, on = 0, 0, -1, -1
        for i in range(z.start[x], z.start[x + 1]):
            o = st[z.na + z.adj_bond[i]]
            if o == 2:
                double += 1
            elif o == 0:
                n_open += 1
                if ob < 0:
                    ob, on = z.adj_bond[i], z.adj_nbr[i]
        if not z.is_node[x]:
            if z.start[x] == z.start[x + 1]:
                return False
            if n_open == 1 and not double:
                if _has_double(st, z, on) or not _double(st, z, ob):
                    return False
            elif n_open and double == 1 or n_open == 1:
                for i in range(z.start[x], z.start[x + 1]):
                    b = z.adj_bond[i]
                    if st[z.na + b] == 0 and not _set(st, z.na, b, 1):
                        return False
            elif not n_open:
                if double != 1:
                    return False
                st[x] = SP2
                continue
            else:
                continue
            st[x] = SP2
        elif not n_open and not double:
            if not _donor(st, z, x):
                return False
        elif not n_open and double == 1:
            if not _acceptor(st, z, x, -1):
                return False
        elif n_open == 1 and double == 1:
            if not (_set(st, z.na, ob, 1) and _acceptor(st, z, x, -1)):
                return False
        else:
            continue
        stack_a[top], stack_j[top] = x, z.start[x]
        top += 1
    return True


@njit(cache=True)
def _first_free(st, z):
    for i in range(z.na):
        if st[i] == FREE:
            return i
    return -1


@njit(cache=True)
def _kekule(st, z, ctx):
    """First Kekulé form for the sp2 atoms left, lowest atom first, bonds in list order; empty if none."""
    a = _first_free(st, z)
    if a < 0:
        return st
    # Explicit stack in place of recursion: state, its first free atom and the next bond to make double
    states = List()
    states.append(st)
    atoms, ks = [a], [0]
    while len(atoms):
        s, a, k = states[-1], atoms[-1], ks[-1]
        if k == z.start[a + 1] - z.start[a]:
            states.pop()
            atoms.pop()
            ks.pop()
            continue
        ks[-1] = k + 1
        child = s.copy()
        if _has_double(child, z, z.adj_nbr[z.start[a] + k]):
            continue
        ok = True
        for j in range(z.start[a], z.start[a + 1]):
            b = z.adj_bond[j]
            if not (_double(child, z, b) if j - z.start[a] == k else _set(child, z.na, b, 1)):
                ok = False
                break
        if not ok:
            continue
        child[a] = SP2
        if _spread(child, z, a, ctx):
            nxt = _first_free(child, z)
            if nxt < 0:
                return child
            states.append(child)
            atoms.append(nxt)
            ks.append(0)
    return st[:0]


@njit(cache=True)
def _leaf(st, z, ctx, seen, keys, out_keys, out_bonds):
    ctx[0] += 1
    ns = z.sites.shape[0]
    key = np.empty(ns, np.int8)
    h = np.int64(1469598103934665603)
    for i in range(ns):
        key[i] = 1 if st[z.sites[i]] == DON else 2
        h = (h ^ key[i]) * np.int64(1099511628211)
    # Exact keys behind the hash; a pattern counts as seen even if its bonds then fail
    while h in seen:
        if np.array_equal(keys[seen[h]], key):
            return
        h += 1
    seen[h] = len(keys)
    keys.append(key)
    done = _kekule(st, z, ctx)
    if not done.shape[0]:
        return
    bonds = np.empty(z.nb, np.int8)
    for b in range(z.nb):
        o = done[z.na + b]
        bonds[b] = o if o else (2 if z.double[b] else 1)
    if z.charged.shape[0]:
        n = 0
        for a in z.charged:
            for j in range(z.start[a], z.start[a + 1]):
                if bonds[z.adj_bond[j]] == 2:
                    n += 1
                    break
        if n != z.charge_donors:
            return
    out_keys.append(key)
    out_bonds.append(bonds)


@njit(cache=True)
def _descend(st, z, ctx, seen, keys, out_keys, out_bonds):
    """Each site protonated first, then deprotonated over each of its bonds; leaves in depth-first order."""
    ns = z.sites.shape[0]
    if ns == 0:
        _leaf(st, z, ctx, seen, keys, out_keys, out_bonds)
        return
    # Explicit stack in place of recursion: state at each depth and the next choice there (-1 protonated)
    states = List()
    states.append(st)
    ks = [-1]
    while len(ks):
        depth = len(ks) - 1
        s, k, site = states[-1], ks[-1], z.sites[depth]
        if k == z.start[site + 1] - z.start[site]:
            states.pop()
            ks.pop()
            continue
        if _stopped(z, ctx):
            return
        ks[-1] = k + 1
        child = s.copy()
        ok = _donor(child, z, site) if k < 0 else _acceptor(child, z, site, k)
        if ok and _spread(child, z, site, ctx):
            if depth + 1 == ns:
                _leaf(child, z, ctx, seen, keys, out_keys, out_bonds)
            else:
                states.append(child)
                ks.append(-1)
