"""Compiled kernel for the depth-first search over one zone."""

import numpy as np
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic
from numba.typed import Dict

# Atom states in the search
FREE, DON, ACC, SP2 = 0, 1, 2, 3
FNV, PRIME = 1469598103934665603, 1099511628211

# A zone is one int64 array: per atom the offset of its neighbours (start), then per neighbour its bond and atom,
# then single-only bonds, node atoms, input double bonds, sites and charged atoms. Atoms are renumbered from 0 in
# input order and bonds in output order. A search state is one int8 row: atom states, bond orders (0 open), then the
# donor and acceptor counts.


def zone_arrays(zone, types_, max_to_try=0):
    """A zone of the enumerator as the arguments of search."""
    atoms = sorted(zone.atoms)
    local = {a: i for i, a in enumerate(atoms)}
    bonds = list(zone.bonds)
    bond_local = {b: i for i, b in enumerate(bonds)}
    start, adj_bond, adj_nbr = [0], [], []
    rank = zone.rank
    for a in atoms:
        for b, n in sorted(zone.adj[a], key=lambda bn: rank[bn[0]]):
            adj_bond.append(bond_local[b])
            adj_nbr.append(local[n])
        start.append(len(adj_bond))
    kind = zone.kind
    sites = [local[a] for a in zone.nodes]
    charged = [local[a] for a in zone.nodes if kind[a]]
    donors = sum(types_[a] in (1, 4) for a in zone.nodes)
    single = [bool(kind.get(u) and kind.get(v)) for u, v in (zone.bonds[b] for b in bonds)]
    data = (start + adj_bond + adj_nbr + single + [a in kind for a in atoms] + [b in zone.double for b in bonds]
            + sites + charged)
    return (np.array(data, np.int64), len(atoms), len(bonds), len(sites), len(charged), donors, len(sites) - donors,
            max_to_try, sum(types_[a] == 4 for a in zone.nodes))


def search(zd, na, nb, ns, nc, quota0, quota1, max_to_try, charge_donors):
    """Site states (1 protonated, 2 not) and zone bond orders of each tautomer, in search order."""
    return _run(zd, na, nb, ns, nc, quota0, quota1, max_to_try, charge_donors)


@intrinsic
def _row_copy(typingctx, m, src, dst):
    """Copy row src of a C-contiguous 2D int8 array onto row dst."""
    def codegen(context, builder, sig, args):
        a = context.make_array(sig.args[0])(context, builder, args[0])
        width = builder.extract_value(a.shape, 1)
        p = builder.gep(a.data, [builder.mul(args[2], width)])
        q = builder.gep(a.data, [builder.mul(args[1], width)])
        cgutils.raw_memcpy(builder, p, q, width, 1)
        return context.get_dummy_value()
    return types.void(m, src, dst), codegen


@njit(cache=True)
def search_zones(data, meta, max_to_try):
    """search over every zone of the compiled path, as flat site states and bond orders with their offsets."""
    nz = meta.shape[0]
    keys, bonds = [], []
    count = np.empty(nz, np.int64)
    key_off, bond_off = np.zeros(nz + 1, np.int64), np.zeros(nz + 1, np.int64)
    for k in range(nz):
        off, na, nb, ns, donors = meta[k, 0], meta[k, 1], meta[k, 2], meta[k, 3], meta[k, 4]
        end = meta[k + 1, 0] if k + 1 < nz else data.shape[0]
        kk, bb = _run(data[off:end], na, nb, ns, 0, donors, ns - donors, max_to_try, 0)
        keys.append(kk)
        bonds.append(bb)
        count[k] = kk.shape[0]
        key_off[k + 1] = key_off[k] + kk.size
        bond_off[k + 1] = bond_off[k] + bb.size
    flat_k, flat_b = np.empty(key_off[nz], np.int64), np.empty(bond_off[nz], np.int64)
    for k in range(nz):
        flat_k[key_off[k]:key_off[k + 1]] = keys[k].ravel()
        flat_b[bond_off[k]:bond_off[k + 1]] = bonds[k].ravel()
    return flat_k, key_off, flat_b, bond_off, count


@njit(cache=True)
def _spread(s, zd, na, nb, q0, q1, a, stk):
    """Assign the neighbours of a that the bonds now force, depth first."""
    ab, an, sg, nd = na + 1, na + 1 + 2 * nb, na + 1 + 4 * nb, na + 1 + 5 * nb
    c0 = na + nb
    stk[0, 0], stk[1, 0], top = a, zd[a], 1
    while top:
        a, j = stk[0, top - 1], stk[1, top - 1]
        if j == zd[a + 1]:
            top -= 1
            continue
        stk[1, top - 1] = j + 1
        x = zd[an + j]
        if s[x] != FREE:
            continue
        double, n_open, ob, on = 0, 0, -1, -1
        for i in range(zd[x], zd[x + 1]):
            o = s[na + zd[ab + i]]
            if o == 2:
                double += 1
            elif o == 0:
                n_open += 1
                if ob < 0:
                    ob, on = zd[ab + i], zd[an + i]
        if not zd[nd + x]:
            if zd[x] == zd[x + 1]:
                return False
            if n_open == 1 and not double:
                for i in range(zd[on], zd[on + 1]):
                    if s[na + zd[ab + i]] == 2:
                        return False
                if zd[sg + ob] or s[na + ob] == 1:
                    return False
                s[na + ob] = 2
            elif n_open and double == 1 or n_open == 1:
                for i in range(zd[x], zd[x + 1]):
                    if s[na + zd[ab + i]] == 0:
                        s[na + zd[ab + i]] = 1
            elif not n_open:
                if double != 1:
                    return False
                s[x] = SP2
                continue
            else:
                continue
            s[x] = SP2
        elif not n_open and not double:
            # All bonds single already
            if s[c0] == q0:
                return False
            s[x] = DON
            s[c0] += 1
        elif not n_open and double == 1 or n_open == 1 and double == 1:
            if s[c0 + 1] == q1:
                return False
            if n_open:
                s[na + ob] = 1
            s[x] = ACC
            s[c0 + 1] += 1
        else:
            continue
        stk[0, top], stk[1, top] = x, zd[x]
        top += 1
    return True


@njit(cache=True)
def _place(s, zd, na, nb, q0, q1, a, k):
    """Protonate site a (k < 0) or deprotonate it over its k-th bond."""
    ab, an, sg = na + 1, na + 1 + 2 * nb, na + 1 + 4 * nb
    c0 = na + nb
    if k < 0:
        if s[a] == DON:
            return True
        if s[a] != FREE or s[c0] == q0:
            return False
        for j in range(zd[a], zd[a + 1]):
            if s[na + zd[ab + j]] == 2:
                return False
            s[na + zd[ab + j]] = 1
        s[a] = DON
        s[c0] += 1
        return True
    if s[a] == ACC:
        return s[na + zd[ab + zd[a] + k]] == 2
    if s[a] != FREE or s[c0 + 1] == q1:
        return False
    for j in range(zd[a], zd[a + 1]):
        b = zd[ab + j]
        if j - zd[a] == k:
            n = zd[an + j]
            for i in range(zd[n], zd[n + 1]):
                if zd[ab + i] != b and s[na + zd[ab + i]] == 2:
                    return False
            if zd[sg + b] or s[na + b] == 1:
                return False
            s[na + b] = 2
        elif s[na + b] == 2:
            return False
        else:
            s[na + b] = 1
    s[a] = ACC
    s[c0 + 1] += 1
    return True


@njit(cache=True)
def _kekule(c, zd, na, nb, q0, q1, K, stk, stopped):
    """Row of K with the first Kekulé form for the sp2 atoms left, lowest atom first, bonds in list order.

    -2 when nothing is left to assign, -1 when there is no such form.
    """
    ab, an, sg = na + 1, na + 1 + 2 * nb, na + 1 + 4 * nb
    a = -1
    for i in range(na):
        if c[i] == FREE:
            a = i
            break
    if a < 0:
        return -2
    K[0] = c
    stk[2, 0], stk[3, 0], top = a, 0, 0
    while top >= 0:
        a, k = stk[2, top], stk[3, top]
        if k == zd[a + 1] - zd[a]:
            top -= 1
            continue
        stk[3, top] = k + 1
        child = K[top + 1]
        _row_copy(K, top, top + 1)
        n = zd[an + zd[a] + k]
        ok = True
        for i in range(zd[n], zd[n + 1]):
            if child[na + zd[ab + i]] == 2:
                ok = False
                break
        if not ok:
            continue
        for j in range(zd[a], zd[a + 1]):
            b = zd[ab + j]
            if j - zd[a] == k:
                if zd[sg + b] or child[na + b] == 1:
                    ok = False
                    break
                child[na + b] = 2
            elif child[na + b] == 2:
                ok = False
                break
            else:
                child[na + b] = 1
        if not ok:
            continue
        child[a] = SP2
        if not stopped and _spread(child, zd, na, nb, q0, q1, a, stk):
            nxt = -1
            for i in range(na):
                if child[i] == FREE:
                    nxt = i
                    break
            if nxt < 0:
                return top + 1
            top += 1
            stk[2, top], stk[3, top] = nxt, 0
    return -1


@njit(cache=True)
def _run(zd, na, nb, ns, nc, q0, q1, max_to_try, charge_donors):
    w = na + nb + 2
    ab, si = na + 1, na + 1 + 5 * nb + na + nb
    dbl = si - nb
    S = np.zeros((ns + 1, w), np.int8)
    K = np.empty((na + 2, w), np.int8)
    stk = np.empty((4, na + 2), np.int64)
    ks = np.empty(ns + 1, np.int64)
    key = np.empty(ns, np.int8)
    seen = Dict.empty(types.int64, types.int64)
    cap = 16
    all_keys = np.empty((cap, ns), np.int8)
    out_k = np.empty((cap, ns), np.int8)
    out_b = np.empty((cap, nb), np.int8)
    n_keys, n_out, leaves = 0, 0, 0
    depth, ks[0] = 0, -1
    leaf = ns == 0
    while True:
        if leaf:
            leaf = False
            c = S[depth + 1] if ns else S[0]
            leaves += 1
            h = np.int64(FNV)
            for i in range(ns):
                key[i] = 1 if c[zd[si + i]] == DON else 2
                h = (h ^ key[i]) * np.int64(PRIME)
            # Exact keys behind the hash; a pattern counts as seen even if its bonds then fail
            found = False
            while h in seen:
                if (all_keys[seen[h]] == key).all():
                    found = True
                    break
                h += 1
            if not found:
                seen[h] = n_keys
                if n_keys == all_keys.shape[0]:
                    grown = np.empty((2 * n_keys, ns), np.int8)
                    grown[:n_keys] = all_keys
                    all_keys = grown
                all_keys[n_keys] = key
                n_keys += 1
                r = _kekule(c, zd, na, nb, q0, q1, K, stk, 0 < max_to_try <= leaves)
                if r != -1:
                    done = c if r == -2 else K[r]
                    if n_out == out_k.shape[0]:
                        gk = np.empty((2 * n_out, ns), np.int8)
                        gb = np.empty((2 * n_out, nb), np.int8)
                        gk[:n_out] = out_k
                        gb[:n_out] = out_b
                        out_k, out_b = gk, gb
                    for b in range(nb):
                        o = done[na + b]
                        out_b[n_out, b] = o if o else (2 if zd[dbl + b] else 1)
                    ok = True
                    if nc:
                        n = 0
                        for i in range(nc):
                            a = zd[si + ns + i]
                            for j in range(zd[a], zd[a + 1]):
                                if out_b[n_out, zd[ab + j]] == 2:
                                    n += 1
                                    break
                        ok = n == charge_donors
                    if ok:
                        out_k[n_out] = key
                        n_out += 1
        if not ns or depth < 0:
            break
        site, k = zd[si + depth], ks[depth]
        if k == zd[site + 1] - zd[site]:
            depth -= 1
            continue
        if 0 < max_to_try <= leaves:
            break
        ks[depth] = k + 1
        child = S[depth + 1]
        _row_copy(S, depth, depth + 1)
        if _place(child, zd, na, nb, q0, q1, site, k) and not 0 < max_to_try <= leaves \
                and _spread(child, zd, na, nb, q0, q1, site, stk):
            if depth + 1 == ns:
                leaf = True
            else:
                depth += 1
                ks[depth] = -1
    return out_k[:n_out].copy(), out_b[:n_out].copy()
