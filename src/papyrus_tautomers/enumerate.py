"""Tautomer enumeration after Sayle & Delany (EuroMUG99)."""

from dataclasses import dataclass, field
from itertools import product
from math import comb, prod

import networkx as nx
import numpy as np
from rdkit import Chem

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
CHALCOGENS = {8, 16, 34, 52}
# Minimum number of tautomeric neighbours of a carbon donor
CARBON_DONOR = {"Never": None, "BondedToOneOrMoreTautomericAtom": 1, "BondedToTwoOrMoreTautomericAtoms": 2,
                "BondedToAcceptor(1_3)": None}
AMIDES = ("All", "Diamides", "None")

OTHER, DONOR, ACCEPTOR, HYBRID, CHARGE_DONOR, CHARGE_ACCEPTOR = range(6)
NODE_KIND = {DONOR: 0, ACCEPTOR: 0, CHARGE_ACCEPTOR: 1, CHARGE_DONOR: 1}  # 0: mobile H, 1: mobile charge
# Protonated nodes have only single bonds: an H donor with its H, or a neutral amine
UNASSIGNED, PROTONATED, DEPROTONATED = range(3)
RANK = "_bond_rank"


@dataclass
class TautomerResult:
    """Tautomers of one molecule, built lazily; a count of 1 means none were found."""
    count: int = 1
    failed: bool = False
    estimate: int = 1
    charge: bool = False  # charges move between tautomers
    generate: object = field(default=None, repr=False)
    solutions: list = field(default_factory=list, repr=False)  # per zone
    build: object = field(default=None, repr=False)  # tautomer from one solution per zone
    mol: object = field(default=None, repr=False)
    zone_atoms: list = field(default_factory=list, repr=False)

    def __iter__(self):
        return iter(()) if self.failed else self.generate()

    @property
    def tautomers(self):
        return list(self)

    def canonical(self, fragment=False):
        """Top scoring tautomer, ties broken by canonical SMILES; fragment scores each zone on its own."""
        if self.failed:
            return None
        if self.count < 2:
            return next(iter(self))
        first = [s[0] for s in self.solutions]
        if not fragment:
            return self._top_combined(first)
        combo = [sols[_best(self.build(first[:i] + [s] + first[i + 1:]) for s in sols)[1]]
                 for i, sols in enumerate(self.solutions)]
        return self.build(combo)

    def _top_combined(self, first, limit=2000):
        """Best tautomer without scoring every combination: zones over two bonds apart score independently."""
        from .score import score
        groups = _zone_groups(self.mol, self.zone_atoms, [len(s) > 1 for s in self.solutions])
        tops = []
        for group in groups:
            best, states = None, []
            for state in product(*(self.solutions[i] for i in group)):
                combo = list(first)
                for i, s in zip(group, state):
                    combo[i] = s
                value = score(self.build(combo))
                if best is None or value > best:
                    best, states = value, [state]
                elif value == best:
                    states.append(state)
            tops.append(states)
        combos = []
        if prod(len(t) for t in tops) <= limit:
            for choice in product(*tops):
                combo = list(first)
                for group, state in zip(groups, choice):
                    for i, s in zip(group, state):
                        combo[i] = s
                combos.append(combo)
            return _best(self.build(c) for c in combos)[0]
        # Too many ties to compare: settle one group at a time
        combo = list(first)
        for group, states in zip(groups, tops):
            options = []
            for state in states:
                trial = list(combo)
                for i, s in zip(group, state):
                    trial[i] = s
                options.append(trial)
            combo = options[_best(self.build(c) for c in options)[1]]
        return self.build(combo)


def _zone_groups(mol, zone_atoms, varied):
    """Varying zones joined when within two bonds of each other."""
    dist = Chem.GetDistanceMatrix(mol)
    idx = [i for i, v in enumerate(varied) if v]
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a, i in enumerate(idx):
        for j in idx[a + 1:]:
            if dist[np.ix_(list(zone_atoms[i]), list(zone_atoms[j]))].min() <= 2:
                parent[find(j)] = find(i)
    groups = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def _best(mols):
    """The top scoring molecule and its position, ties broken by the smallest canonical SMILES without stereo."""
    from .canon import canonical_smiles
    from .score import score
    best, tops = None, []
    for i, mol in enumerate(mols):
        value = score(mol)
        if best is None or value > best:
            best, tops = value, [(mol, i)]
        elif value == best:
            tops.append((mol, i))
    return tops[0] if len(tops) == 1 else min(tops, key=lambda t: canonical_smiles(t[0]))


@dataclass
class _Zone:
    atoms: set
    nodes: list
    kind: dict  # node -> 0 (mobile H) or 1 (mobile charge)
    bonds: dict  # bond index -> (atom, atom)
    adj: dict  # atom -> [(bond index, neighbour)]
    tokens: tuple  # number of protonated nodes of each kind
    double: set  # bonds double in the input
    rank: dict  # bond index -> position in the bond list
    kekule_input: bool


class _State:
    __slots__ = ("node", "bond", "tokens")

    def __init__(self, node, bond, tokens):
        self.node, self.bond, self.tokens = node, bond, tokens

    def copy(self):
        return _State(dict(self.node), dict(self.bond), list(self.tokens))


class TautomerEnumerator:
    """Enumerate tautomers of molecules and pick their canonical tautomer."""

    def __init__(self, max_tautomers=10000, estimate=True, carbon_donor="Never",
                 sp2_acceptors=False, amides="All", charges=False, isotopes=False):
        if carbon_donor not in CARBON_DONOR or amides not in AMIDES:
            raise ValueError("unknown option")
        self.max_tautomers = max_tautomers
        self.estimate = estimate
        self.carbon_donor = carbon_donor
        self.sp2_acceptors = sp2_acceptors
        self.amides = amides
        self.charges = charges
        self.isotopes = isotopes

    def enumerate(self, mol):
        mol = self._prepare(_rank_bonds(mol))
        types = self._atom_types(mol)
        if self.charges:
            if not _charges_balanced(mol, types):
                # No tautomers at all then
                return TautomerResult(generate=lambda: iter([mol]))
            _charge_types(mol, types)
        zones = self._zones(mol, types)
        result = TautomerResult(estimate=prod(_estimate(z) for z in zones))
        if self.max_tautomers and self.estimate and result.estimate > self.max_tautomers:
            result.failed = True
            return result
        solutions = [self._search(z) for z in zones]
        result.count = prod(len(s) for s in solutions)
        if self.max_tautomers and result.count > self.max_tautomers:
            result.failed = True
            return result
        result.charge = any(len({tuple(st for n, st in zip(z.nodes, s[0]) if z.kind[n]) for s in sols}) > 1
                            for z, sols in zip(zones, solutions))
        result.generate = lambda: (self._build(mol, types, zones, c) for c in _ordered(zones, solutions))
        result.solutions = solutions
        result.build = lambda combo: self._build(mol, types, zones, combo)
        result.mol, result.zone_atoms = mol, [z.atoms for z in zones]
        return result

    def _prepare(self, mol):
        mol = Chem.Mol(mol)
        if self.isotopes and any(a.GetAtomicNum() == 1 and a.GetIsotope() for a in mol.GetAtoms()):
            # Isotopic H move only from donors
            plain = Chem.Mol(mol)
            for atom in plain.GetAtoms():
                if atom.GetAtomicNum() == 1:
                    atom.SetIsotope(0)
            plain = _perceive(Chem.RemoveHs(plain, sanitize=False))
            heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
            donors = set(heavy)
            if len(heavy) == plain.GetNumAtoms():
                donors = {heavy[i] for i, t in self._atom_types(plain, acids=False).items() if t == DONOR}
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 1 and (not atom.GetDegree() or any(
                        n.GetIdx() in donors for n in atom.GetNeighbors())):
                    # The donor carries its isotopes along with the H it gives away
                    for n in atom.GetNeighbors():
                        isos = n.GetProp("_iso") + " " if n.HasProp("_iso") else ""
                        n.SetProp("_iso", isos + str(atom.GetIsotope()))
                    atom.SetIsotope(0)
        mol = Chem.RemoveHs(mol, sanitize=False)
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 7 and not atom.GetFormalCharge() and any(
                    b.GetBondType() == DOUBLE and b.GetOtherAtom(atom).GetAtomicNum() == 8 for b in atom.GetBonds()) \
                    and sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) == 5:
                atom.SetBoolProp("pentavalent", True)
        mol = _perceive(mol)
        # H counts only change on tautomeric nodes
        for atom in mol.GetAtoms():
            atom.SetNumExplicitHs(atom.GetTotalNumHs())
            atom.SetNoImplicit(True)
        return mol

    def _atom_types(self, mol, acids=True):
        types = {}
        for atom in mol.GetAtoms():
            types[atom.GetIdx()] = _atom_type(atom)
        # Carboxylic acids, carboxylates and C=C(OH)2 are not tautomerized, unless their H is an isotope
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 6 or not acids:
                continue
            oxygens = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8]
            if len(oxygens) == 2 and all(types[o.GetIdx()] != OTHER or o.GetFormalCharge() == -1 for o in oxygens) \
                    and not any(o.HasProp("_iso") and o.GetProp("_iso").strip("0 ") for o in oxygens):
                for idx in [o.GetIdx() for o in oxygens] + [atom.GetIdx()]:
                    types[idx] = OTHER
        for atom in mol.GetAtoms():
            i = atom.GetIdx()
            if types[i] != DONOR:
                continue
            # A donor needs a neighbour with a double bond, so NH2 of hydrazides and alkyl-NH stay put
            sp2 = sum(any(b.GetBondType() == DOUBLE for b in n.GetBonds()) for n in atom.GetNeighbors())
            if not sp2:
                types[i] = OTHER
            elif (atom.GetAtomicNum() == 7 and _is_amide_n(atom)
                  and (self.amides == "None" or (self.amides == "Diamides" and sp2 < 2))):
                types[i] = OTHER
        _freeze(mol, types)
        self._carbon_types(mol, types)
        return types

    def _carbon_types(self, mol, types):
        """sp3 carbon donors and sp2 acceptors (slide 26)."""
        # Neighbours that count: acceptors, sp2 atoms other than aromatic carbons, and non-amide NH
        tautomeric = set()
        for i, t in types.items():
            atom = mol.GetAtomWithIdx(i)
            if t in (ACCEPTOR, HYBRID) and not (atom.GetAtomicNum() == 6 and atom.GetBoolProp("aromatic")):
                tautomeric.add(i)
            elif t == DONOR and atom.GetAtomicNum() == 7 and not _is_amide_n(atom, types):
                tautomeric.add(i)
        acceptors = {i for i in tautomeric if types[i] == ACCEPTOR}
        arom = {a.GetIdx() for a in mol.GetAtoms() if a.GetBoolProp("aromatic")}
        if self.carbon_donor != "Never":
            for atom in mol.GetAtoms():
                if (atom.GetAtomicNum() != 6 or atom.GetFormalCharge() or not atom.GetTotalNumHs()
                        or any(b.GetBondType() != SINGLE for b in atom.GetBonds())):
                    continue
                nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
                if self.carbon_donor == "BondedToAcceptor(1_3)":
                    # C-X-acceptor with X outside aromatic rings, double bonded to it or sp2 itself
                    ok = any(m.GetIdx() in acceptors and n.GetIdx() not in arom
                             and (types.get(n.GetIdx()) in (ACCEPTOR, HYBRID)
                                  or mol.GetBondBetweenAtoms(n.GetIdx(), m.GetIdx()).GetBondType() == DOUBLE)
                             for n in atom.GetNeighbors() for m in n.GetNeighbors() if m.GetIdx() != atom.GetIdx())
                else:
                    ok = sum(n in tautomeric for n in nbrs) >= CARBON_DONOR[self.carbon_donor]
                if ok:
                    types[atom.GetIdx()] = DONOR
        if self.sp2_acceptors:
            for i, t in types.items():
                if t == HYBRID:
                    types[i] = ACCEPTOR

    @staticmethod
    def _zones(mol, types):
        graph = nx.Graph()
        graph.add_nodes_from(i for i, t in types.items() if t != OTHER)
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if types[a] != OTHER and types[b] != OTHER:
                graph.add_edge(a, b, idx=bond.GetIdx())
        zones = []
        for atoms in nx.connected_components(graph):
            # Searched in input atom order
            nodes = sorted(a for a in atoms if types[a] in NODE_KIND)
            kind = {a: NODE_KIND[types[a]] for a in nodes}
            tokens = (sum(types[a] == DONOR for a in nodes), sum(types[a] == CHARGE_ACCEPTOR for a in nodes))
            sizes = (sum(k == 0 for k in kind.values()), sum(k == 1 for k in kind.values()))
            if not any(0 < t < s for t, s in zip(tokens, sizes)):
                continue
            sub = graph.subgraph(atoms)
            bonds = {d["idx"]: (a, b) for a, b, d in sub.edges(data=True)}
            adj = {a: [(d["idx"], b) for b, d in sub[a].items()] for a in atoms}
            double = {b for b in bonds if mol.GetBondWithIdx(b).GetBondType() == DOUBLE}
            rank = {b: mol.GetBondWithIdx(b).GetIntProp(RANK) if mol.GetBondWithIdx(b).HasProp(RANK) else b
                    for b in bonds}
            zones.append(_Zone(set(atoms), nodes, kind, bonds, adj, tokens, double, rank,
                               mol.GetBoolProp("_kekule_input")))
        return zones

    def _search(self, zone):
        """Depth-first search over protonation states (slides 16-19); returns (node states, bond orders)."""
        state = _State({n: UNASSIGNED for n in zone.nodes}, {b: 0 for b in zone.bonds}, list(zone.tokens))
        found = []
        if _propagate(zone, state, list(zone.atoms)):
            self._descend(zone, state, found, set())
        return found

    def _descend(self, zone, state, found, seen):
        node, free = None, [0, 0]
        for n in zone.nodes:
            if state.node[n] == UNASSIGNED:
                node = node if node is not None else n
                free[zone.kind[n]] += 1
        if node is None:
            key = tuple(state.node[n] for n in zone.nodes)
            if any(state.tokens) or key in seen or _kekule(zone, state) is None:
                return
            seen.add(key)
            # Bonds as settled by the node states alone, without the branched double bonds
            plain = _State(dict(state.node), {b: 0 for b in zone.bonds}, [0, 0])
            # A Kekulé input keeps its double bonds where it can; aromatic input gets its own Kekulé form
            leaf = _kekule if zone.kekule_input else _first_kekule
            bonds = leaf(zone, plain) if _propagate(zone, plain, list(zone.atoms)) else None
            bonds = bonds or _kekule(zone, state)
            found.append((key, tuple(bonds[b] for b in zone.bonds)))
            return
        if free[0] < state.tokens[0] or free[1] < state.tokens[1]:
            return
        kind = zone.kind[node]
        for choice in (PROTONATED, DEPROTONATED):
            if choice == PROTONATED and not state.tokens[kind]:
                continue
            child = state.copy()
            child.node[node] = choice
            if choice == PROTONATED:
                child.tokens[kind] -= 1
            open_bonds = [(b, n) for b, n in zone.adj[node] if child.bond[b] == 0]
            if choice == PROTONATED or len(open_bonds) < 2:
                if _propagate(zone, child, [node]):
                    self._descend(zone, child, found, seen)
                continue
            # Also branches on the acceptor's double bond, in its bond list order, and drops repeats
            for b, n in sorted(open_bonds, key=lambda bn: zone.rank[bn[0]]):
                grand = child.copy()
                grand.bond[b] = 2
                if _propagate(zone, grand, [node, n]):
                    self._descend(zone, grand, found, seen)

    def _build(self, mol, types, zones, combo):
        rw = Chem.RWMol(mol)
        isotopes = {a.GetIdx(): [int(i) for i in a.GetProp("_iso").split()] for a in mol.GetAtoms()
                    if a.HasProp("_iso")}
        for zone, (nodes, bonds) in zip(zones, combo):
            for idx, order in zip(zone.bonds, bonds):
                bond = rw.GetBondWithIdx(idx)
                new = DOUBLE if order == 2 else SINGLE
                if bond.GetBondType() != new:
                    bond.SetBondType(new)
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
            for atom_idx, s in zip(zone.nodes, nodes):
                atom = rw.GetAtomWithIdx(atom_idx)
                if zone.kind[atom_idx]:
                    atom.SetFormalCharge(0 if s == PROTONATED else 1)
                    continue
                oxide = _oxide(atom) if atom.HasProp("pentavalent") else None
                if oxide is not None:
                    if s == PROTONATED:
                        # An N-oxide drawn as N(=O) has no room for an H
                        atom.SetFormalCharge(0)
                        oxide.SetFormalCharge(0)
                        rw.GetBondBetweenAtoms(atom_idx, oxide.GetIdx()).SetBondType(DOUBLE)
                    continue
                hs = atom.GetTotalNumHs() - (types[atom_idx] == DONOR) + (s == PROTONATED)
                atom.SetNoImplicit(True)
                atom.SetNumExplicitHs(hs)
            _move_isotopes(rw, types, zone, nodes, isotopes)
        out = rw.GetMol()
        sanitize(out)
        if out.GetNumConformers() and not out.GetConformer().Is3D():
            _stereo_from_coords(out)
        else:
            Chem.AssignStereochemistry(out, cleanIt=True, force=True)
        return _add_isotopes(out, isotopes) if any(isotopes.values()) else out


def _move_isotopes(rw, types, zone, nodes, isotopes):
    """Hand the H that donors give away, isotopes first, to newly protonated atoms in atom order."""
    lost = [a for a, s in zip(zone.nodes, nodes) if not zone.kind[a] and types[a] == DONOR and s != PROTONATED]
    gained = [a for a, s in zip(zone.nodes, nodes) if not zone.kind[a] and types[a] != DONOR and s == PROTONATED]
    tokens = []
    for a in lost:
        isos = isotopes.get(a, [])
        tokens.append(isos.pop(isos.index(max(isos))) if isos else 0)
    for a, iso in zip(gained, tokens):
        if iso:
            isotopes.setdefault(a, []).append(iso)


def _add_isotopes(mol, isotopes):
    """Isotopic H as explicit atoms, placed on their heavy atom."""
    rw = Chem.RWMol(mol)
    conf = rw.GetConformer() if rw.GetNumConformers() else None
    for idx, isos in isotopes.items():
        atom = rw.GetAtomWithIdx(idx)
        for iso in isos:
            if not iso:
                continue
            h = Chem.Atom(1)
            h.SetIsotope(iso)
            hi = rw.AddAtom(h)
            rw.AddBond(idx, hi, SINGLE)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
            if conf is not None:
                conf.SetAtomPosition(hi, conf.GetAtomPosition(idx))
    out = rw.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def _stereo_from_coords(mol):
    """E/Z of double bonds from 2D coordinates, for SD input; 'either' bonds stay unset."""
    for bond in mol.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
        if bond.GetBondType() == DOUBLE:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.DetectBondStereochemistry(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for bond in mol.GetBonds():
        if (bond.GetBondType() == DOUBLE and bond.HasProp("_MolFileBondStereo")
                and bond.GetIntProp("_MolFileBondStereo") == 3):
            bond.SetStereo(Chem.BondStereo.STEREONONE)


def _oxide(atom):
    """The O- of an N-oxide N+, else None."""
    if atom.GetAtomicNum() != 7 or atom.GetFormalCharge() != 1:
        return None
    return next((n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8 and n.GetFormalCharge() == -1), None)


def _charge_type(atom):
    """Charge donor R=N+(R)R or charge acceptor R-N(R)R, else None."""
    if atom.GetAtomicNum() != 7 or atom.GetTotalNumHs() or atom.GetDegree() != 3:
        return None
    bonds = [b.GetBondType() for b in atom.GetBonds()]
    if not atom.GetFormalCharge() and all(b == SINGLE for b in bonds):
        return CHARGE_ACCEPTOR
    if atom.GetFormalCharge() == 1 and bonds.count(DOUBLE) == 1 and SINGLE in bonds and _oxide(atom) is None:
        return CHARGE_DONOR
    return None


def _charge_nodes(mol, types):
    """Tautomeric N+ and the R-N(R)R next to an sp2 atom."""
    nodes = {}
    for atom in mol.GetAtoms():
        kind = _charge_type(atom)
        if kind == CHARGE_DONOR and types[atom.GetIdx()] != OTHER or kind == CHARGE_ACCEPTOR and any(
                types[n.GetIdx()] in (ACCEPTOR, HYBRID) for n in atom.GetNeighbors()):
            nodes[atom.GetIdx()] = kind
    return nodes


def _charge_types(mol, types):
    """Turn N+ and R-N(R)R into charge nodes when the molecule holds both."""
    nodes = _charge_nodes(mol, types)
    if len(set(nodes.values())) == 2:
        types.update(nodes)


def _charges_balanced(mol, types):
    """Whether each zone has as many charge donors as acceptors, bar zones of acceptors without mobile H."""
    nodes = _charge_nodes(mol, types)
    if len(set(nodes.values())) < 2:
        return True
    live = {i for i, t in types.items() if t != OTHER} | set(nodes)
    graph = nx.Graph()
    graph.add_nodes_from(live)
    graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
                         if b.GetBeginAtomIdx() in live and b.GetEndAtomIdx() in live)
    for atoms in nx.connected_components(graph):
        kinds = [nodes.get(a) for a in atoms]
        donors, acceptors = kinds.count(CHARGE_DONOR), kinds.count(CHARGE_ACCEPTOR)
        h = [types[a] for a in atoms if types[a] in (DONOR, ACCEPTOR)]
        if donors != acceptors and (donors or 0 < h.count(DONOR) < len(h)):
            return False
    return True


def _perceive(mol):
    """Sanitize and Kekulize, marking ring atoms aromatic."""
    orders = None if any(b.GetIsAromatic() for b in mol.GetBonds()) else [b.GetBondType() for b in mol.GetBonds()]
    sanitize(mol)
    keep = _onium_systems(mol) if orders else set()
    Chem.Kekulize(mol, clearAromaticFlags=True)
    mol.SetBoolProp("_kekule_input", orders is not None)
    # Onium ring systems keep the Kekulé form of the input
    for idx in keep:
        mol.GetBondWithIdx(idx).SetBondType(orders[idx])
    aromatic = aromatic_atoms(mol)
    for atom in mol.GetAtoms():
        atom.SetBoolProp("aromatic", atom.GetIdx() in aromatic)
    return mol


def aromatic_atoms(kek):
    """Aromatic atoms of a Kekulé form: no exocyclic double bonds, nor fused into them."""
    rw = Chem.RWMol(kek)
    for b in rw.GetBonds():
        a, c = b.GetBeginAtom(), b.GetEndAtom()
        if b.GetBondType() == DOUBLE and a.IsInRing() != c.IsInRing():
            b.SetBondType(SINGLE)
            for x in (a, c):
                x.SetNoImplicit(True)
                x.SetNumExplicitHs(x.GetTotalNumHs() + 1)
    rw.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(rw, Chem.SANITIZE_SYMMRINGS | Chem.SANITIZE_SETAROMATICITY, catchErrors=True)
    candidates = {a.GetIdx() for a in rw.GetAtoms() if a.GetIsAromatic()} | _five_rings(kek)
    partner = {}
    for b in kek.GetBonds():
        if b.GetBondType() == DOUBLE:
            partner[b.GetBeginAtomIdx()] = b.GetEndAtomIdx()
            partner[b.GetEndAtomIdx()] = b.GetBeginAtomIdx()
    rings = [set(r) for r in kek.GetRingInfo().AtomRings() if set(r) <= candidates]
    while True:
        atoms = set().union(*rings) if rings else set()
        keep = [r for r in rings if all(a not in partner or partner[a] in atoms for a in r)]
        if len(keep) == len(rings):
            return atoms
        rings = keep


def _five_rings(kek):
    """Furans, thiophenes and pyrroles of a Kekulé form, which RDKit misses when a macrocycle bridges them."""
    atoms = set()
    for ring in kek.GetRingInfo().AtomRings():
        if len(ring) != 5:
            continue
        doubles = [[b for b in kek.GetAtomWithIdx(a).GetBonds() if b.GetBondType() == DOUBLE] for a in ring]
        if any(len(d) > 1 or d and d[0].GetOtherAtomIdx(a) not in ring for a, d in zip(ring, doubles)):
            continue
        plain = [kek.GetAtomWithIdx(a) for a, d in zip(ring, doubles) if not d]
        if len(plain) == 1 and plain[0].GetAtomicNum() in (7, 8, 16, 34) and not plain[0].GetFormalCharge():
            atoms.update(ring)
    return atoms


def _onium_systems(mol):
    """Aromatic bonds of the ring systems that hold a positively charged chalcogen."""
    graph = nx.Graph()
    graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), {"idx": b.GetIdx()})
                         for b in mol.GetBonds() if b.GetIsAromatic())
    bonds = set()
    for atoms in nx.connected_components(graph):
        if any(mol.GetAtomWithIdx(a).GetAtomicNum() in CHALCOGENS and mol.GetAtomWithIdx(a).GetFormalCharge() > 0
               for a in atoms):
            bonds.update(d["idx"] for _, _, d in graph.subgraph(atoms).edges(data=True))
    return bonds


def _freeze(mol, types):
    """An atom double bonded to a non-tautomeric atom cannot change."""
    changed = True
    while changed:
        changed = False
        for bond in mol.GetBonds():
            if bond.GetBondType() != DOUBLE:
                continue
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (types[a] == OTHER) != (types[b] == OTHER):
                types[a] = types[b] = OTHER
                changed = True


def _estimate(zone):
    """Upper bound on the zone's tautomers: ways to place its tokens."""
    return prod(comb(sum(k == kind for k in zone.kind.values()), t) for kind, t in enumerate(zone.tokens))


def _rank_bonds(mol):
    """Bond order as in the SD file, or from SMILES with ring closures at their closing digit."""
    mol = Chem.Mol(mol)
    tree = mol.GetNumAtoms() - len(Chem.GetMolFrags(mol))
    for bond in mol.GetBonds():
        if mol.GetNumConformers():
            rank = bond.GetIdx()
        else:
            rank = 2 * max(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) + (bond.GetIdx() >= tree)
        bond.SetIntProp(RANK, rank)
    return mol


def _ordered(zones, solutions):
    """Combinations of zone solutions; the zone holding the lowest numbered atom varies fastest."""
    seq = sorted(range(len(zones)), key=lambda i: -min(zones[i].atoms))
    for combo in product(*(solutions[i] for i in seq)):
        out = [None] * len(zones)
        for i, sol in zip(seq, combo):
            out[i] = sol
        yield out


def sanitize(mol):
    """Sanitize, skipping valence checks for molecules RDKit rejects (e.g. metal complexes)."""
    try:
        Chem.SanitizeMol(mol)
    except Chem.rdchem.MolSanitizeException:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES)
    return mol


def mol_from_smiles(smiles):
    """Parse SMILES, falling back to partial sanitization."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is not None:
            try:
                sanitize(mol)
            except Exception:
                return None
    return mol


def _atom_type(atom):
    """Donor, acceptor or sp2 hybridized type of slides 5 and 6."""
    bonds = [b.GetBondType() for b in atom.GetBonds()]
    if any(b not in (SINGLE, DOUBLE) for b in bonds):
        return OTHER
    ndouble = bonds.count(DOUBLE)
    z, charge, hs = atom.GetAtomicNum(), atom.GetFormalCharge(), atom.GetTotalNumHs()
    if z == 7:
        if charge == 0 and ndouble == 0 and hs:
            return DONOR
        if charge == 0 and ndouble == 1 and atom.GetDegree() + hs <= 2:
            return ACCEPTOR
        if charge == 1 and ndouble == 1:
            return HYBRID
    elif z in CHALCOGENS:
        # Oxygens of nitro groups and N-oxides are not tautomeric, those of nitric acid are
        if charge or atom.GetDegree() != 1 or any(
                n.GetFormalCharge() and not (n.GetAtomicNum() == 7 and _all_oxygens(n))
                for n in atom.GetNeighbors()):
            return OTHER
        if ndouble == 0 and hs:
            return DONOR
        if ndouble == 1:
            return ACCEPTOR
    elif z == 6 and ndouble == 1 and abs(atom.GetFormalCharge()) <= 1:
        return HYBRID
    return OTHER




def _is_amide_n(atom, types=None):
    """N on a C=O carbon; with types, carbons of acids left out of tautomerism do not count."""
    return any(n.GetAtomicNum() == 6 and (types is None or types[n.GetIdx()] != OTHER) and any(
        b.GetBondType() == DOUBLE and b.GetOtherAtom(n).GetAtomicNum() == 8 for b in n.GetBonds())
        for n in atom.GetNeighbors())


def _all_oxygens(atom):
    return all(n.GetAtomicNum() == 8 for n in atom.GetNeighbors())


def _propagate(zone, state, queue):
    """Apply the assignment rules of slide 19; False on contradiction."""
    while queue:
        a = queue.pop()
        node = state.node.get(a)
        bonds = zone.adj[a]
        doubles = sum(state.bond[b] == 2 for b, _ in bonds)
        free = [(b, n) for b, n in bonds if state.bond[b] == 0]
        if node == UNASSIGNED:
            if doubles:
                state.node[a] = node = DEPROTONATED
            elif not free:
                state.node[a] = node = PROTONATED
                state.tokens[zone.kind[a]] -= 1
                if state.tokens[zone.kind[a]] < 0:
                    return False
            else:
                continue
        if node == PROTONATED:
            if doubles:
                return False
            for b, n in free:
                state.bond[b] = 1
                queue.append(n)
            continue
        if doubles > 1:
            return False
        if doubles == 1:
            for b, n in free:
                state.bond[b] = 1
                queue.append(n)
        elif len(free) == 1:
            b, n = free[0]
            state.bond[b] = 2
            queue.append(n)
        elif not free:
            return False
    return True


def _first_kekule(zone, state):
    """First Kekulé form found trying open bonds in bond order, double before single."""
    b = min((b for b in zone.bonds if state.bond[b] == 0), key=lambda b: zone.rank[b], default=None)
    if b is None:
        return dict(state.bond)
    for order in (2, 1):
        child = state.copy()
        child.bond[b] = order
        if _propagate(zone, child, list(zone.bonds[b])):
            bonds = _first_kekule(zone, child)
            if bonds:
                return bonds
    return None


def _kekule(zone, state):
    """Bond orders completing a Kekulé form of the zone, or None."""
    need = {a for a in zone.atoms
            if state.node.get(a, DEPROTONATED) == DEPROTONATED
            and not any(state.bond[b] == 2 for b, _ in zone.adj[a])}
    candidates = [(b, u, v) for b, (u, v) in zone.bonds.items() if state.bond[b] == 0 and u in need and v in need]
    bonds = {b: o or 1 for b, o in state.bond.items()}
    # Double bonds of the input covering every atom are the best matching
    kept = [(b, u, v) for b, u, v in candidates if b in zone.double]
    if 2 * len(kept) == len(need):
        for b, _, _ in kept:
            bonds[b] = 2
        return bonds
    graph = nx.Graph()
    graph.add_nodes_from(need)
    for b, u, v in candidates:
        # Prefer the double bonds of the input
        graph.add_edge(u, v, idx=b, weight=1 + (b in zone.double))
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    if 2 * len(matching) != len(need):
        return None
    for u, v in matching:
        bonds[graph[u][v]["idx"]] = 2
    return bonds
