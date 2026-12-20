"""Tautomer enumeration after Sayle & Delany (EuroMUG99)."""

from dataclasses import dataclass, field
from itertools import product
from math import comb, prod

import networkx as nx
from rdkit import Chem

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
CHALCOGENS = {8, 16, 34, 52}
# Node ordering by element (slide 14): N < Te < Se < S < O
ELEMENT_RANK = {7: 0, 52: 1, 34: 2, 16: 3, 8: 4}

OTHER, DONOR, ACCEPTOR, HYBRID = range(4)
UNASSIGNED, PROTONATED, DEPROTONATED = range(3)


@dataclass
class TautomerResult:
    """Tautomers of one molecule; a single tautomer means none were found."""
    tautomers: list = field(default_factory=list)
    failed: bool = False
    estimate: int = 1

    @property
    def count(self):
        return len(self.tautomers)


@dataclass
class _Zone:
    atoms: set
    nodes: list
    bonds: dict  # bond index -> (atom, atom)
    adj: dict  # atom -> [(bond index, neighbour)]
    hydrogens: int
    double: set  # bonds double in the input


class _State:
    __slots__ = ("node", "bond", "h")

    def __init__(self, node, bond, h):
        self.node, self.bond, self.h = node, bond, h

    def copy(self):
        return _State(dict(self.node), dict(self.bond), self.h)


class TautomerEnumerator:
    """Enumerate tautomers of molecules and pick their canonical tautomer."""

    def __init__(self, max_tautomers=10000, estimate=True, carbon_donor="Never",
                 sp2_acceptors=False, amides="All", charges=False, isotopes=False):
        if carbon_donor != "Never" or sp2_acceptors or amides != "All" or charges:
            raise NotImplementedError("only the defaults of the Papyrus pipeline are supported")
        self.max_tautomers = max_tautomers
        self.estimate = estimate
        self.isotopes = isotopes

    def enumerate(self, mol):
        mol = self._prepare(mol)
        types = self._atom_types(mol)
        zones = self._zones(mol, types)
        result = TautomerResult(estimate=prod(comb(len(z.nodes), z.hydrogens) for z in zones))
        if self.max_tautomers and self.estimate and result.estimate > self.max_tautomers:
            result.failed = True
            return result
        solutions = [self._search(z) for z in zones]
        if self.max_tautomers and prod(len(s) for s in solutions) > self.max_tautomers:
            result.failed = True
            return result
        order = self._node_order(mol, [n for z in zones for n in z.nodes])
        combos = sorted(product(*solutions), key=lambda c: tuple(self._state_of(c, n) for n in order))
        result.tautomers = [self._build(mol, types, zones, c) for c in combos] or [mol]
        return result

    def _prepare(self, mol):
        mol = Chem.Mol(mol)
        if self.isotopes:
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 1:
                    atom.SetIsotope(0)
        mol = Chem.RemoveHs(mol, sanitize=False)
        sanitize(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        return mol

    @staticmethod
    def _atom_types(mol):
        types = {}
        for atom in mol.GetAtoms():
            types[atom.GetIdx()] = _atom_type(atom)
        # Carboxylic acids and carboxylates are not tautomerized
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 6:
                continue
            oxygens = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8]
            if (len(oxygens) == 2 and any(types[o.GetIdx()] == ACCEPTOR for o in oxygens)
                    and any(types[o.GetIdx()] == DONOR or o.GetFormalCharge() == -1 for o in oxygens)):
                for idx in [o.GetIdx() for o in oxygens] + [atom.GetIdx()]:
                    types[idx] = OTHER
        # A donor needs a neighbour with a double bond, so NH2 of hydrazides and alkyl-NH stay put
        for atom in mol.GetAtoms():
            if types[atom.GetIdx()] == DONOR and not any(
                    b.GetBondType() == DOUBLE for n in atom.GetNeighbors() for b in n.GetBonds()):
                types[atom.GetIdx()] = OTHER
        # An atom double bonded to a non-tautomeric atom cannot change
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
        return types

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
            nodes = [a for a in atoms if types[a] in (DONOR, ACCEPTOR)]
            donors = sum(types[a] == DONOR for a in nodes)
            if not donors or donors == len(nodes):
                continue
            sub = graph.subgraph(atoms)
            bonds = {d["idx"]: (a, b) for a, b, d in sub.edges(data=True)}
            adj = {a: [(d["idx"], b) for b, d in sub[a].items()] for a in atoms}
            double = {b for b in bonds if mol.GetBondWithIdx(b).GetBondType() == DOUBLE}
            zones.append(_Zone(set(atoms), nodes, bonds, adj, donors, double))
        return zones

    @staticmethod
    def _node_order(mol, nodes):
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
        return sorted(nodes, key=lambda a: (ELEMENT_RANK[mol.GetAtomWithIdx(a).GetAtomicNum()], ranks[a]))

    @staticmethod
    def _state_of(combo, atom):
        for nodes, _ in combo:
            if atom in nodes:
                return 0 if nodes[atom] == PROTONATED else 1
        raise KeyError(atom)

    def _search(self, zone):
        """Depth-first search over protonation states (slides 16-19); returns (node states, bond orders)."""
        state = _State({n: UNASSIGNED for n in zone.nodes}, {b: 0 for b in zone.bonds}, zone.hydrogens)
        found = []
        if _propagate(zone, state, list(zone.atoms)):
            self._descend(zone, state, found)
        return found

    def _descend(self, zone, state, found):
        node = next((n for n in zone.nodes if state.node[n] == UNASSIGNED), None)
        if node is None:
            bonds = _kekule(zone, state) if state.h == 0 else None
            if bonds is not None:
                found.append((dict(state.node), bonds))
            return
        if sum(s == UNASSIGNED for s in state.node.values()) < state.h:
            return
        for choice in (PROTONATED, DEPROTONATED):
            if choice == PROTONATED and state.h == 0:
                continue
            child = state.copy()
            child.node[node] = choice
            if choice == PROTONATED:
                child.h -= 1
            if _propagate(zone, child, [node]):
                self._descend(zone, child, found)

    def _build(self, mol, types, zones, combo):
        rw = Chem.RWMol(mol)
        for zone, (nodes, bonds) in zip(zones, combo):
            for idx, order in bonds.items():
                bond = rw.GetBondWithIdx(idx)
                new = DOUBLE if order == 2 else SINGLE
                if bond.GetBondType() != new:
                    bond.SetBondType(new)
                    bond.SetStereo(Chem.BondStereo.STEREONONE)
            for atom_idx, s in nodes.items():
                atom = rw.GetAtomWithIdx(atom_idx)
                hs = atom.GetTotalNumHs() - (types[atom_idx] == DONOR) + (s == PROTONATED)
                atom.SetNoImplicit(True)
                atom.SetNumExplicitHs(hs)
        out = rw.GetMol()
        sanitize(out)
        Chem.AssignStereochemistry(out, cleanIt=True, force=True)
        return out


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
        if charge == 1 and ndouble == 1 and not hs:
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
                state.h -= 1
                if state.h < 0:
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


def _kekule(zone, state):
    """Bond orders completing a Kekulé form of the zone, or None."""
    need = {a for a in zone.atoms
            if state.node.get(a, DEPROTONATED) == DEPROTONATED
            and not any(state.bond[b] == 2 for b, _ in zone.adj[a])}
    graph = nx.Graph()
    graph.add_nodes_from(need)
    for b, (u, v) in zone.bonds.items():
        if state.bond[b] == 0 and u in need and v in need:
            # Prefer the double bonds of the input
            graph.add_edge(u, v, idx=b, weight=1 + (b in zone.double))
    matching = nx.max_weight_matching(graph, maxcardinality=True)
    if 2 * len(matching) != len(need):
        return None
    bonds = {b: o or 1 for b, o in state.bond.items()}
    for u, v in matching:
        bonds[graph[u][v]["idx"]] = 2
    return bonds
