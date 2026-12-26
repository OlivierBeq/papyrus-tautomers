"""Tautomer enumeration after Sayle & Delany (EuroMUG99)."""

from dataclasses import dataclass, field
from itertools import product
from math import comb, prod

import networkx as nx
import numpy as np
from rdkit import Chem, Geometry

from .aromaticity import H_ATOMS, KEKULE, aromatic_atoms, kekulize
from .score import is_amide_n

SINGLE, DOUBLE = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
CHALCOGENS = {8, 16, 34, 52}
# Minimum number of tautomeric neighbours of a carbon donor
CARBON_DONOR = {"Never": None, "BondedToOneOrMoreTautomericAtom": 1, "BondedToTwoOrMoreTautomericAtoms": 2,
                "BondedToAcceptor(1_3)": None}
AMIDES = ("All", "Diamides", "None")

OTHER, DONOR, ACCEPTOR, HYBRID, CHARGE_DONOR, CHARGE_ACCEPTOR = range(6)
NODE_KIND = {DONOR: 0, ACCEPTOR: 0, CHARGE_ACCEPTOR: 1, CHARGE_DONOR: 1}  # 0: mobile H, 1: mobile charge
# Protonated nodes have only single bonds: an H donor with its H, or a neutral amine
PROTONATED, DEPROTONATED = 1, 2
RANK = "_bond_rank"
UNKEKULIZABLE = "_unkekulizable"
H_POS = "_h_pos"  # bond index and 2D position of each removed H
BOND_NO = "_bond_no"  # bond index before H removal
LINEAR = 0.035  # sine below which a neighbour counts as on the double bond axis


@dataclass
class TautomerResult:
    """Tautomers of one molecule, built lazily; a count of 1 means none were found."""
    count: int = 1
    failed: bool = False
    estimate: int = 1
    charge: bool = False  # charges move between tautomers
    fragment: bool = False  # canonical tautomer picked fragment by fragment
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

    def canonical(self):
        """Top scoring tautomer, ties broken by canonical SMILES then the highest index."""
        if self.failed:
            return None
        if self.count < 2:
            return next(iter(self))
        first = [s[0] for s in self.solutions]
        if not self.fragment:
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
            return _best((self.build(c) for c in combos), [self._index(c) for c in combos])[0]
        # Too many ties to compare: settle one group at a time
        combo = list(first)
        for group, states in zip(groups, tops):
            options = []
            for state in states:
                trial = list(combo)
                for i, s in zip(group, state):
                    trial[i] = s
                options.append(trial)
            combo = options[_best((self.build(c) for c in options), [self._index(c) for c in options])[1]]
        return self.build(combo)

    def _index(self, combo):
        """Sort key following the tautomer index of a combination."""
        if not hasattr(self, "_positions"):
            self._positions = [{s: j for j, s in enumerate(sols)} for sols in self.solutions]
        seq = sorted(range(len(combo)), key=lambda i: -min(self.zone_atoms[i]))
        return tuple(self._positions[i][combo[i]] for i in seq)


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


def _best(mols, keys=None):
    """The top scoring molecule and its position, ties broken by the smallest canonical SMILES without stereo.

    Equal SMILES go to the highest tautomer index, given by keys or else by position.
    """
    from .canon import canonical_smiles
    from .score import score
    best, tops = None, []
    for i, mol in enumerate(mols):
        value = score(mol)
        if best is None or value > best:
            best, tops = value, [(mol, i)]
        elif value == best:
            tops.append((mol, i))
    if len(tops) == 1:
        return tops[0]
    smiles = [canonical_smiles(m) for m, _ in tops]
    low = min(smiles)
    return max((t for t, s in zip(tops, smiles) if s == low), key=lambda t: keys[t[1]] if keys else t[1])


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


class TautomerEnumerator:
    """Enumerate tautomers of molecules and pick their canonical tautomer."""

    def __init__(self, max_tautomers=10000, estimate=True, carbon_donor="Never",
                 sp2_acceptors=False, amides="All", charges=False, isotopes=False, max_to_try=0, fragment=False):
        if carbon_donor not in CARBON_DONOR or amides not in AMIDES:
            raise ValueError("unknown option")
        self.max_tautomers = max_tautomers
        self.estimate = estimate
        self.max_to_try = max_to_try
        # Fragment-based canonical tautomer
        self.fragment = fragment
        self.carbon_donor = carbon_donor
        self.sp2_acceptors = sp2_acceptors
        self.amides = amides
        self.charges = charges
        self.isotopes = isotopes

    def enumerate(self, mol):
        mol = self._prepare(_rank_bonds(mol))
        if mol.HasProp(UNKEKULIZABLE):
            return TautomerResult(failed=True)
        types = self._atom_types(mol)
        if self.charges:
            if not _charges_balanced(mol, types):
                # No tautomers at all then
                return TautomerResult(generate=lambda: iter([mol]))
            _charge_types(mol, types)
        zones = self._zones(mol, types)
        estimates = [_estimate(z) for z in zones]
        result = TautomerResult(estimate=prod(estimates), fragment=self.fragment and len(zones) > 1)
        if (self.max_tautomers or 0) > 0 and self.estimate and (
                not result.fragment and result.estimate > self.max_tautomers
                or any(e > self.max_tautomers for e in estimates)):
            result.failed = True
            return result
        solutions = [_Fragment(z, types, self.max_to_try).run() for z in zones]
        result.count = prod(len(s) for s in solutions)
        # The fragment-based canonical tautomer never checks the true count
        if (self.max_tautomers or 0) > 0 and result.count > self.max_tautomers and not self.fragment:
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
            plain = _perceive(_remove_hs(plain))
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
        mol = _remove_hs(mol)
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
        # Carbons with two terminal O (acids, carboxylates, C=C(OH)2, carbonate monoesters) are not tautomerized,
        # unless their H is an isotope
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 6 or not acids:
                continue
            oxygens = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8 and n.GetDegree() == 1]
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
            elif (is_amide_n(atom)
                  and (self.amides == "None" or (self.amides == "Diamides" and sp2 < 2))):
                types[i] = OTHER
        _freeze(mol, types)
        self._carbon_types(mol, types)
        return types

    def _carbon_types(self, mol, types):
        """sp3 carbon donors and sp2 acceptors (slide 26)."""
        if self.carbon_donor != "Never":
            donors = []
            for atom in mol.GetAtoms():
                if (atom.GetAtomicNum() != 6 or types[atom.GetIdx()] != OTHER or atom.GetFormalCharge()
                        or not atom.GetTotalNumHs() or any(b.GetBondType() != SINGLE for b in atom.GetBonds())):
                    continue
                # Amide N and aromatic C neighbours do not count
                nbrs = [n for n in atom.GetNeighbors() if not is_amide_n(n)
                        and not (n.GetAtomicNum() == 6 and n.GetBoolProp("aromatic"))]
                taut = sum(types[n.GetIdx()] != OTHER for n in nbrs)
                one_three = sum(types[m.GetIdx()] == ACCEPTOR for n in nbrs if types[n.GetIdx()] in (ACCEPTOR, HYBRID)
                                for m in n.GetNeighbors())
                if one_three if self.carbon_donor == "BondedToAcceptor(1_3)" else \
                        taut >= CARBON_DONOR[self.carbon_donor]:
                    donors.append(atom.GetIdx())
            for i in donors:
                types[i] = DONOR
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
            zones.append(_Zone(set(atoms), nodes, kind, bonds, adj, tokens, double, rank))
        return zones

    def _build(self, mol, types, zones, combo):
        rw = Chem.RWMol(mol)
        isotopes = {a.GetIdx(): [int(i) for i in a.GetProp("_iso").split()] for a in mol.GetAtoms()
                    if a.HasProp("_iso")}
        charged = sorted(a for zone in zones for a in zone.nodes if zone.kind[a])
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
        # Amines are neutralised first, then each N with a double bond made N+ unless next to one already
        kinds = {a: [b.GetBondType() for b in rw.GetAtomWithIdx(a).GetBonds()] for a in charged}
        for a in charged:
            if kinds[a].count(SINGLE) == 3 and DOUBLE not in kinds[a]:
                rw.GetAtomWithIdx(a).SetFormalCharge(0)
        for a in charged:
            atom = rw.GetAtomWithIdx(a)
            if kinds[a].count(SINGLE) == 2 and kinds[a].count(DOUBLE) == 1 and not any(
                    n.GetFormalCharge() > 0 for n in atom.GetNeighbors()):
                atom.SetFormalCharge(1)
        out = rw.GetMol()
        for bond in out.GetBonds():
            bond.SetIntProp(KEKULE, int(bond.GetBondTypeAsDouble()))
        sanitize(out)
        if out.GetNumConformers() and not out.GetConformer().Is3D():
            _stereo_from_coords(out)
        else:
            if not out.GetNumConformers():
                # Without coordinates E/Z cannot be recomputed, so every tautomer loses it
                for bond in out.GetBonds():
                    bond.SetBondDir(Chem.BondDir.NONE)
                    if bond.GetBondType() == DOUBLE:
                        bond.SetStereo(Chem.BondStereo.STEREONONE)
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
    """E/Z of double bonds from 2D coordinates, for SD input.

    Bonds drawn 'either' or wavy stay unset once double, without affecting their neighbours.
    """
    for bond in mol.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
        bond.ClearProp("_UnknownStereo")
        if bond.GetBondType() == DOUBLE:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.DetectBondStereochemistry(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for bond in mol.GetBonds():
        if bond.GetBondType() != DOUBLE:
            continue
        if bond.HasProp("_MolFileBondStereo") and bond.GetIntProp("_MolFileBondStereo") in (3, 4):
            bond.SetStereo(Chem.BondStereo.STEREONONE)
        elif bond.GetStereo() == Chem.BondStereo.STEREOANY:
            # RDKit gives up when a single bond between two double bonds needs two directions
            _geometric_stereo(mol, bond)


def _geometric_stereo(mol, bond):
    """E/Z from 2D coordinates, each end read from its first neighbour off the bond axis, removed H included."""
    pos = mol.GetConformer().GetAtomPosition
    ends = bond.GetBeginAtom(), bond.GetEndAtom()
    axis = pos(ends[1].GetIdx()) - pos(ends[0].GetIdx())
    refs, sides = [], []
    for atom in ends:
        others = [b for b in atom.GetBonds() if b.GetIdx() != bond.GetIdx()]
        if not others or any(b.GetBondType() != SINGLE for b in others):
            return
        origin = pos(atom.GetIdx())
        subs = [(b.GetIntProp(BOND_NO) if b.HasProp(BOND_NO) else b.GetIdx(), b.GetOtherAtomIdx(atom.GetIdx()),
                 pos(b.GetOtherAtomIdx(atom.GetIdx())) - origin) for b in others]
        if atom.HasProp(H_POS):
            h = atom.GetProp(H_POS).split()
            subs += [(int(h[i]), None, Geometry.Point3D(float(h[i + 1]) - origin.x, float(h[i + 2]) - origin.y, 0))
                     for i in range(0, len(h), 3)]
        subs.sort(key=lambda s: s[0])
        heavy = next(idx for _, idx, _ in subs if idx is not None)
        for _, idx, v in subs:
            cross = axis.x * v.y - axis.y * v.x
            # Nearly collinear neighbours tell nothing, as in RDKit
            if abs(cross) > LINEAR * axis.Length() * v.Length():
                side = cross > 0
                break
        else:
            return
        refs.append(heavy)
        # The other substituent of an sp2 atom lies on the opposite side
        sides.append(side if idx == heavy else not side)
    bond.SetStereoAtoms(*refs)
    bond.SetStereo(Chem.BondStereo.STEREOCIS if sides[0] == sides[1] else Chem.BondStereo.STEREOTRANS)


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


def _remove_hs(mol):
    conf = mol.GetConformer() if mol.GetNumConformers() else None
    for bond in mol.GetBonds():
        bond.SetIntProp(BOND_NO, bond.GetIdx())
    for atom in mol.GetAtoms():
        hs = [b for b in atom.GetBonds() if b.GetOtherAtom(atom).GetAtomicNum() == 1]
        atom.SetIntProp(H_ATOMS, len(hs))
        if hs and conf is not None:
            points = [(b.GetIdx(), conf.GetAtomPosition(b.GetOtherAtomIdx(atom.GetIdx()))) for b in hs]
            atom.SetProp(H_POS, " ".join(f"{i} {p.x} {p.y}" for i, p in points))
    return Chem.RemoveHs(mol, sanitize=False)


def _set_kekule(mol, own):
    for idx, order in own[0].items():
        mol.GetBondWithIdx(idx).SetBondType(DOUBLE if order == 2 else SINGLE)
    for idx in own[1]:
        mol.GetAtomWithIdx(idx).SetNumExplicitHs(1)
    mol.UpdatePropertyCache(strict=False)


def _perceive(mol):
    """Sanitize and Kekulize, marking ring atoms aromatic."""
    orders = None if any(b.GetIsAromatic() for b in mol.GetBonds()) else [b.GetBondType() for b in mol.GetBonds()]
    own = kekulize(mol) if orders is None else None
    if own and own[2]:
        if not mol.GetNumConformers():
            # The SMILES reader rejects the record
            mol.SetBoolProp(UNKEKULIZABLE, True)
            for atom in mol.GetAtoms():
                atom.SetBoolProp("aromatic", False)
            return mol
        # The SD reader leaves such ring systems single
        for idx in own[2]:
            bond = mol.GetBondWithIdx(idx)
            bond.SetBondType(SINGLE)
            bond.SetIsAromatic(False)
        for atom in mol.GetAtoms():
            if atom.GetIsAromatic() and not any(b.GetIsAromatic() for b in atom.GetBonds()):
                atom.SetIsAromatic(False)
        mol.UpdatePropertyCache(strict=False)
    if own:
        # Our own Kekulé form first, for rings RDKit cannot kekulize
        _set_kekule(mol, own)
        for bond in mol.GetBonds():
            bond.SetIsAromatic(False)
        for atom in mol.GetAtoms():
            atom.SetIsAromatic(False)
    sanitize(mol)
    rekekulized = [b.GetIdx() for b in mol.GetBonds() if b.GetIsAromatic()]
    Chem.Kekulize(mol, clearAromaticFlags=True)
    # Kekulé input keeps its own form, aromatic input gets the one from kekulize
    for idx in rekekulized if orders else ():
        mol.GetBondWithIdx(idx).SetBondType(orders[idx])
    if own:
        _set_kekule(mol, own)
    aromatic = aromatic_atoms(mol)
    for atom in mol.GetAtoms():
        atom.SetBoolProp("aromatic", atom.GetIdx() in aromatic)
    return mol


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


def sanitize(mol, aromatic=True):
    """Sanitize, skipping valence checks for molecules RDKit rejects (e.g. metal complexes)."""
    flags = Chem.SANITIZE_ALL if aromatic else Chem.SANITIZE_ALL ^ Chem.SANITIZE_SETAROMATICITY
    try:
        Chem.SanitizeMol(mol, flags)
    except Chem.rdchem.MolSanitizeException:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, flags ^ Chem.SANITIZE_PROPERTIES)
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
        if charge == 1 and ndouble == 1 and bonds.count(SINGLE) + hs == 2:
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
    elif z == 6 and ndouble == 1 and bonds.count(SINGLE) + hs == (1 if abs(charge) == 1 else 2 if not charge else -1):
        return HYBRID
    return OTHER




def _all_oxygens(atom):
    return all(n.GetAtomicNum() == 8 for n in atom.GetNeighbors())


class _Fragment:
    """Depth-first search over the donor and acceptor sites of one zone."""

    def __init__(self, zone, types, max_to_try=0):
        self.zone = zone
        self.max_to_try, self.tries = max_to_try, 0
        self.sites = list(zone.nodes)
        self.bonds = {a: sorted(zone.adj[a], key=lambda bn: zone.rank[bn[0]]) for a in zone.atoms}
        # Charge donors count as donors and charge acceptors as acceptors
        donors = sum(types[a] in (DONOR, CHARGE_DONOR) for a in self.sites)
        self.quota = (donors, len(self.sites) - donors)
        self.charged = [a for a in self.sites if zone.kind[a]]
        self.charge_donors = sum(types[a] == CHARGE_DONOR for a in self.sites)
        self.single = {b for b, (u, v) in zone.bonds.items() if zone.kind.get(u) and zone.kind.get(v)}
        self.found, self.seen = [], set()

    def run(self):
        # state: site -> "D"/"A", sp2 atom -> True once done; bond -> 0 (open), 1 or 2; donors, acceptors
        self._descend(0, ({}, {b: 0 for b in self.zone.bonds}, [0, 0]))
        return self.found

    def _descend(self, depth, state):
        if depth == len(self.sites):
            return self._leaf(state)
        site = self.sites[depth]
        for k in range(-1, len(self.bonds[site])):
            if self._stopped():
                return
            child = _copy(state)
            ok = self._donor(child, site) if k < 0 else self._acceptor(child, site, k)
            if ok and self._spread(child, site):
                self._descend(depth + 1, child)

    def _leaf(self, state):
        self.tries += 1
        key = tuple(PROTONATED if state[0][s] == "D" else DEPROTONATED for s in self.sites)
        # The pattern counts as seen even if its bonds then fail
        if key in self.seen:
            return
        self.seen.add(key)
        state = self._kekule(state)
        if state is None:
            return
        bonds = {b: o or (2 if b in self.zone.double else 1) for b, o in state[1].items()}
        # As many charge atoms with a double bond as there are charge donors
        if self.charged and sum(any(bonds[b] == 2 for b, _ in self.bonds[a]) for a in self.charged) \
                != self.charge_donors:
            return
        self.found.append((key, tuple(bonds[b] for b in self.zone.bonds)))

    def _kekule(self, state):
        """First Kekulé form for the sp2 atoms left, lowest atom first, bonds in list order."""
        left = [a for a in sorted(self.zone.atoms) if a not in state[0]]
        if not left:
            return state
        a = left[0]
        for k, (b, n) in enumerate(self.bonds[a]):
            child = _copy(state)
            if self._has_double(child, n):
                continue
            if not self._only(child, a, k):
                continue
            child[0][a] = True
            if self._spread(child, a):
                done = self._kekule(child)
                if done is not None:
                    return done
        return None

    def _double(self, state, b):
        return b not in self.single and _set(state, b, 2)

    def _has_double(self, state, a):
        return any(state[1][b] == 2 for b, _ in self.bonds[a])

    def _only(self, state, a, k):
        """Bond k of atom a double, its other bonds single."""
        for j, (b, _) in enumerate(self.bonds[a]):
            if not (self._double(state, b) if j == k else _set(state, b, 1)):
                return False
        return True

    def _donor(self, state, a):
        if state[0].get(a) == "D":
            return True
        if a in state[0] or state[2][0] == self.quota[0]:
            return False
        if not all(_set(state, b, 1) for b, _ in self.bonds[a]):
            return False
        state[0][a] = "D"
        state[2][0] += 1
        return True

    def _acceptor(self, state, a, k):
        if state[0].get(a) == "A":
            return k >= 0 and state[1][self.bonds[a][k][0]] == 2
        if a in state[0] or state[2][1] == self.quota[1]:
            return False
        if k >= 0:
            for j, (b, n) in enumerate(self.bonds[a]):
                if j == k:
                    if any(state[1][c] == 2 for c, _ in self.bonds[n] if c != b) or not self._double(state, b):
                        return False
                elif not _set(state, b, 1):
                    return False
        state[0][a] = "A"
        state[2][1] += 1
        return True

    def _stopped(self):
        return 0 < self.max_to_try <= self.tries

    def _spread(self, state, a):
        return not self._stopped() and all(n in state[0] or self._assign(state, n) for _, n in self.bonds[a])

    def _assign(self, state, x):
        if self._stopped():
            return False
        bonds = self.bonds[x]
        double = sum(state[1][b] == 2 for b, _ in bonds)
        open_ = [(b, n) for b, n in bonds if state[1][b] == 0]
        if x not in self.zone.kind:
            if not bonds:
                return False
            if len(open_) == 1 and not double:
                b, n = open_[0]
                if self._has_double(state, n) or not self._double(state, b):
                    return False
            elif open_ and double == 1 or len(open_) == 1:
                if not all(_set(state, b, 1) for b, _ in open_):
                    return False
            elif not open_:
                return double == 1 and state[0].setdefault(x, True)
            else:
                return True
            state[0][x] = True
            return self._spread(state, x)
        if not open_ and not double:
            return self._donor(state, x) and self._spread(state, x)
        if not open_ and double == 1:
            return self._acceptor(state, x, -1) and self._spread(state, x)
        if len(open_) == 1 and double == 1:
            return _set(state, open_[0][0], 1) and self._acceptor(state, x, -1) and self._spread(state, x)
        return True


def _copy(state):
    return dict(state[0]), dict(state[1]), list(state[2])


def _set(state, b, order):
    if state[1][b] == order:
        return True
    if state[1][b]:
        return False
    state[1][b] = order
    return True
