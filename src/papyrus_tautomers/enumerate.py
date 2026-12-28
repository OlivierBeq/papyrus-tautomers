"""Tautomer enumeration after Sayle & Delany (EuroMUG99)."""

from collections import namedtuple
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import product
from math import comb, prod

import networkx as nx
import numpy as np
from rdkit import Chem, Geometry

from . import fastprep, fastsmiles
from .aromaticity import H_ATOMS, KEKULE, aromatic_atoms, atoms_of, bonds_of, kekulize
from .fastscore import PLAIN_BONDS, aromatic_atoms as fast_aromatic_atoms, topology, topology_arrays
from .score import is_amide_n
from .search import search, search_zones, zone_arrays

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
N_OXO = Chem.MolFromSmarts("[#7+0]=[#8]")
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
    build: object = field(default=None, repr=False)  # tautomer from one solution per zone
    smiles: bool = False  # yield SMILES instead of molecules
    scores: bool = False  # yield (tautomer, score) pairs
    arrays: object = field(default=None, repr=False)  # what the compiled path read, zones and types unpacked lazily

    def __post_init__(self):
        self._zones = self._types = self._mol = self.prepare = None
        self._solutions = []

    @property
    def solutions(self):
        """Solutions of each zone."""
        if not self._solutions and self.arrays is not None:
            self._solutions = self.arrays.solutions()
        return self._solutions

    @solutions.setter
    def solutions(self, value):
        self._solutions = value

    @property
    def mol(self):
        """The prepared molecule, made on first use when the compiled path read the input directly."""
        if self._mol is None and self.prepare is not None:
            self._mol = self.prepare()
        return self._mol

    @mol.setter
    def mol(self, value):
        self._mol = value

    def _unpack(self):
        if self._zones is None:
            self._types, self._zones = self.arrays.unpack() if self.arrays is not None else ({}, [])

    @property
    def zones(self):
        self._unpack()
        return self._zones

    @zones.setter
    def zones(self, value):
        self._zones = value

    @property
    def types(self):
        self._unpack()
        return self._types

    @types.setter
    def types(self, value):
        self._types = value

    @property
    def zone_atoms(self):
        return [z.atoms for z in self.zones]

    def __iter__(self):
        if self.failed:
            return iter(())
        if not (self.smiles or self.scores):
            return self.generate()
        return self._fast()

    def _fast(self):
        """SMILES and scores written from the zone solutions, falling back to built molecules where needed."""
        from .score import score
        if self.count < 2 or self.arrays is None and not self.solutions:
            for mol in self.generate():
                out = Chem.MolToSmiles(mol) if self.smiles else mol
                yield (out, score(mol)) if self.scores else out
            return
        f = self.arrays
        if f is not None:
            sols = f.flat
            plain = not f.pentavalent
            writable = self.smiles and plain and f.supported(lambda: self.mol)
        else:
            sols = fastsmiles.solutions([min(z.atoms) for z in self.zones], self.solutions)
            plain = fastsmiles.scorable(self.mol, self.zones)
            writable = self.smiles and fastsmiles.supported(self.mol, plain)
        scorable = self.scores and plain
        if writable or scorable:
            p = fastsmiles.plan_arrays(f.arr, f.zones, f.types) if f is not None else \
                fastsmiles.plan(self.mol, self.zones, self.types)
            topo = (topology_arrays(f.arr) if f is not None else topology(self.mol)) if scorable else \
                fastsmiles.no_topology()
            if writable and (scorable or not self.scores):
                lo = 0
                for smiles, values in fastsmiles.chunks(p, sols, topo, self.count, writable, scorable):
                    if None in smiles:
                        smiles = [s if s is not None else Chem.MolToSmiles(
                            self.build(fastsmiles.combo(sols, self.solutions, lo + i))) for i, s in enumerate(smiles)]
                    lo += len(smiles)
                    if self.scores:
                        yield from zip(smiles, values)
                    else:
                        yield from smiles
                return
            fast = fastsmiles.generate(p, sols, topo, self.count, writable, scorable)
        else:
            fast = iter(lambda: (None, None), 0)
        mols = None if writable else self.generate()
        for i, (smiles, value) in enumerate(fast):
            mol = next(mols) if mols is not None else None
            if mol is None and (smiles is None or not self.smiles or self.scores and value is None):
                mol = self.build(fastsmiles.combo(sols, self.solutions, i))
            out = (smiles if smiles is not None else Chem.MolToSmiles(mol)) if self.smiles else mol
            if self.scores:
                yield out, value if value is not None else score(mol)
            else:
                yield out
            if i + 1 == self.count:
                return

    def canonical(self):
        """Top scoring tautomer as a molecule, ties broken by canonical SMILES then the highest index."""
        if self.failed:
            return None
        if self.count < 2:
            return next(self.generate())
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
                 sp2_acceptors=False, amides="All", charges=False, isotopes=False, max_to_try=0, fragment=False,
                 smiles=False, score=False):
        if carbon_donor not in CARBON_DONOR or amides not in AMIDES:
            raise ValueError("unknown option")
        # Tautomers as SMILES instead of molecules, and with their scores (the higher the better)
        self.smiles = smiles
        self.score = score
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
        """Tautomers of mol in tautomer index order, as (tautomer, score) pairs with score=True.

        Empty when there are more than max_tautomers; a molecule without tautomers gives itself.
        """
        return list(self.run(mol))

    def canonicalize(self, mol):
        """Top scoring tautomer of mol, as (tautomer, score) with score=True; None if there are too many."""
        from .score import score
        best = self.run(mol).canonical()
        if best is None:
            return None
        out = Chem.MolToSmiles(best) if self.smiles else best
        return (out, score(best)) if self.score else out

    def run(self, mol):
        """Tautomers of mol with their count and whether they failed, as a TautomerResult."""
        if self.carbon_donor == "Never" and not self.charges:
            read = fastprep.read(mol)
            if read is not None:
                arr, binary = read
                return self._enumerate_arrays(lambda: self._prepare(_rank_bonds(Chem.Mol(binary))).mol, arr, False,
                                              True)
        prep = self._prepare(_rank_bonds(mol))
        mol = prep.mol
        if mol.HasProp(UNKEKULIZABLE):
            return TautomerResult(failed=True)
        arr = None
        if self.carbon_donor == "Never" and not self.charges and not prep.isotopes:
            arr = fastprep.extract(mol, prep.atoms, prep.bonds)
        if arr is not None:
            return self._enumerate_arrays(lambda: mol, arr, prep.pentavalent, False)
        types = self._atom_types(mol)
        if self.charges:
            if not _charges_balanced(mol, types):
                # No tautomers at all then
                return TautomerResult(generate=lambda: iter([mol]), smiles=self.smiles, scores=self.score)
            _charge_types(mol, types)
        zones = self._zones(mol, types)
        estimates = [_estimate(z) for z in zones]
        result = TautomerResult(estimate=prod(estimates), fragment=self.fragment and len(zones) > 1)
        if (self.max_tautomers or 0) > 0 and self.estimate and (
                not result.fragment and result.estimate > self.max_tautomers
                or any(e > self.max_tautomers for e in estimates)):
            result.failed = True
            return result
        solutions = [_search(z, types, self.max_to_try) for z in zones]
        result.count = prod(len(s) for s in solutions)
        # The fragment-based canonical tautomer never checks the true count
        if (self.max_tautomers or 0) > 0 and result.count > self.max_tautomers and not self.fragment:
            result.failed = True
            return result
        result.charge = any(any(z.kind.values()) and len(
            {tuple(st for n, st in zip(z.nodes, s[0]) if z.kind[n]) for s in sols}) > 1
            for z, sols in zip(zones, solutions))
        result.generate = lambda: (self._build(mol, types, zones, c) for c in _ordered(zones, solutions))
        result.solutions = solutions
        result.build = lambda combo: self._build(mol, types, zones, combo)
        result.mol, result.zones, result.types, result.smiles, result.scores = mol, zones, types, self.smiles, self.score
        return result

    def _enumerate_arrays(self, prepare, arr, pentavalent, valid):
        """enumerate for molecules the compiled kernels type and split into zones; prepare gives the molecule."""
        types, fz = fastprep.types_and_zones(arr, self.amides, self.sp2_acceptors)
        meta = fz.meta.tolist()
        estimates = [comb(z[fastprep.NS], z[fastprep.DONORS]) for z in meta]
        result = TautomerResult(estimate=prod(estimates), fragment=self.fragment and len(meta) > 1)
        if (self.max_tautomers or 0) > 0 and self.estimate and (
                not result.fragment and result.estimate > self.max_tautomers
                or any(e > self.max_tautomers for e in estimates)):
            result.failed = True
            return result
        keys, key_off, bonds, bond_off, counts = search_zones(fz.data, fz.meta, self.max_to_try)
        result.count = prod(counts.tolist())
        if (self.max_tautomers or 0) > 0 and result.count > self.max_tautomers and not self.fragment:
            result.failed = True
            return result
        result.arrays = _Arrays(arr, types, fz, pentavalent, valid)
        lows = [z[fastprep.LOW] for z in meta]
        result.arrays.flat = fastsmiles.Solutions(keys, key_off, bonds, bond_off, counts, np.array(
            sorted(range(len(lows)), key=lambda i: -lows[i]), np.int64))
        result.generate = lambda: (self._build(result.mol, result.types, result.zones, c)
                                   for c in _ordered(result.zones, result.solutions))
        result.build = lambda combo: self._build(result.mol, result.types, result.zones, combo)
        result.prepare, result.smiles, result.scores = prepare, self.smiles, self.score
        return result

    def _prepare(self, mol):
        isotopes = False
        if self.isotopes and any(a.GetAtomicNum() == 1 and a.GetIsotope() for a in atoms_of(mol)):
            isotopes = True
            # Isotopic H move only from donors
            plain = Chem.Mol(mol)
            for atom in atoms_of(plain):
                if atom.GetAtomicNum() == 1:
                    atom.SetIsotope(0)
            plain = _perceive(_remove_hs(plain))
            heavy = [a.GetIdx() for a in atoms_of(mol) if a.GetAtomicNum() != 1]
            donors = set(heavy)
            if len(heavy) == plain.GetNumAtoms():
                donors = {heavy[i] for i, t in self._atom_types(plain, acids=False).items() if t == DONOR}
            for atom in atoms_of(mol):
                if atom.GetAtomicNum() == 1 and (not atom.GetDegree() or any(
                        n.GetIdx() in donors for n in atom.GetNeighbors())):
                    # The donor carries its isotopes along with the H it gives away
                    for n in atom.GetNeighbors():
                        isos = n.GetProp("_iso") + " " if n.HasProp("_iso") else ""
                        n.SetProp("_iso", isos + str(atom.GetIsotope()))
                    atom.SetIsotope(0)
        mol = _remove_hs(mol)
        atoms, bonds = atoms_of(mol), bonds_of(mol)
        pentavalent = False
        for (i, _) in mol.GetSubstructMatches(N_OXO):
            atom = atoms[i]
            if sum(b.GetBondTypeAsDouble() for b in atom.GetBonds()) == 5:
                atom.SetBoolProp("pentavalent", True)
                pentavalent = True
        mol = _perceive(mol, atoms, bonds)
        # H counts only change on tautomeric nodes
        for atom, hs in zip(atoms, map(Chem.Atom.GetTotalNumHs, atoms)):
            atom.SetNumExplicitHs(hs)
            atom.SetNoImplicit(True)
        return _Prepared(mol, pentavalent, isotopes, atoms, bonds)

    def _atom_types(self, mol, acids=True):
        types = {}
        for atom in atoms_of(mol):
            types[atom.GetIdx()] = _atom_type(atom)
        # Carbons with two terminal O (acids, carboxylates, C=C(OH)2, carbonate monoesters) are not tautomerized,
        # unless their H is an isotope
        for atom in atoms_of(mol):
            if atom.GetAtomicNum() != 6 or not acids:
                continue
            oxygens = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 8 and n.GetDegree() == 1]
            if len(oxygens) == 2 and all(types[o.GetIdx()] != OTHER or o.GetFormalCharge() == -1 for o in oxygens) \
                    and not any(o.HasProp("_iso") and o.GetProp("_iso").strip("0 ") for o in oxygens):
                for idx in [o.GetIdx() for o in oxygens] + [atom.GetIdx()]:
                    types[idx] = OTHER
        for atom in atoms_of(mol):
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
            aromatic = _aromatic_atoms(mol)
            donors = []
            for atom in atoms_of(mol):
                if (atom.GetAtomicNum() != 6 or types[atom.GetIdx()] != OTHER or atom.GetFormalCharge()
                        or not atom.GetTotalNumHs() or any(b.GetBondType() != SINGLE for b in atom.GetBonds())):
                    continue
                # Amide N and aromatic C neighbours do not count
                nbrs = [n for n in atom.GetNeighbors() if not is_amide_n(n)
                        and not (n.GetAtomicNum() == 6 and n.GetIdx() in aromatic)]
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
        live = [i for i, t in types.items() if t != OTHER]
        adj = {a: [] for a in live}
        for bond in bonds_of(mol):
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if types[a] != OTHER and types[b] != OTHER:
                adj[a].append((bond.GetIdx(), b))
                adj[b].append((bond.GetIdx(), a))
        zones, seen = [], set()
        for root in sorted(live):
            if root in seen:
                continue
            atoms, todo = {root}, [root]
            while todo:
                for _, b in adj[todo.pop()]:
                    if b not in atoms:
                        atoms.add(b)
                        todo.append(b)
            seen |= atoms
            # Searched in input atom order
            nodes = sorted(a for a in atoms if types[a] in NODE_KIND)
            kind = {a: NODE_KIND[types[a]] for a in nodes}
            tokens = (sum(types[a] == DONOR for a in nodes), sum(types[a] == CHARGE_ACCEPTOR for a in nodes))
            sizes = (sum(k == 0 for k in kind.values()), sum(k == 1 for k in kind.values()))
            if not any(0 < t < s for t, s in zip(tokens, sizes)):
                continue
            # Each bond from its lower atom, in bond order
            bonds, done = {}, set()
            for a in sorted(atoms):
                for idx, b in adj[a]:
                    if b not in done:
                        bonds[idx] = (a, b)
                done.add(a)
            bond = mol.GetBondWithIdx
            double = {b for b in bonds if bond(b).GetBondType() == DOUBLE}
            rank = {b: bond(b).GetIntProp(RANK) if bond(b).HasProp(RANK) else b for b in bonds}
            zones.append(_Zone(atoms, nodes, kind, bonds, {a: adj[a] for a in atoms}, tokens, double, rank))
        return zones

    def _build(self, mol, types, zones, combo):
        rw = Chem.RWMol(mol)
        isotopes = {a.GetIdx(): [int(i) for i in a.GetProp("_iso").split()] for a in atoms_of(mol)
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
        for bond in bonds_of(out):
            bond.SetIntProp(KEKULE, int(bond.GetBondTypeAsDouble()))
        sanitize(out)
        if out.GetNumConformers() and not out.GetConformer().Is3D():
            _stereo_from_coords(out)
        else:
            if not out.GetNumConformers():
                # Without coordinates E/Z cannot be recomputed, so every tautomer loses it
                for bond in bonds_of(out):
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
    for bond in bonds_of(mol):
        bond.SetBondDir(Chem.BondDir.NONE)
        bond.ClearProp("_UnknownStereo")
        if bond.GetBondType() == DOUBLE:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.DetectBondStereochemistry(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for bond in bonds_of(mol):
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
    for atom in atoms_of(mol):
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
    graph.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in bonds_of(mol)
                         if b.GetBeginAtomIdx() in live and b.GetEndAtomIdx() in live)
    for atoms in nx.connected_components(graph):
        kinds = [nodes.get(a) for a in atoms]
        donors, acceptors = kinds.count(CHARGE_DONOR), kinds.count(CHARGE_ACCEPTOR)
        h = [types[a] for a in atoms if types[a] in (DONOR, ACCEPTOR)]
        if donors != acceptors and (donors or 0 < h.count(DONOR) < len(h)):
            return False
    return True


def _remove_hs(mol):
    if mol.GetNumHeavyAtoms() == mol.GetNumAtoms():
        mol.UpdatePropertyCache(strict=False)
        return mol
    conf = mol.GetConformer() if mol.GetNumConformers() else None
    atoms, bonds = atoms_of(mol), bonds_of(mol)
    zs = list(map(Chem.Atom.GetAtomicNum, atoms))
    hs = {}
    for i, u, v in zip(range(len(bonds)), map(Chem.Bond.GetBeginAtomIdx, bonds), map(Chem.Bond.GetEndAtomIdx, bonds)):
        if conf is not None:
            bonds[i].SetIntProp(BOND_NO, i)
        if zs[v] == 1:
            hs.setdefault(u, []).append((i, v))
        if zs[u] == 1:
            hs.setdefault(v, []).append((i, u))
    for a, found in hs.items():
        atoms[a].SetIntProp(H_ATOMS, len(found))
        if conf is not None:
            points = [(i, conf.GetAtomPosition(h)) for i, h in found]
            atoms[a].SetProp(H_POS, " ".join(f"{i} {p.x} {p.y}" for i, p in points))
    return Chem.RemoveHs(mol, sanitize=False)


def _set_kekule(mol, own, atoms, bonds):
    for idx, order in own[0].items():
        bonds[idx].SetBondType(DOUBLE if order == 2 else SINGLE)
    for idx in own[1]:
        atoms[idx].SetNumExplicitHs(1)
    mol.UpdatePropertyCache(strict=False)


def _perceive(mol, atoms=None, bonds=None):
    """Sanitize and Kekulize the molecule in place; atoms and bonds as lists if known."""
    if atoms is None:
        atoms, bonds = atoms_of(mol), bonds_of(mol)
    aromatic = any(map(Chem.Bond.GetIsAromatic, bonds))
    orders = None if aromatic else list(map(Chem.Bond.GetBondType, bonds))
    own = kekulize(mol) if orders is None else None
    if own and own[2]:
        if not mol.GetNumConformers():
            # The SMILES reader rejects the record
            mol.SetBoolProp(UNKEKULIZABLE, True)
            return mol
        # The SD reader leaves such ring systems single
        for idx in own[2]:
            bond = bonds[idx]
            bond.SetBondType(SINGLE)
            bond.SetIsAromatic(False)
        for atom in atoms:
            if atom.GetIsAromatic() and not any(b.GetIsAromatic() for b in atom.GetBonds()):
                atom.SetIsAromatic(False)
        mol.UpdatePropertyCache(strict=False)
    if own:
        # Our own Kekulé form first, for rings RDKit cannot kekulize
        _set_kekule(mol, own, atoms, bonds)
        for bond in bonds:
            bond.SetIsAromatic(False)
        for atom in atoms:
            atom.SetIsAromatic(False)
    sanitize(mol)
    rekekulized = [i for i, a in enumerate(map(Chem.Bond.GetIsAromatic, bonds)) if a] if orders else ()
    Chem.Kekulize(mol, clearAromaticFlags=True)
    # Kekulé input keeps its own form, aromatic input gets the one from kekulize
    for idx in rekekulized:
        bonds[idx].SetBondType(orders[idx])
    if own:
        _set_kekule(mol, own, atoms, bonds)
    return mol


def _aromatic_atoms(mol):
    """Atoms taken as aromatic."""
    atoms, bonds = atoms_of(mol), bonds_of(mol)
    if {b.GetBondType() for b in bonds} <= PLAIN_BONDS and all(a.GetAtomicNum() > 1 for a in atoms):
        return fast_aromatic_atoms(topology(mol), np.array([int(b.GetBondTypeAsDouble()) for b in bonds], np.int64),
                                   np.array([a.GetTotalNumHs() for a in atoms], np.int64))
    return aromatic_atoms(mol)


def _freeze(mol, types):
    """An atom double bonded to a non-tautomeric atom cannot change."""
    changed = True
    while changed:
        changed = False
        for bond in bonds_of(mol):
            if bond.GetBondType() != DOUBLE:
                continue
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (types[a] == OTHER) != (types[b] == OTHER):
                types[a] = types[b] = OTHER
                changed = True


def _search(zone, types, max_to_try=0):
    """(site states, bond orders) of each tautomer of the zone, in tautomer index order."""
    return _Solutions(*search(*zone_arrays(zone, types, max_to_try)))


_Prepared = namedtuple("_Prepared", "mol pentavalent isotopes atoms bonds")


class _Arrays:
    """What the compiled path read off a molecule, with its atom types and zones."""

    def __init__(self, arr, types, zones, pentavalent, valid):
        # valid: read from a molecule known to have no conformers and valid valences
        self.arr, self.types, self.zones, self.pentavalent, self.valid = arr, types, zones, pentavalent, valid
        self.flat = None  # zone solutions as fastsmiles.Solutions

    def unpack(self):
        """Atom types and zones as the molecule path takes them."""
        z, order = self.zones, self.arr.order
        a0, a1 = self.arr.a0.tolist(), self.arr.a1.tolist()
        atoms, bonds, nodes = z.atoms.tolist(), z.bonds.tolist(), z.nodes.tolist()
        zones = []
        for k, row in enumerate(z.meta.tolist()):
            zb, zn = bonds[z.bond_off[k]:z.bond_off[k + 1]], nodes[z.node_off[k]:z.node_off[k + 1]]
            zones.append(_Zone(set(atoms[z.atom_off[k]:z.atom_off[k + 1]]), zn, dict.fromkeys(zn, 0),
                               {b: (min(a0[b], a1[b]), max(a0[b], a1[b])) for b in zb}, {},
                               (row[fastprep.DONORS], 0), {b for b in zb if order[b] == 2}, {}))
        return dict(enumerate(self.types.tolist())), zones

    def solutions(self):
        """Solutions of each zone, from the flat arrays."""
        f, meta = self.flat, self.zones.meta.tolist()
        return [_Solutions(f.keys[f.key_off[k]:f.key_off[k + 1]].reshape(c, z[fastprep.NS]),
                           f.bonds[f.bond_off[k]:f.bond_off[k + 1]].reshape(c, z[fastprep.NB]))
                for k, (z, c) in enumerate(zip(meta, f.count.tolist()))]

    def supported(self, prepared):
        """Whether the writer handles the molecule: from SMILES, valid valences, tetrahedral stereo only."""
        if (self.arr.atoms[fastprep.CHI] > 2).any():
            return False
        if self.valid:
            return True
        mol = prepared()
        if mol.GetNumConformers():
            return False
        # Molecules RDKit only takes with relaxed valences give SMILES it cannot read back
        try:
            Chem.Mol(mol).UpdatePropertyCache(strict=True)
        except Chem.rdchem.MolSanitizeException:
            return False
        return True


class _Solutions(Sequence):
    """Tautomers of a zone as (site states, bond orders) tuples, read from the search arrays when first needed."""

    def __init__(self, keys, bonds):
        self.keys, self.bonds, self._tuples = keys, bonds, None

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        if self._tuples is None:
            self._tuples = [(tuple(k), tuple(b)) for k, b in zip(self.keys.tolist(), self.bonds.tolist())]
        return self._tuples[i]


def _estimate(zone):
    """Upper bound on the zone's tautomers: ways to place its tokens."""
    return prod(comb(sum(k == kind for k in zone.kind.values()), t) for kind, t in enumerate(zone.tokens))


def _rank_bonds(mol):
    """Bond order as in the SD file, or from SMILES with ring closures at their closing digit."""
    mol = Chem.Mol(mol)
    bonds = bonds_of(mol)
    if mol.GetNumConformers():
        ranks = range(len(bonds))
    else:
        tree = mol.GetNumAtoms() - len(Chem.GetMolFrags(mol))
        ranks = [2 * max(u, v) + (i >= tree) for i, (u, v) in enumerate(zip(
            map(Chem.Bond.GetBeginAtomIdx, bonds), map(Chem.Bond.GetEndAtomIdx, bonds)))]
    for bond, rank in zip(bonds, ranks):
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
