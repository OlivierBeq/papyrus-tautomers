import pytest
from rdkit import Chem
from rdkit.Chem import rdDepictor

from papyrus_tautomers import TautomerEnumerator
from papyrus_tautomers.aromaticity import kekulize
from papyrus_tautomers.enumerate import _rank_bonds, mol_from_smiles
from papyrus_tautomers.io import written_count
from papyrus_tautomers.score import score


def tautomers(smiles, **kwargs):
    result = TautomerEnumerator(**kwargs).run(Chem.MolFromSmiles(smiles, sanitize=False))
    return result, [Chem.MolToSmiles(t) for t in list(result)]


@pytest.mark.parametrize("smiles,count", [
    ("Nc1nc2[nH]cnc2c(=O)[nH]1", 15),  # guanine, slide 24
    ("c1c[nH]nn1", 3),  # triazole, symmetric forms kept (slide 25)
    ("CC(=O)Nc1ccccc1", 2),  # amide
    ("CC(=O)O", 1),  # carboxylic acid
    ("CC(=O)[O-]", 1),  # carboxylate
    ("OC(O)=O", 3),  # carbonic acid
    ("CCOC(=O)O", 1),  # carbonate monoester, two terminal O as in an acid
    ("CCOC(=S)S", 2),  # xanthic acid
    ("O[N+](=O)[O-]", 2),  # nitric acid
    ("O=[N+]([O-])c1ccc(N)cc1", 1),  # no aci-nitro forms
    ("NNC(=O)c1ccncc1", 2),  # terminal NH2 of hydrazide is not a donor
    ("CC(=O)NNC(=O)C(=O)NC", 9),  # diacylhydrazine forms N=N
    ("CS(=O)(=O)NNC(=O)c1ccncc1", 3),  # sulfonyl NH is a donor
    ("Oc1ccccc1", 1),  # no keto forms without carbon donors
    (r"C1(C=CC=CC=1NC(=O)C2OC=CC=2)C3C=CC=CC=3NC(=O)C4OC=CC=4", 4),
    (r"C1(C(C(=O)OCC)=C(NC(C)=C1C(=O)OCC)C)C2C=CC(OC)=CC=2OC", 3),
])
def test_counts(smiles, count):
    assert tautomers(smiles)[0].count == count


SET4 = dict(max_tautomers=1000000, estimate=False, carbon_donor="BondedToTwoOrMoreTautomericAtoms",
            sp2_acceptors=True, isotopes=True)
SET3 = dict(SET4, amides="Diamides", charges=True)


@pytest.mark.parametrize("smiles,count", [
    (r"C(C\C(\N)=N\OC(C1=CC=CC=C1)=O)(C2=C(S3)C=CC=C2)=C3", 2),  # thiophene carbons are aromatic
    ("C(C1=NCCN1)C2C=CC=C(C=CC=C3)C=23", 2),  # naphthalene carbons are aromatic
    ("C1(CC(=O)NC(C=C2)=CC=C2C(C)(C)C)C3C(OC=1C)=CC=CC=3", 5),  # benzofuran carbons are aromatic
])
def test_carbon_donors(smiles, count):
    assert tautomers(smiles, **SET4)[0].count == count


def test_carbon_donor_next_to_pyridone_ring():
    # The pyrido[1,2-a]pyrimidinone ring is not aromatic
    result, _ = tautomers("CC1=CC=CN2C(=O)C=CN=C12", **dict(SET4, carbon_donor="BondedToOneOrMoreTautomericAtom"))
    assert result.count == 3


@pytest.mark.parametrize("carbon_donor,count", [
    ("BondedToOneOrMoreTautomericAtom", 5),
    ("BondedToTwoOrMoreTautomericAtoms", 2),
])
def test_carbamic_nh_counts_for_carbon_donors(carbon_donor, count):
    # The NH of a carbamic acid is no amide N, unlike the acetamide NH
    result, _ = tautomers("CC(=O)NC(CC1=CC=CC=C1)NC(=O)O", **dict(SET4, carbon_donor=carbon_donor))
    assert result.count == count


def test_aromatic_input_kekulized():
    # The S+ takes a double bond, which freezes most of the ring system
    result, _ = tautomers("Cc1cc2nc3ccc(N(C)C)cc3[s+]c2cc1N", max_tautomers=1000000, estimate=False,
                          sp2_acceptors=True, carbon_donor="BondedToTwoOrMoreTautomericAtoms")
    assert result.count == 2


@pytest.mark.parametrize("smiles,expected", [
    ("COCCN(C(=C(C(=N1)C=C2N=C(C(C)(C)C2)C=C3N=C(C(C(N(CCOC)CCOC)=O)=C3)C=C(C4)NC(C4(C)C)=C5)C=C15)O)CCOC", 4.5),
    ("COCCN(C(=C(C(=N1)C=C2N=C(C(C)(C)C2)C=C3NC(C(C(N(CCOC)CCOC)=O)=C3)=CC4=NC(C(C)(C)C4)=C5)C=C15)O)CCOC", 6.5),
])
def test_porphyrin_score_follows_kekule_form(smiles, expected):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    mol.UpdatePropertyCache(strict=False)
    assert score(mol) == pytest.approx(expected)


def test_charge_fix_up_skips_n_next_to_n_plus():
    _, forms = tautomers("C[N+]1=CC=C2C3=CC=CC=C3N(N3C4=CC=CC=C4C4=CC=[N+](C)C=C34)C2=C1", **SET3)
    assert len(forms) == 4 and "CN1C=CC2=c3ccccc3=N([n+]3c4cn(C)ccc-4c4ccccc43)C2=C1" in forms


def test_pyrrole_n_takes_the_added_h():
    mol = _rank_bonds(Chem.MolFromSmiles("n1cccc1", sanitize=False))
    assert kekulize(mol)[1] == {0}


def test_own_kekule_form_where_rdkit_fails():
    _, forms = tautomers("c1cn[n+]c1")
    assert forms == ["C1=CN[N+]=C1"]


def test_single_bond_between_aromatic_atoms_kekulized():
    # Both rings lack their H, but the bond between them closes the Kekulé form
    result, forms = tautomers("c1cc(nc1)-c1cccn1")
    assert result.count == 1 and forms == ["C1=CC(=C2C=CC=N2)N=C1"]


def test_unkekulizable_smiles_fails():
    assert TautomerEnumerator().run(Chem.MolFromSmiles("Oc1cccc1", sanitize=False)).failed


def test_fragment_based_skips_true_count():
    mol = Chem.MolFromSmiles("Oc1ccccn1.Oc1ccccn1.Oc1ccccn1")
    assert TautomerEnumerator(max_tautomers=4).run(mol).failed
    result = TautomerEnumerator(max_tautomers=4, fragment=True).run(mol)
    assert not result.failed and result.count == 8 and result.canonical() is not None


@pytest.mark.parametrize("max_to_try,count", [(0, 6), (1, 1), (2, 2)])
def test_max_to_try(max_to_try, count):
    result, _ = tautomers("O=c1cc[nH]c(=O)[nH]1", max_to_try=max_to_try)
    assert result.count == count


def test_written_count_wraps():
    assert written_count(5327648726751) == 1889279711
    assert written_count(2 ** 31) == 2147483647


def test_bridged_furans_aromatic():
    smiles = "NCC1=C2OC(=C1)C(=O)NCC1=CC=C(C(=O)NCC3=CC=C(C(=O)NC2)O3)O1"
    assert score(Chem.MolFromSmiles(smiles)) == pytest.approx(34.2)


# Reference counts
@pytest.mark.parametrize("smiles,count", [
    ("CCc1cc(C(=O)NCC2CCN(Cc3cccc(C#N)c3)C2)on1", 2),  # no donor next to an aromatic C=N
    ("CCCOc1ccc(N)cc1-c1nc(CC)c(CC)c(=O)[nH]1", 36),  # pyrimidinone carbons are sp2
    ("CN=NNC", 3),  # N-H is not the middle atom
])
def test_carbon_acceptor_1_3(smiles, count):
    assert tautomers(smiles, **dict(SET4, carbon_donor="BondedToAcceptor(1_3)"))[0].count == count


def test_stereo_from_coordinates():
    # SD input: E/Z from the drawing, the unspecified C=N of the input stays so
    mol = Chem.MolFromSmiles("CC(C)c1ccc(C=NNC(=O)c2ccccc2O)cc1")
    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(mol)
    mol = Chem.MolFromMolBlock(Chem.MolToMolBlock(mol), sanitize=False)
    result = TautomerEnumerator(max_tautomers=1000000, estimate=False).run(mol)
    expected = ["CC(C1C=CC(C=NN\\C(=C(/C(=O)C=C2)\\C=C2)\\O)=CC=1)C", "CC(C1C=CC(C=NNC(C2C(O)=CC=CC=2)=O)=CC=1)C",
          "CC(C1C=CC(C=N\\N=C(\\C2C(O)=CC=CC=2)/O)=CC=1)C"]
    assert sorted(Chem.MolToSmiles(t) for t in list(result)) == sorted(Chem.CanonSmiles(s) for s in expected)


def test_smiles_input_loses_ez():
    # No coordinates to recompute E/Z from, even on bonds the tautomer left alone
    _, forms = tautomers("C/C=C/C(=O)N[C@@H](C)/N=C(/S)NC")
    assert forms and not any("/" in s or "\\" in s for s in forms) and all("@" in s for s in forms)


def test_wavy_bond_stays_either_once_double():
    # The wavy C-N gives an 'either' C=N in the imine tautomer; the C=C next to it keeps its E/Z
    mol = Chem.MolFromSmiles("O=C/C=C/NC")
    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(mol)
    lines = Chem.MolToMolBlock(mol).split("\n")
    i = next(k for k, line in enumerate(lines) if line.split()[:3] == ["4", "5", "1"])
    lines[i] = lines[i][:9] + "  4"
    result = TautomerEnumerator().run(Chem.MolFromMolBlock("\n".join(lines), sanitize=False))
    assert sorted(Chem.MolToSmiles(t) for t in list(result)) == ["CN/C=C/C=O", "CN=C/C=C/O"]


def test_stereo_of_diene_drawn_with_h():
    # From a macrolide drawn with explicit H: without them RDKit cannot set the bond between the two C=C
    atoms = [("N", -4.9367, -3.5525), ("O", -6.2183, -1.5904), ("O", -7.5478, -4.7281), ("C", -3.5077, 0.1935),
             ("C", -6.2296, -2.7903), ("C", -7.5365, -3.5281), ("C", -8.8294, -2.7659), ("C", -3.63, -2.85),
             ("C", -4.84, -2.06), ("C", -4.84, -0.5), ("C", -6.05, 0.39), ("C", -3.63, 1.94), ("C", -2.43, 2.73),
             ("H", -4.946, -4.5525), ("H", -4.4874, -0.0072), ("H", -4.3842, 0.675), ("H", -3.1633, -0.7453),
             ("H", -9.7003, -3.2575), ("H", -9.6906, -2.2577), ("H", -8.82, -1.766), ("H", -2.7584, -3.3403),
             ("H", -5.7194, -2.5361), ("H", -5.0659, 0.2127), ("H", -4.5103, 2.4144), ("H", -1.5935, 3.278)]
    bonds = [(5, 1, 1), (8, 1, 1), (5, 2, 2), (6, 3, 2), (4, 10, 1), (5, 6, 1), (6, 7, 1), (8, 9, 1), (9, 10, 2),
             (10, 11, 1), (11, 12, 2), (12, 13, 1), (14, 1, 1), (4, 15, 1), (4, 16, 1), (4, 17, 1), (7, 18, 1),
             (7, 19, 1), (7, 20, 1), (8, 21, 1), (9, 22, 1), (11, 23, 1), (12, 24, 1), (13, 25, 1)]
    block = "\n  test  2D\n\n%3d%3d  0  0  0  0            999 V2000\n" % (len(atoms), len(bonds))
    block += "".join("%10.4f%10.4f    0.0000 %-3s 0  0\n" % (x, y, s) for s, x, y in atoms)
    block += "".join("%3d%3d%3d  0\n" % bond for bond in bonds) + "M  END\n"
    mol = Chem.MolFromMolBlock(block, sanitize=False, removeHs=False)
    result = TautomerEnumerator().run(mol)
    assert [Chem.MolToSmiles(t) for t in list(result)] == [
        "C/C=C\\C(C)=C\\CNC(=O)C(C)=O", "C/C=C\\C(C)=C\\C/N=C(\\O)C(C)=O"]


def test_no_stereo_on_axis():
    # The N-N bond is drawn in line with C=N, so that bond has no E/Z
    atoms = [("C", -2.2958, 1.8083), ("N", -2.8125, 1.5083), ("N", -3.4125, 1.5083), ("C", -4.0208, 1.5083),
             ("O", -4.3125, 2.025), ("C", -4.3125, 0.9875), ("O", -2.2958, 2.4083), ("C", -1.7708, 1.5083)]
    bonds = [(2, 1, 1), (3, 2, 1), (4, 3, 1), (5, 4, 2), (6, 4, 1), (7, 1, 2), (8, 1, 1)]
    block = "\n  test  2D\n\n%3d%3d  0  0  0  0            999 V2000\n" % (len(atoms), len(bonds))
    block += "".join("%10.4f%10.4f    0.0000 %-3s 0  0\n" % (x, y, s) for s, x, y in atoms)
    block += "".join("%3d%3d%3d  0\n" % bond for bond in bonds) + "M  END\n"
    result = TautomerEnumerator().run(Chem.MolFromMolBlock(block, sanitize=False, removeHs=False))
    assert [Chem.MolToSmiles(t) for t in list(result)] == [
        "CC(=O)NNC(C)=O", "CC(=O)NN=C(C)O", "CC(=O)N/N=C(/C)O", "CC(O)=N/N=C(/C)O"]


@pytest.mark.parametrize("smiles,expected", [
    ("C1(SC2=NC(C)=NN2)CS(=O)(=O)C=C1", ["Cc1nnc(SC2C=CS(=O)(=O)C2)[nH]1", "Cc1n[nH]c(SC2C=CS(=O)(=O)C2)n1",
                                         "Cc1nc(SC2C=CS(=O)(=O)C2)n[nH]1"]),
    ("O=C1CC2=CC=CC=C2C(=O)N1", ["O=C1N=C(O)Cc2ccccc21", "O=C1Cc2ccccc2C(O)=N1", "O=C1Cc2ccccc2C(=O)N1"]),
    ("CC(C)CCN=C(S)NC1=CC=CC=C1F", ["CC(C)CCNC(S)=Nc1ccccc1F", "CC(C)CCNC(=S)Nc1ccccc1F", "CC(C)CCN=C(S)Nc1ccccc1F"]),
    # Two zones: the one holding the lowest numbered atom varies fastest
    ("C1=CC=C2C(=C1)N(C=C(C(=O)NC1=CC=CC=C1C)C(C)=O)C(=S)N2",
     ["CC(=O)C(=Cn1c(S)nc2ccccc21)C(O)=Nc1ccccc1C", "CC(=O)C(=Cn1c(=S)[nH]c2ccccc21)C(O)=Nc1ccccc1C",
      "CC(=O)C(=Cn1c(S)nc2ccccc21)C(=O)Nc1ccccc1C", "CC(=O)C(=Cn1c(=S)[nH]c2ccccc21)C(=O)Nc1ccccc1C"]),
])
def test_order(smiles, expected):
    # Tautomer order follows the input atom order (reference output from SD files)
    result = TautomerEnumerator(max_tautomers=1000000, estimate=False).run(Chem.MolFromSmiles(smiles, sanitize=False))
    ours = [Chem.MolToSmiles(t, isomericSmiles=False) for t in result.generate()]
    assert ours == [Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False) for s in expected]


def test_order_ring_closure():
    # From SMILES, a ring closure bond comes where its digit closes the ring
    result = TautomerEnumerator(**SET4).run(Chem.MolFromSmiles("c1(nc[nH]c1)C(=O)CCCCCCC(C)C", sanitize=False))
    expected = ["CC(C)CCCCCCC(=O)C1C=NC=N1", "CC(C)CCCCCCC(=O)C1=NCN=C1", "CC(C)CCCCCCC(=O)C1=NC=NC1",
          "CC(C)CCCCCCC(=O)c1cnc[nH]1", "CC(C)CCCCCCC(=O)c1c[nH]cn1", "CC(C)CCCCCCC(O)=C1C=NC=N1"]
    assert [Chem.MolToSmiles(t) for t in result.generate()] == [Chem.CanonSmiles(s) for s in expected]


def test_input_kekule_form():
    # The C=[O+] bond of the input stays, so only the aniline ring changes
    assert tautomers("C12=C(C=CC(N(CC)CC)=C1)C(C)=CC(NC3C=CC=CC=3)=[O+]2", **SET4)[0].count == 4


def test_n_oxide_acceptor():
    _, forms = tautomers("NC1C=CN(=O)=CC=1", **SET4)
    assert len(forms) == 4 and "N=C1C=CN(=O)C=C1" in forms


def test_isotopes_off_donors_kept():
    _, forms = tautomers(r"N1(C([2H])([2H])[2H])\C(\SC=C1)=N\C(=S)NC", **SET4)
    assert len(forms) == 2 and all("[2H]" in f for f in forms)


def test_isotopes_move_with_h():
    _, forms = tautomers("[3H]OC1=CC=CC=C1", **SET4)
    assert set(forms) == {"[3H]Oc1ccccc1", "[3H]C1C=CC=CC1=O", "[3H]C1C=CC(=O)C=C1"}
    # Isotopes go to newly protonated atoms in atom order, the H that stays keeps its own
    _, forms = tautomers("[2H]C1(C2=CC=CC=C2)C(C(=O)OC)=C(C)NC(C)=C1C(=O)OC", **SET4)
    assert len(forms) == 41 and "[2H]C(O)(OC)c1c(C)nc(C)c(C(=O)OC)c1-c1ccccc1" in forms


def test_isotope_acid():
    # A labelled acid H moves between both oxygens
    assert tautomers("[2H]OC(=O)C1=CC=CC=C1", **SET4)[0].count == 2


@pytest.mark.parametrize("smiles,count,charge", [
    ("OC(O)=O", 3, False),  # Diamides only restricts amide NH
    ("[N+]1(=CC=C(N(C)C)C=C1)CC2=CC=CC=C2", 2, True),  # 4-dimethylaminopyridinium
    (r"[N+]1(C=CSC=1\N=C\N(C)C)CC(C2=CC=CC=C2)=O", 6, True),  # carbon donors of the input in all charge forms
    ("N1(C=[N+](C=N1)N)C(C)C(=O)C2=CC=C(Cl)C=C2Cl", 3, True),
    ("N(C(=O)C[N+]1C=CC(N(C)C)=CC=1)(C2C=CC=CC=2)C3C=CC=CC=3", 1, False),  # unbalanced charges: no tautomers
    (r"CN(C1C=C[N+](CCC[N+]2C=CC(C=NOCC3C(Cl)=CC=CC=3Cl)=CC=2)=CC=1)C", 1, False),
    ("C12C(CCC(=NON3)C1=3)=[N+](N(C4=CC=CC=C4)N=2)[O-]", 1, False),  # N-oxide N+ keeps its charge
    ("CN(C)c1cc[n+](Cc2ccc(-c3ccc(Cn4cnc(N)c5ncnc4-5)cc3)cc2)cc1", 1, False),  # amine of an H zone unbalances
    ("CN(C)c1cc[n+](OC(=O)N2CCCCC2)cc1", 2, True),  # not the amine of a zone without mobile H
    ("CCN(CC)CC[n+]1ccc2c(C)c3[nH]c4ccccc4c3c(C)c2c1", 17, False),  # nor an amine without sp2 neighbours
])
def test_charges(smiles, count, charge):
    result = tautomers(smiles, **SET3)[0]
    assert (result.count, result.charge) == (count, charge)


def test_enediol_like_acid():
    assert tautomers("CNC(=N)C(C(=O)O)=C(O)O", **SET3)[0].count == 2


def test_kekule_in_bond_order():
    forms = tautomers("O=[N+]([O-])c1ccc2ccc3ccc(O)c4ccc1c2c34", **SET3)[1]
    assert len(forms) == 9 and Chem.CanonSmiles("O=C1C=CC2=C3C1=CC=C1C([N+](=O)[O-])=CC=C(C=C2)C13") in forms


def test_input_among_tautomers():
    smiles = "Nc1nc2[nH]cnc2c(=O)[nH]1"
    assert Chem.CanonSmiles(smiles) in tautomers(smiles)[1]


def test_guanine_forms():
    _, forms = tautomers("Nc1nc2[nH]cnc2c(=O)[nH]1")
    assert len(set(forms)) == 15
    assert Chem.CanonSmiles("Nc1nc(O)c2[nH]cnc2n1") in forms


def test_estimate_fails():
    # Tannic acid has 1024 tautomers but an estimate above 10000
    tannic = ("O=C(Oc1cc(cc(O)c1O)C(=O)OCC1OC(OC(=O)c2cc(O)c(O)c(OC(=O)c3cc(O)c(O)c(O)c3)c2)C(OC(=O)c2cc(O)"
              "c(O)c(OC(=O)c3cc(O)c(O)c(O)c3)c2)C(OC(=O)c2cc(O)c(O)c(OC(=O)c3cc(O)c(O)c(O)c3)c2)C1OC(=O)c1cc"
              "(O)c(O)c(OC(=O)c2cc(O)c(O)c(O)c2)c1)c1cc(O)c(O)c(O)c1")
    mol = Chem.MolFromSmiles(tannic)
    assert TautomerEnumerator().run(mol).failed
    assert TautomerEnumerator(estimate=False).run(mol).count == 1024


def test_unsanitizable():
    mol = mol_from_smiles("CC(NC1CC(C)(C)[N](=O)C(C)(C)C1)=O")
    assert TautomerEnumerator().run(mol).count == 2


def _same(smiles):
    back = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(back) if back is not None else smiles


@pytest.mark.parametrize("smiles", [
    "Nc1nc2[nH]cnc2c(=O)[nH]1",
    "C[C@H](N)C(=O)NC1=NC=CC(=O)N1",
    "N[C@@H](CC1=CN=CN1)C(O)=O",
    "OC1=CC=CC=N1.CC(=O)CC(C)=O",
    "O=C1NC(=O)C2=C1C1=C(N2)C=CC2=C1NC(=O)N2",
    "CC(NC1CC(C)(C)[N](=O)C(C)(C)C1)=O",
    "[2H]OC1=CC=CC=N1",
    "CC1=CC(=O)N=C(N)N1.[Na+].[Cl-]",
])
def test_smiles_and_scores_match_molecules(smiles):
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    mols = list(TautomerEnumerator().run(Chem.Mol(mol)))
    fast = list(TautomerEnumerator(smiles=True, score=True).run(Chem.Mol(mol)))
    assert [_same(s) for s, _ in fast] == [Chem.MolToSmiles(m) for m in mols]
    assert [v for _, v in fast] == [score(m) for m in mols]
    assert list(TautomerEnumerator(smiles=True).run(Chem.Mol(mol))) == [s for s, _ in fast]
    assert [Chem.MolToSmiles(m) for m, _ in TautomerEnumerator(score=True).run(Chem.Mol(mol))] == \
        [Chem.MolToSmiles(m) for m in mols]


def test_smiles_from_sd_input():
    mol = Chem.MolFromSmiles("CC(=O)NN=CC1=CC=CC=N1")
    rdDepictor.Compute2DCoords(mol)
    sd = Chem.MolFromMolBlock(Chem.MolToMolBlock(mol), sanitize=False, removeHs=False)
    mols = [Chem.MolToSmiles(m) for m in TautomerEnumerator().run(Chem.Mol(sd))]
    assert list(TautomerEnumerator(smiles=True).run(Chem.Mol(sd))) == mols


def test_enumerate_and_canonicalize():
    mol = Chem.MolFromSmiles("O=C1C=CC=CN1", sanitize=False)
    tautomers = TautomerEnumerator().enumerate(Chem.Mol(mol))
    assert len(tautomers) == 2 and all(isinstance(t, Chem.Mol) for t in tautomers)
    pairs = TautomerEnumerator(smiles=True, score=True).enumerate(Chem.Mol(mol))
    best, value = TautomerEnumerator(smiles=True, score=True).canonicalize(Chem.Mol(mol))
    assert best == "Oc1ccccn1" and value == max(v for _, v in pairs)
    assert Chem.MolToSmiles(TautomerEnumerator().canonicalize(Chem.Mol(mol))) == best
    assert TautomerEnumerator(smiles=True).enumerate(Chem.MolFromSmiles("CCO", sanitize=False)) == ["CCO"]
    assert TautomerEnumerator(smiles=True).canonicalize(Chem.MolFromSmiles("CCO", sanitize=False)) == "CCO"
    failed = Chem.MolFromSmiles("Oc1cccc1", sanitize=False)
    assert TautomerEnumerator().enumerate(failed) == [] and TautomerEnumerator().canonicalize(failed) is None


def test_unknown_option():
    with pytest.raises(ValueError):
        TautomerEnumerator(amides="Some")
