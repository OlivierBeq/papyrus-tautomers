import pytest
from rdkit import Chem

from papyrus_tautomers import TautomerEnumerator
from papyrus_tautomers.enumerate import mol_from_smiles


def tautomers(smiles, **kwargs):
    result = TautomerEnumerator(**kwargs).enumerate(Chem.MolFromSmiles(smiles))
    return result, [Chem.MolToSmiles(t) for t in result.tautomers]


@pytest.mark.parametrize("smiles,count", [
    ("Nc1nc2[nH]cnc2c(=O)[nH]1", 15),  # guanine, slide 24
    ("c1c[nH]nn1", 3),  # triazole, symmetric forms kept (slide 25)
    ("CC(=O)Nc1ccccc1", 2),  # amide
    ("CC(=O)O", 1),  # carboxylic acid
    ("CC(=O)[O-]", 1),  # carboxylate
    ("OC(O)=O", 3),  # carbonic acid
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
    assert TautomerEnumerator().enumerate(mol).failed
    assert TautomerEnumerator(estimate=False).enumerate(mol).count == 1024


def test_unsanitizable():
    mol = mol_from_smiles("CC(NC1CC(C)(C)[N](=O)C(C)(C)C1)=O")
    assert TautomerEnumerator().enumerate(mol).count == 2


def test_unsupported_options():
    with pytest.raises(NotImplementedError):
        TautomerEnumerator(charges=True)
