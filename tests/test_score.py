import pytest
from rdkit import Chem

from papyrus_tautomers import TautomerEnumerator
from papyrus_tautomers.score import score


# Reference scores
@pytest.mark.parametrize("smiles, expected", [
    ("O=NC1=C2NON=C2CCC1", 0.5),
    ("COC(=O)Nc1ccccc1OC", 14.0),
    ("CNC(=O)NC1CCS(=O)(=O)C1", 3.0),
    ("CCC(Cl)(CC)C(=O)NC(=N)O", 2.0),
    ("CCCC/N=C(\\O)NCCCC", 0.0),
    ("c1csc(-c2ccn[nH]2)c1", 19.8),
    ("N=C(N)N1CCc2ccccc2C1", 12.0),
    ("CCOC(=O)NC(=S)NCCO", 11.0),
    ("CC(=O)Nc1no[nH]c1=N", 2.5),
    ("CCOC(=O)Cc1csc(=N)[nH]1", -0.5),
    ("CCOC(=O)c1cn[nH]c1N", 9.9),
    ("CN(C)c1nc(=O)n(CCO)[nH]1", 3.5),
    ("CSc1nc(=N)cc(N)[nH]1", -2.0),
    ("Nc1cccc2nccnc12", 20.0),
    ("c1cs/c(=N/C2CCCCC2)[nH]1", -1.5),
])
def test_reference_scores(smiles, expected):
    assert score(Chem.MolFromSmiles(smiles)) == pytest.approx(expected)


def test_canonical_top_score():
    result = TautomerEnumerator().enumerate(Chem.MolFromSmiles("Oc1ccccn1"))
    assert Chem.MolToSmiles(result.canonical()) == "Oc1ccccn1"


def test_canonical_no_tautomers():
    result = TautomerEnumerator().enumerate(Chem.MolFromSmiles("CCO"))
    assert Chem.MolToSmiles(result.canonical()) == "CCO"


def test_fragment_canonical():
    # Two independent zones: each picks its own best form
    mol = Chem.MolFromSmiles("Oc1ccccn1.CC(=O)NC")
    result = TautomerEnumerator().enumerate(mol)
    assert Chem.MolToSmiles(result.canonical(fragment=True)) == Chem.MolToSmiles(result.canonical())
