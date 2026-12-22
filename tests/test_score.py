import pytest
from rdkit import Chem

from papyrus_tautomers import TautomerEnumerator
from papyrus_tautomers.canon import canonical_smiles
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


# Reference canonical SMILES
@pytest.mark.parametrize("ref", [
    "O=C(NC1CCN(Cc2ccccc2)CC1)C3=C4CCC5=CC=CCC5=C4N=N3",
    "Oc1ccc(C=C2SC(=NC2=O)N=C3C=CC(Cl)C=C3)cc1",
    "COc1ccc(cc1)c2cc(N=C(O)CCCCN3CCCNCC3)n[nH]2",
    "Cc1ccc(C=NN=C2Nc3cccc(C)c3S2)cc1",
    "NC(=N)NCCCCOC(=O)c1occc1",
    "CCCNC(=S)NCCCCCc1c[nH]cn1",
])
def test_reference_canonical_smiles(ref):
    assert canonical_smiles(Chem.MolFromSmiles(ref)) == ref


def test_canonical_top_score():
    result = TautomerEnumerator().enumerate(Chem.MolFromSmiles("Oc1ccccn1"))
    assert Chem.MolToSmiles(result.canonical()) == "Oc1ccccn1"


def test_canonical_no_tautomers():
    result = TautomerEnumerator().enumerate(Chem.MolFromSmiles("CCO"))
    assert Chem.MolToSmiles(result.canonical()) == "CCO"


def test_fragment_canonical():
    # Two independent zones: each picks its own best form
    mol = Chem.MolFromSmiles("Oc1ccccn1.CC(=O)NC")
    fragment = TautomerEnumerator(fragment=True).enumerate(mol).canonical()
    assert Chem.MolToSmiles(fragment) == Chem.MolToSmiles(TautomerEnumerator().enumerate(mol).canonical())
