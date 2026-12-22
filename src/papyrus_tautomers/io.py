"""Reading and writing tautomer tables as tab-separated files."""

import pandas as pd
from rdkit import Chem


def read_table(path):
    """Read a table, skipping any lines before the molecule_id header."""
    with open(path, encoding="utf-8-sig") as fh:
        for skip, line in enumerate(fh):
            if line.startswith("molecule_id"):
                break
    df = pd.read_csv(path, sep="\t", skiprows=skip, encoding="utf-8-sig",
                     dtype={"molecule_id": str, "Smiles": str},
                     keep_default_na=False, na_values={"TautomerIndex": [""], "NumberOfTautomers": [""],
                                                       "TautomerScore": [""]})
    return df


def written_count(count):
    """A count as tables hold it: its low 32 bits as a signed int, 2147483647 when negative."""
    low = count & 0xFFFFFFFF
    return 2147483647 if low >= 2 ** 31 else low


def to_records(mol_id, result, smiles=None):
    """Table rows; a molecule without tautomers keeps empty index and count."""
    if result.failed:
        return []
    if result.count < 2:
        return [{"molecule_id": mol_id, "Smiles": smiles or Chem.MolToSmiles(result.tautomers[0]),
                 "TautomerIndex": None, "NumberOfTautomers": None}]
    return [{"molecule_id": mol_id, "Smiles": Chem.MolToSmiles(t), "TautomerIndex": i,
             "NumberOfTautomers": written_count(result.count)} for i, t in enumerate(result.tautomers, 1)]
