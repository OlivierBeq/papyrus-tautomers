"""Comparison of our tautomers with reference output."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from rdkit import Chem, RDLogger

from .enumerate import TautomerEnumerator, mol_from_smiles

RDLogger.DisableLog("rdApp.*")


def canon(smiles, stereo=True):
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    mol = Chem.RemoveHs(mol, sanitize=False)
    if not stereo:
        Chem.RemoveStereochemistry(mol)
        for bond in mol.GetBonds():
            bond.SetBondDir(Chem.BondDir.NONE)
    return Chem.MolToSmiles(mol)


def ref_groups(ref):
    """Map of molecule id to its reference tautomer SMILES; an empty list for no tautomers."""
    groups = {}
    for mol_id, rows in ref.groupby("molecule_id", sort=False):
        rows = rows.sort_values("TautomerIndex")
        groups[mol_id] = [] if rows["NumberOfTautomers"].isna().all() else rows["Smiles"].tolist()
    return groups


def compare_one(mol_id, smiles, expected, enumerator=None):
    """Compare one molecule; expected is None when the reference failed it."""
    enumerator = enumerator or TautomerEnumerator()
    row = {"molecule_id": mol_id, "smiles": smiles, "ref_failed": expected is None,
           "ref_count": None if expected is None else max(len(expected), 1)}
    mol = mol_from_smiles(smiles) if smiles else None
    if mol is None:
        row.update(error="unparsable", ok=row["ref_failed"] or row["ref_count"] == 1)
        return row
    try:
        result = enumerator.enumerate(mol)
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", ok=False)
        return row
    row.update(our_failed=result.failed, our_count=None if result.failed else result.count,
               estimate=result.estimate)
    if result.failed or expected is None:
        row["ok"] = result.failed == (expected is None)
        return row
    ours = [Chem.MolToSmiles(t) for t in result.tautomers] if result.count > 1 else []
    theirs_flat = [canon(s, False) for s in expected]
    ours_flat = [canon(s, False) for s in ours]
    row["count_ok"] = len(ours) == len(expected)
    row["set_ok"] = sorted(ours_flat) == sorted(theirs_flat)
    row["order_ok"] = ours_flat == theirs_flat
    row["stereo_ok"] = sorted(canon(s) for s in ours) == sorted(canon(s) for s in expected)
    row["ok"] = row["count_ok"] and row["set_ok"]
    if not row["set_ok"]:
        row["missing"] = ".".join(sorted(set(theirs_flat) - set(ours_flat)))
        row["extra"] = ".".join(sorted(set(ours_flat) - set(theirs_flat)))
    return row


def _compare_chunk(items):
    enumerator = TautomerEnumerator()
    return [compare_one(*item, enumerator) for item in items]


def compare(original, ref, ids=None, jobs=1, chunk=200):
    """Compare all (or the given) molecules of original against reference output."""
    groups = ref_groups(ref)
    smiles = dict(zip(original["molecule_id"], original["Smiles"]))
    ids = list(smiles) if ids is None else list(ids)
    items = [(i, smiles[i], groups.get(i)) for i in ids]
    chunks = [items[k:k + chunk] for k in range(0, len(items), chunk)]
    if jobs == 1:
        rows = [r for c in chunks for r in _compare_chunk(c)]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            rows = [r for res in pool.map(_compare_chunk, chunks) for r in res]
    return pd.DataFrame(rows)
