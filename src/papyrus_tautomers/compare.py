"""Comparison of our tautomers with reference output."""

from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from rdkit import Chem, RDLogger

from .enumerate import TautomerEnumerator, mol_from_smiles
from .io import written_count

RDLogger.DisableLog("rdApp.*")


def read_input(text, sanitize=True):
    """Molecule from a SMILES or a mol block."""
    if "\n" in text:
        return Chem.MolFromMolBlock(text, sanitize=sanitize, removeHs=False)
    return mol_from_smiles(text) if sanitize else Chem.MolFromSmiles(text, sanitize=False)


def canon(smiles, stereo=True):
    return canon_pair(smiles)[0 if stereo else 1]


def canon_pair(smiles):
    """Canonical SMILES with and without stereo."""
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None, None
    # RDKit aromaticity can depend on atom order: round trip until the SMILES settles
    for _ in range(3):
        again = Chem.MolToSmiles(mol)
        if again == smiles:
            break
        smiles, mol = again, mol_from_smiles(again)
    mol = Chem.RemoveHs(mol, sanitize=False)
    _bridged_furans(mol)
    with_stereo = Chem.MolToSmiles(mol)
    Chem.RemoveStereochemistry(mol)
    for bond in mol.GetBonds():
        bond.SetBondDir(Chem.BondDir.NONE)
    return with_stereo, Chem.MolToSmiles(mol)


def _bridged_furans(mol):
    """Mark aromatic the furans RDKit leaves aliphatic depending on atom order, so SMILES stay canonical."""
    Chem.GetSymmSSSR(mol)
    kek = Chem.Mol(mol)
    try:
        Chem.Kekulize(kek, clearAromaticFlags=True)
    except Chem.rdchem.KekulizeException:
        return
    atoms = _five_rings(kek)
    info = mol.GetRingInfo()
    for ring, bonds in zip(info.AtomRings(), info.BondRings()):
        if len(ring) == 5 and set(ring) <= atoms and not all(mol.GetAtomWithIdx(a).GetIsAromatic() for a in ring):
            for a in ring:
                mol.GetAtomWithIdx(a).SetIsAromatic(True)
            for b in bonds:
                mol.GetBondWithIdx(b).SetIsAromatic(True)
                mol.GetBondWithIdx(b).SetBondType(Chem.BondType.AROMATIC)


def _five_rings(kek):
    """Furans, thiophenes and pyrroles of a Kekulé form."""
    atoms = set()
    for ring in kek.GetRingInfo().AtomRings():
        if len(ring) != 5:
            continue
        doubles = [[b for b in kek.GetAtomWithIdx(a).GetBonds() if b.GetBondType() == Chem.BondType.DOUBLE]
                   for a in ring]
        if any(len(d) > 1 or d and d[0].GetOtherAtomIdx(a) not in ring for a, d in zip(ring, doubles)):
            continue
        plain = [kek.GetAtomWithIdx(a) for a, d in zip(ring, doubles) if not d]
        if len(plain) == 1 and plain[0].GetAtomicNum() in (7, 8, 16, 34) and not plain[0].GetFormalCharge():
            atoms.update(ring)
    return atoms


def ref_groups(ref):
    """Map of molecule id to its reference tautomers as (SMILES, score) pairs; an empty list for no tautomers.

    For a canonical tautomer export, the map is to (SMILES, number of tautomers or None) instead.
    """
    groups = {}
    if "CanonicalTautomer" in ref:
        for mol_id, smiles, count in zip(ref["molecule_id"], ref["Smiles"], ref["NumberOfTautomers"]):
            groups[mol_id] = smiles, None if pd.isna(count) else int(count)
        return groups
    scored = "TautomerScore" in ref
    for mol_id, rows in ref.groupby("molecule_id", sort=False):
        rows = rows.sort_values("TautomerIndex")
        scores = rows["TautomerScore"] if scored else [None] * len(rows)
        groups[mol_id] = [] if rows["NumberOfTautomers"].isna().all() else list(zip(rows["Smiles"], scores))
    return groups


def compare_canonical(mol_id, smiles, expected, enumerator=None):
    """Compare our canonical tautomer and count with the reference; expected is None when it failed."""
    enumerator = enumerator or TautomerEnumerator()
    row = {"molecule_id": mol_id, "smiles": smiles, "ref_failed": expected is None}
    mol = read_input(smiles) if smiles else None
    if mol is None:
        row.update(error="unparsable", ok=True)
        return row
    row["smiles"] = Chem.MolToSmiles(mol)
    try:
        result = enumerator.enumerate(read_input(smiles, sanitize=False))
        canonical = result.canonical()
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", ok=False)
        return row
    row.update(our_failed=result.failed, our_count=None if result.failed else result.count)
    if result.failed or expected is None:
        row["ok"] = result.failed == (expected is None)
        return row
    ref_smiles, ref_count = expected
    row["ref_count"] = ref_count or 1
    row["count_ok"] = row["ref_count"] == written_count(result.count)
    ours, theirs = canon_pair(Chem.MolToSmiles(canonical))[1], canon_pair(ref_smiles)[1]
    row["canonical_ok"] = ours == theirs
    row["ok"] = row["count_ok"] and row["canonical_ok"]
    if not row["canonical_ok"]:
        row["ref_canonical"], row["our_canonical"] = theirs, ours
    return row


def compare_one(mol_id, smiles, expected, enumerator=None, max_structures=20000):
    """Compare one molecule; expected is None when the reference failed it.

    Above max_structures tautomers only the counts are compared, to bound memory.
    """
    from .score import score
    enumerator = enumerator or TautomerEnumerator()
    row = {"molecule_id": mol_id, "smiles": smiles, "ref_failed": expected is None,
           "ref_count": None if expected is None else max(len(expected), 1)}
    mol = read_input(smiles) if smiles else None
    if mol is None:
        row.update(error="unparsable", ok=row["ref_failed"] or row["ref_count"] == 1)
        return row
    row["smiles"] = Chem.MolToSmiles(mol)
    try:
        # Unsanitized, so that onium rings keep their Kekulé form
        result = enumerator.enumerate(read_input(smiles, sanitize=False))
    except Exception as exc:
        row.update(error=f"{type(exc).__name__}: {exc}", ok=False)
        return row
    row.update(our_failed=result.failed, our_count=None if result.failed else result.count,
               estimate=result.estimate)
    if result.failed or expected is None:
        row["ok"] = result.failed == (expected is None)
        return row
    our_count = result.count if result.count > 1 else 0
    if max(our_count, len(expected)) > max_structures:
        row["count_ok"] = row["ok"] = our_count == len(expected)
        return row
    scored = bool(expected) and expected[0][1] is not None
    ours, our_scores = [], {}
    for t in (result if our_count else ()):
        pair = canon_pair(Chem.MolToSmiles(t))
        ours.append(pair)
        if scored:
            # Kekulé forms of one structure can score differently
            our_scores.setdefault(pair[1], []).append(score(t))
    theirs = [canon_pair(s) for s, _ in expected]
    ours_flat = [s for _, s in ours]
    theirs_flat = [s for _, s in theirs]
    row["count_ok"] = len(ours) == len(expected)
    row["set_ok"] = sorted(ours_flat) == sorted(theirs_flat)
    row["order_ok"] = ours_flat == theirs_flat
    row["stereo_ok"] = sorted(s for s, _ in ours) == sorted(s for s, _ in theirs)
    row["ok"] = row["count_ok"] and row["set_ok"]
    if scored:
        wrong = [(s, y, our_scores[s][0]) for (_, s), (_, y) in zip(theirs, expected)
                 if s in our_scores and all(abs(o - y) > 0.01 for o in our_scores[s])]
        row["score_ok"] = not wrong
        if wrong:
            row["score_diff"] = "; ".join(f"{s} ref={y:g} ours={o:g}" for s, y, o in wrong[:3])
    if not row["set_ok"]:
        row["missing"] = ".".join(sorted(set(theirs_flat) - set(ours_flat)))
        row["extra"] = ".".join(sorted(set(ours_flat) - set(theirs_flat)))
    return row


def _compare_chunk(args):
    items, options, canonical = args
    enumerator = TautomerEnumerator(**options, fragment=bool(canonical))
    if canonical is not None:
        return [compare_canonical(*item, enumerator) for item in items]
    return [compare_one(*item, enumerator) for item in items]


def compare(original, ref, ids=None, jobs=1, chunk=20, fragment=False, **options):
    """Compare all (or the given) molecules of original against reference output; options go to TautomerEnumerator.

    A canonical tautomer export is compared on canonical tautomers, fragment based if asked.
    """
    groups = ref_groups(ref)
    canonical = fragment if "CanonicalTautomer" in ref else None
    smiles = dict(zip(original["molecule_id"], original["Smiles"]))
    ids = list(smiles) if ids is None else list(ids)
    # Largest first, so that slow molecules do not come last
    size = (lambda e: (e or (None, 0))[1] or 0) if canonical is not None else (lambda e: len(e or ()))
    items = sorted(((i, smiles[i], groups.get(i)) for i in ids), key=lambda x: -size(x[2]))
    # Dealt out round-robin, so that large molecules go to different workers
    n = max(1, -(-len(items) // chunk))
    chunks = [(items[k::n], options, canonical) for k in range(n)]
    if jobs == 1:
        rows = [r for c in chunks for r in _compare_chunk(c)]
    else:
        with ProcessPoolExecutor(jobs) as pool:
            rows = [r for res in pool.map(_compare_chunk, chunks) for r in res]
    return pd.DataFrame(rows)
