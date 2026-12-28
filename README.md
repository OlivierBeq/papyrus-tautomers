# papyrus-tautomers

Tautomer enumeration after Sayle & Delany (EuroMUG99), built on RDKit.

```python
from rdkit import Chem
from papyrus_tautomers import TautomerEnumerator

result = TautomerEnumerator().enumerate(Chem.MolFromSmiles("Nc1nc2[nH]cnc2c(=O)[nH]1"))
print(result.count, [Chem.MolToSmiles(t) for t in result.tautomers])
```

Defaults match the settings used for Papyrus: at most 10,000 tautomers (estimated), no carbon donors, all amides tautomerized, no charge tautomers.
Other options: `carbon_donor`, `sp2_acceptors`, `amides` (`"All"`, `"Diamides"`, `"None"`), `charges` and `isotopes`.
Pass molecules parsed with `sanitize=False` so that tautomers keep the Kekulé form of the input where they can.
Tautomers come in a fixed index order, which follows the input atom and bond order, so pass molecules straight from the SMILES or SD parser; molecules read from SD files also get E/Z from their 2D coordinates.

Tautomers are RDKit molecules by default. With `smiles=True` they come as Kekulé SMILES in TautomerIndex order (not RDKit-canonical), written straight from the search by compiled kernels without building molecules, and `scores=True` yields `(tautomer, score)` pairs; together they are several hundred times faster on molecules with many tautomers.

`papyrus_tautomers.score.score(mol)` scores a tautomer, and `result.canonical()` gives the top scoring tautomer (`fragment=True` for the fragment-based one).
Ties are broken by the smallest canonical SMILES from `papyrus_tautomers.canon`, a Daylight-style canonical SMILES.

The original slides are kept in `docs/reference/sayle_delany_1999/`.
