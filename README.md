# papyrus-tautomers

Tautomer enumeration after Sayle & Delany (EuroMUG99), built on RDKit.

```python
from rdkit import Chem
from papyrus_tautomers import TautomerEnumerator

mol = Chem.MolFromSmiles("Nc1nc2[nH]cnc2c(=O)[nH]1", sanitize=False)
enumerator = TautomerEnumerator()
tautomers = enumerator.enumerate(mol)  # all tautomers, in TautomerIndex order
best = enumerator.canonicalize(mol)  # the canonical tautomer

TautomerEnumerator(smiles=True, score=True).canonicalize(mol)  # ('Nc1nc(O)c2[nH]cnc2n1', 17.9)
```

`enumerate` gives an empty list when there are more than `max_tautomers` tautomers, and `canonicalize` gives `None`; a molecule without tautomers gives itself.
`run` returns the full result instead, with `count`, `failed` and `canonical()`.

Defaults match the settings used for Papyrus: at most 10,000 tautomers (estimated), no carbon donors, all amides tautomerized, no charge tautomers.
Other options: `carbon_donor`, `sp2_acceptors`, `amides` (`"All"`, `"Diamides"`, `"None"`), `charges` and `isotopes`.
Pass molecules parsed with `sanitize=False` so that tautomers keep the Kekulé form of the input where they can.
Tautomers come in a fixed index order, which follows the input atom and bond order, so pass molecules straight from the SMILES or SD parser; molecules read from SD files also get E/Z from their 2D coordinates.

Tautomers are RDKit molecules by default. With `smiles=True` they come as SMILES (not RDKit-canonical), written straight from the search by compiled kernels without building molecules, over a thousand times faster on molecules with many tautomers.
With `score=True` both methods also give the score of each tautomer, as `(tautomer, score)`; the higher the score, the more favoured the tautomer.

The score ranks tautomers, and the canonical tautomer is the top scoring one (`fragment=True` for the fragment-based one).
Ties are broken by the smallest canonical SMILES from `papyrus_tautomers.canon`, a Daylight-style canonical SMILES.

The original slides are kept in `docs/reference/sayle_delany_1999/`.
