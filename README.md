# papyrus-tautomers

Tautomer enumeration after Sayle & Delany (EuroMUG99), built on RDKit.

```python
from rdkit import Chem
from papyrus_tautomers import TautomerEnumerator

result = TautomerEnumerator().enumerate(Chem.MolFromSmiles("Nc1nc2[nH]cnc2c(=O)[nH]1"))
print(result.count, [Chem.MolToSmiles(t) for t in result.tautomers])
```

Defaults match the settings used for Papyrus: at most 10,000 tautomers (estimated), no carbon donors, all amides tautomerized, no charge tautomers.

The original slides are kept in `docs/reference/sayle_delany_1999/`.
