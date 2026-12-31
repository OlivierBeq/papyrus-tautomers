<div align="center">

  <img src="https://raw.githubusercontent.com/OlivierBeq/papyrus-tautomers/main/figures/papyrus-tautomers-wordmark.png" alt="papyrus-tautomers logo" width="266">

  # 🔀 papyrus-tautomers

  [![PyPI version](https://img.shields.io/pypi/v/papyrus-tautomers.svg)](https://pypi.org/project/papyrus-tautomers/)
  [![Supported Python versions](https://img.shields.io/pypi/pyversions/papyrus-tautomers.svg)](https://pypi.org/project/papyrus-tautomers/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
  [![Tests](https://github.com/OlivierBeq/papyrus-tautomers/actions/workflows/ci.yml/badge.svg)](https://github.com/OlivierBeq/papyrus-tautomers/actions/workflows/ci.yml)
  [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
</div>

A fast tautomer enumerator and canonicalizer built on RDKit, implementing the mobile-H algorithm of **Sayle & Delany** (EuroMUG99).
It gives the Papyrus dataset an open-source way to standardize tautomers, a task otherwise handled by tools such as Pipeline Pilot's *Enumerate Tautomers* component.

## ✨ Features

- 🧪 **Sayle–Delany enumeration**: a constrained depth-first search moves H atoms (and optionally charges) between donors and acceptors, zone by zone.
- 🔢 **Deterministic order**: tautomers come in a fixed index order that follows the input atom and bond order; symmetry-related forms are kept apart.
- 🏆 **Canonical tautomer**: the top scoring tautomer, ties broken by Daylight-style canonical SMILES.
- 🚀 **Fast on one core**: compiled kernels (numba) write tautomer SMILES straight from the search, below a microsecond per tautomer.
- ⚙ **Configurable**: carbon donors, sp2 acceptors, amides, charge tautomers, isotopic H and size limits.
- 🧬 **Stereo aware**: stereocentres are kept, and double bonds get E/Z from the 2D coordinates of SD input.

## 📦 Installation

```bash
pip install papyrus-tautomers
```

## 🛠 Requirements

- Python 3.11+
- [RDKit](https://www.rdkit.org/docs/Install.html)
- [numba](https://numba.pydata.org/)

## 💡 Usage

### Quickstart

```python
from rdkit import Chem
from papyrus_tautomers import TautomerEnumerator

mol = Chem.MolFromSmiles("Nc1nc2[nH]cnc2c(=O)[nH]1", sanitize=False)
enumerator = TautomerEnumerator()

tautomers = enumerator.enumerate(mol)  # 15 RDKit molecules, in tautomer index order
best = enumerator.canonicalize(mol)    # the canonical tautomer
```

### SMILES and scores

`smiles=True` returns SMILES instead of molecules; they are written without building any molecule, which is much faster.
`score=True` pairs each tautomer with its score: the higher the score, the more favoured the tautomer.

```python
enumerator = TautomerEnumerator(smiles=True, score=True)

enumerator.canonicalize(mol)
# ('Nc1nc(O)c2[nH]cnc2n1', 17.9)

enumerator.enumerate(mol)[:2]
# [('NC=1NC=2NC=NC2C(=O)N1', 11.4), ('NC=1NC2=NC=NC2=C(O)N1', 17.4)]
```

A molecule without tautomers gives itself. A molecule with more than `max_tautomers` tautomers gives an empty list from `enumerate` and `None` from `canonicalize`.

### Options

| Option | Default | What it does |
|---|---|---|
| `max_tautomers` | `10000` | Give up on molecules with more tautomers (`0` for no limit) |
| `estimate` | `True` | Compare an upper estimate of the count to `max_tautomers`, before enumerating |
| `carbon_donor` | `"Never"` | Carbons that can give an H: `"Never"`, `"BondedToOneOrMoreTautomericAtom"`, `"BondedToTwoOrMoreTautomericAtoms"`, `"BondedToAcceptor(1_3)"` |
| `sp2_acceptors` | `False` | Make all sp2 carbons acceptors |
| `amides` | `"All"` | Amides to tautomerize: `"All"`, `"Diamides"` or `"None"` |
| `charges` | `False` | Also move charges, giving charge tautomers |
| `isotopes` | `False` | Handle isotopic H, which move only from donors |
| `max_to_try` | `0` | Stop the search of a zone after this many tries (`0` for no limit) |
| `fragment` | `False` | Pick the canonical tautomer fragment by fragment |
| `smiles` | `False` | Return SMILES instead of RDKit molecules |
| `score` | `False` | Also return the score of each tautomer |

<details>
<summary><strong>Input molecules</strong></summary>

Parse molecules with `sanitize=False`: tautomers then keep the Kekulé form of the input where they can.
The tautomer index follows the input atom and bond order, so pass molecules straight from the SMILES or SD parser rather than after reordering them.
Molecules read from SD files get the E/Z of their double bonds from their 2D coordinates.

```python
supplier = Chem.SDMolSupplier("molecules.sdf", sanitize=False, removeHs=False)
canonical = [enumerator.canonicalize(mol) for mol in supplier]
```
</details>

<details>
<summary><strong>Full results</strong></summary>

`run` returns a `TautomerResult` holding the tautomer count, whether the molecule failed and its canonical tautomer, with the tautomers built lazily as it is iterated.

```python
result = TautomerEnumerator().run(mol)
result.count        # 15
result.failed       # False
result.canonical()  # RDKit molecule
```
</details>

## 📊 Performance

On one core, over 58 drug-like molecules with 30,038 tautomers:

| Output | Time per tautomer |
|---|---:|
| SMILES | 0.8 µs |
| SMILES and scores | 2.4 µs |

## 📚 Learn more

- R. Sayle and J. Delany, *Canonicalization and Enumeration of Tautomers*, EuroMUG99. [Slides (PDF)](docs/reference_sayle_delany_1999.pdf).
- [Papyrus-scripts](https://github.com/OlivierBeq/Papyrus-scripts), to work with the Papyrus bioactivity dataset.

## 📄 License

This project is licensed under the [MIT License](LICENSE).
