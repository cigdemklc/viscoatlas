# data/

`MASTER_DATA.csv` goes here. It is not in the repository: the paper uses data
from the DIPPR Project 801 database, which is licensed and cannot be
redistributed.

## Required columns

| Column | Type | Meaning |
|---|---|---|
| `SMILES Formula` | string | Any valid SMILES. It is converted to the canonical SMILES of RDKit. Rows that cannot be parsed are dropped with a warning. |
| `T_K` | float | Temperature in K. |
| `Viscosity_mPa_s` | float | Dynamic viscosity in mPa·s. The models predict ln η. |
| `Chemical Class` | string | `alkane`, `alkene`, `cycloalkane`, `cycloalkene` or `aromatic`. Upper and lower case and spaces around the word do not matter. |

A class outside the five stops stage 1 with an error. To use other classes,
change `CLASS_ORDER` in `src/viscoatlas/config.py`.

## Optional columns

| Column | Effect |
|---|---|
| `Phase_Check` | Only rows with the value `Liquid` are kept. Without the column every row is kept. |
| `IUPAC Name` | Names of the molecules that the figures label. Without the column the figures use the canonical SMILES. |
| `DIPPR ID`, `Formula` | Kept as information. No computation uses them. |

## Order of the rows

The dataset of the paper is sorted by molecule, in the order of `molecules.csv`,
and by rising temperature for each molecule. The random and cluster test sets
depend on the order of the rows. The sizes of the dataset and of the test sets
are in the [README](../README.md#data) of the repository.

## molecules.csv

`molecules.csv` lists the 184 molecules of the paper in the order they have in
the dataset. It holds no temperature, no viscosity and no DIPPR identifier.

| Column | Meaning |
|---|---|
| `order` | position of the molecule in the dataset |
| `smiles` | canonical SMILES (RDKit) |
| `name` | chemical name |
| `cas_number` | CAS Registry Number |
| `chemical_class` | alkane, alkene, cycloalkane, cycloalkene or aromatic |
| `cluster` | Butina cluster (Morgan fingerprint, radius 2, 2,048 bits, Tanimoto threshold 0.70) |
| `cluster_split` | `train` or `test` in the cluster split |
| `cold_split` | `train and test`: the data points below 273.15 K are test data and the others training data. `train`: the molecule has no data point below 273.15 K. `excluded`: every data point is below 273.15 K, and the molecule is in neither set |

The random split divides data points, not molecules, so it has no column.

## The external dataset (Chew et al. 2024)

The external evaluation reads the file published by Chew et al. (*J. Cheminf.*
2024, 16, 31). Save it as `data/chew2024-dataset.csv`. It is not copied into
the repository. `scripts/external_chew.py` selects the hydrocarbons from it.
