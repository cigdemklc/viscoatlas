# ViscoAtlas

Code and fitted models of the paper *Evaluating Physics-Motivated Machine
Learning for Hydrocarbon Viscosity: Low-Temperature Extrapolation and Molecular
Generalization* ([How to cite](#how-to-cite)).

## Repository layout

| Path | Content |
|---|---|
| `src/viscoatlas/config.py` | every constant: seed, temperature ranges, weights, search budgets, models |
| `src/viscoatlas/data.py` | cleaning, descriptors, temperature variables and products, fingerprints, Butina clustering |
| `src/viscoatlas/splits.py` | the random, cold and cluster splits, the development pool, the checks of stages 1 and 2 |
| `src/viscoatlas/selection.py` | feature filtering and ranking, selection of K |
| `src/viscoatlas/models.py` | the six models and the hyperparameter search |
| `src/viscoatlas/evaluation.py` | final fits, metrics, the product-free comparison |
| `src/viscoatlas/figures.py` | figures |
| `scripts/pipeline.py` | the six stages |
| `scripts/reference_methods.py` | the Andrade and Joback reference methods |
| `scripts/external_chew.py` | evaluation of the saved models on the dataset of Chew et al. (2024) |
| `results/` | stored results of stages 3 and 4: feature ranking, selected features, selection of K, final hyperparameters |
| `results/models/` | the fitted Ridge, CatBoost and MLP models of the three splits |

## What the code does

Six regression models (Ridge, KNN, RF, CatBoost, GP, MLP) predict the dynamic
viscosity of pure liquid hydrocarbons as ln η, with η in mPa·s. All models use
the same features: molecular descriptors, the temperature variables T, 1/T,
1/T² and ln T, and the descriptor–temperature products. Each model is evaluated
on three test sets.

| Split | Test set | Name in the code |
|---|---|---|
| Random | data points drawn at random | `random` |
| Cold | all data points below 273.15 K of molecules that also have data at or above 273.15 K | `cold` |
| Cluster | whole Butina clusters of molecules | `whole_cluster` |

A product-free comparison repeats feature selection, hyperparameter tuning and
evaluation without the descriptor–temperature products (`nocross` in the code).
Two reference methods, the Andrade equation and the Joback method, and the
external dataset of Chew et al. (2024) complete the evaluation.

## Installation

```bash
conda env create -f environment.yml
conda activate viscoatlas
```

or, with pip on Python 3.12:

```bash
pip install -r requirements.txt
pip install -e .
```

## Data

The viscosity data of the paper were taken from the DIPPR Project 801 database.
The database is licensed and is **not** part of this repository. The repository
holds no DIPPR viscosity value.

Put your table at `data/MASTER_DATA.csv`. Four columns are required:

| Column | Meaning |
|---|---|
| `SMILES Formula` | any valid SMILES |
| `T_K` | temperature in K |
| `Viscosity_mPa_s` | dynamic viscosity in mPa·s |
| `Chemical Class` | alkane, alkene, cycloalkane, cycloalkene or aromatic |

[data/README.md](data/README.md) gives the optional columns, the order of the
rows and the columns of `molecules.csv`.

A dataset rebuilt from DIPPR 801 must have the sizes below. The `splits` stage
prints the sizes of the test set and of the development pool, and writes three
splits, by chemical class, to `results/split_report.csv`
(`dev`: training set, `holdout`: test set).

| | Data points | Molecules |
|---|---|---|
| Dataset | 1,808 | 184 |
| Random test set | 271 | 105 |
| Cold test set | 108 | 39 |
| Cluster test set | 282 | 54 |
| Development pool for feature selection and tuning | 1,208 | 129 |

The temperatures range from 115 to 613 K.

[data/molecules.csv](data/molecules.csv) lists the 184 molecules of the paper.
It holds no temperature and no viscosity.

## Running the pipeline

`scripts/pipeline.py` has six stages.

| Stage | Command | What it does |
|---|---|---|
| 1 | `python scripts/pipeline.py prepare` | checks the table and computes the features |
| 2 | `python scripts/pipeline.py splits` | builds the three test sets and the development pool, and checks that test and training data are separate |
| 3 | `python scripts/pipeline.py select` | filters and ranks the features and selects the number of features, K |
| 4 | `python scripts/pipeline.py tune` | searches the hyperparameters of the six models |
| 5 | `python scripts/pipeline.py evaluate` | fits every model on the training set of each split and predicts the test set |
| 6 | `python scripts/pipeline.py figures` | draws the figures |

The results of stages 3 and 4 are stored in `results/`, so these two stages do
not have to be repeated. The commands below repeat the evaluation of the paper:

```bash
python scripts/pipeline.py prepare
python scripts/pipeline.py splits
python scripts/pipeline.py evaluate --save-models
python scripts/reference_methods.py
python scripts/external_chew.py --external data/chew2024-dataset.csv
python scripts/pipeline.py figures
```

- `evaluate`: `--arm main` and `--arm nocross` run the two parts separately, and `--models` selects models.
- `reference_methods.py` computes the Andrade and Joback reference methods. It needs stages 1 and 2.
- `external_chew.py` needs the models saved by `evaluate --save-models` and the file published by Chew et al. (*J. Cheminf.* 2024, 16, 31).

`evaluate --save-models` stores the ten fits of every model under
`results/models/<split>/`, and those of the product-free comparison under
`results/ablation/models_K45/` and `models_K25/`. The fitted Ridge, CatBoost
and MLP models of the paper are in `results/models/<split>/`. A file holds the
fits and the list of the features they read:

```python
import joblib, numpy as np, pandas as pd
from viscoatlas import data

molecules = pd.DataFrame({"SMILES_Canon": ["CCCCCCC"], "T_K": [298.15]})
X = data.generate_pool(molecules, skip_constant=False)
saved = joblib.load("results/models/random/Ridge.joblib")
ln_eta = np.mean([m.predict(X[saved["features"]]) for m in saved["members"]], axis=0)
```

The models predict ln η with η in mPa·s.

## License

MIT, see [LICENSE](LICENSE). The DIPPR 801 database is a product of AIChE and
is covered by its own license. The dataset of Chew et al. (2024) is published
under CC BY-NC 4.0.

## How to cite

```
Kilic, C.; Bhattacharya, A.; Santasalo-Aarnio, A.; Kroyan, Y.; Sandberg, K.; Kaario, O.
Evaluating Physics-Motivated Machine Learning for Hydrocarbon Viscosity:
Low-Temperature Extrapolation and Molecular Generalization.
[journal] [year], [volume], [pages]. DOI: [DOI]
```
