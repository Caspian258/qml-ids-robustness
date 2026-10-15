# Testbed for quantum classifiers in intrusion detection: error mitigation vs. adversarial robustness under NISQ noise

This repository holds the code and results for a study of quantum classifiers
for network intrusion detection on the UNSW-NB15 dataset.

## Folder structure

```
.
├── data/
│   ├── raw/          # original UNSW-NB15 CSV files (not in git)
│   └── processed/    # cleaned / transformed data
├── notebooks/        # Jupyter notebooks
├── results/
│   └── figures/      # plots and figures
├── scripts/          # small helper scripts (e.g. check_data.py)
├── src/              # project source code
│   └── edge/         # edge-device code
├── README.md
└── requirements.txt  # exact package versions
```

## Create the environment

You need Python 3 (tested on Fedora Linux).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name qml-ids --display-name "qml-ids"
```

Then start Jupyter with `jupyter lab` and pick the `qml-ids` kernel.

## Get the data

Download the UNSW-NB15 dataset from the official page:
https://research.unsw.edu.au/projects/unsw-nb15-dataset

Put these files (the official train/test partition) in `data/raw/`:

- `UNSW_NB15_training-set.csv`
- `UNSW_NB15_testing-set.csv`

The raw data is not stored in git. To check the files, run:

```bash
.venv/bin/python scripts/check_data.py
```
