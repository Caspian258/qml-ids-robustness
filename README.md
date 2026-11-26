# Does Quantum Error Mitigation Trade Adversarial Robustness for Detection Performance? An Evaluation of a Variational Quantum Intrusion Detector Under Simulated Device Noise

This repository holds the code, results and figures of a study of a small variational quantum
classifier (VQC, 4 qubits) for network intrusion detection on UNSW-NB15. It measures how
hardware-like noise and quantum error mitigation (readout mitigation and zero-noise
extrapolation) change the clean performance of the classifier and its robustness to adversarial
perturbations, and compares it with classical models that see the same four inputs.

Everything runs in simulation (Qiskit Aer with the noise models of the fake IBM backends
FakeBrisbane and FakeCairoV2). No real quantum hardware is used. The work is at technology
readiness level 3 or below, and it does not claim any quantum advantage.

## Requirements

- Python 3.14 (tested with 3.14.8 on Fedora Linux).
- The exact package versions are in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run every command below from the repository root with the environment active.

## Data

The dataset is UNSW-NB15 (Moustafa and Slay, 2015). Download it from the official page:
https://research.unsw.edu.au/projects/unsw-nb15-dataset

Take the official train/test partition (folder "Training and Testing Sets") and put these two
files, with these exact names, in `data/raw/`:

- `UNSW_NB15_training-set.csv` (175,341 rows)
- `UNSW_NB15_testing-set.csv` (82,332 rows)

Both files start with a UTF-8 byte order mark (BOM). Read them with `encoding="utf-8-sig"`;
otherwise the first column name is read as `\ufeffid` instead of `id` by tools that do not
remove the BOM (pandas `read_csv` with the default encoding removes it). The raw data is not
stored in git and is never modified.

Build the processed data (cleaning, train/validation split and encoding):

```bash
python src/preprocessing.py
```

This writes to `data/processed/`: `train_clean.csv` and `test_clean.csv` (cleaning), and
`train.csv`, `val.csv`, `test.csv` and `test_official.csv` (model input), plus
`category_levels.json`. The CSV files are not stored in git.

Optional checks of the raw files:

```bash
python scripts/check_data.py        # shape, columns, label counts, missing values
python -m scripts.check_duplicates  # duplicate counts without the id column
```

Note: the "Duplicated rows" line of `scripts/check_data.py` is always 0, because it compares all
columns including `id`, which is unique per row. `scripts/check_duplicates.py` gives the real
counts (without `id`): 74,301 duplicated rows in train and 28,386 in test over the feature
columns.

## Reproduce the figures

One command redraws every figure of the paper from the versioned CSV files in `results/`. It
simulates nothing and takes a few seconds:

```bash
python -m scripts.reproduce_figures
```

It writes a PDF (paper) and a PNG (slides) of each figure to `results/figures/` and prints a
table of figure, script, input CSV and SHA-256 of each CSV. It stops if any `.py` file in
`scripts/` or `src/` is not committed, so the commit stored in each PDF is the code that drew it.

| Figure | Script | Input CSV (`results/`) | Commit |
|---|---|---|---|
| `a_of_p` (main text) | `scripts/plot_a_of_p.py` | `a_of_p_seeds.csv` | `a0998d4` |
| `r_of_p` (main text) | `scripts/plot_r_of_p.py` | `r_of_p_seeds.csv`, `a_of_p_seeds.csv`, `adv_constraints_ideal_val.csv` | `a0998d4` |
| `asr_vs_eps` (appendix) | `scripts/plot_appendix.py` | `r_of_p_seeds.csv` | `a0998d4` |
| `zne_only` (appendix) | `scripts/plot_appendix.py` | `r_of_p_seeds.csv`, `a_of_p_seeds.csv`, `adv_constraints_ideal_val.csv` | `a0998d4` |
| `asr_by_family` (appendix) | `scripts/plot_appendix.py` | `r_of_p_seeds.csv` | `a0998d4` |
| `classical_control` (appendix) | `scripts/plot_appendix.py` | `classical_control.csv`, `wilson_intervals.csv`, `classical_control_matched_fpr.csv` | `a0998d4` |
| `cairo` (appendix) | `scripts/plot_appendix.py` | `cairo_sensitivity_seeds.csv`, `r_of_p_seeds.csv`, `adaptive_restarts.csv` | `a0998d4` |

Commit: the code that drew the figures (stored in the PDF metadata). The figure files were added
to git in commit `a7af3c6`.

## Repeat the experiments

To list the experiment scripts in run order, with the commit stored by each run, the commit that
added its outputs and the run time, without running anything:

```bash
python -m scripts.reproduce_figures --list-experiments
```

The experiment scripts stop if the git tree has uncommitted changes, and they check their inputs
(SHA-256 of the data files, stored thresholds and earlier results) before writing anything.
Run each one as `python -u -m scripts.<name> | tee results/<name>_log.txt`. The seed is 42
everywhere. Run times are from the original runs on one desktop computer; "not recorded" means
the run did not store its time.

| # | Step | Main outputs | Run time |
|---|---|---|---|
| 1 | `python src/preprocessing.py` | `data/processed/*.csv` | not recorded |
| 2 | `notebooks/02_barras_error.ipynb` | `baseline_seeds_val.csv`, `ablation_ttl_seeds_val.csv` | not recorded |
| 3 | `notebooks/03_test.ipynb` | `test_seeds.csv`, `test_family_seeds.csv` | not recorded |
| 4 | `scripts/train_final_models.py` | `models/logreg_seed42.json`, `models/rf_seed42.json` | not recorded |
| 5 | `scripts/reduced_baselines.py` | `reduced_baselines_val_seeds.csv`, `reduced_selection.json` | ~17 min |
| 6 | `scripts/build_vqc_input.py` | `models/vqc_input.json` | not recorded |
| 7 | `scripts/run_vqc_val.py` (stage A) | `vqc_val_seeds.csv`, `vqc_baselines_same_rows_val_seeds.csv`, `vqc_L_selection.json`, `models/vqc/` | ~9 min |
| 8 | `scripts/run_vqc_test.py` (stage B) | `vqc_test_seeds.csv`, `vqc_test_family_seeds.csv` | not recorded |
| 9 | `scripts/build_eval_split.py` | `models/vqc_eval_split.json` | not recorded |
| 10 | `scripts/shot_noise_ideal.py` | `shot_noise_ideal_val.csv` | not recorded |
| 11 | `scripts/run_a_of_p.py` | `a_of_p_seeds.csv`, `a_of_p_run.json` | 1,303 s (~22 min) |
| 12 | `scripts/eps_diagnostic.py` | `eps_diagnostic_val.csv`, `eps_grid.json` | not recorded |
| 13 | `scripts/check_adversarial.py` | `adv_constraints_ideal_val.csv` | not recorded |
| 14 | `scripts/run_r_of_p.py` | `r_of_p_seeds.csv`, `r_of_p_run.json` | 5,425 s (~1.5 h) |
| 15 | `scripts/classical_control.py` | `classical_control.csv`, `classical_control.json` | 151 s |
| 16 | `scripts/rf_feasible_breakdown.py` | `rf_feasible_breakdown.csv`, `rf_feasible_breakdown.json` | 91 s |
| 17 | `scripts/run_test_final.py` | `test_final_seeds.csv`, `test_final_classical.csv`, `test_final_run.json` | 2,090 s (~35 min) |
| 18 | `scripts/wilson_intervals.py` | `wilson_intervals.csv` | not recorded |
| 19 | `scripts/rf_full_train_breakdown.py` | `rf_full_train_breakdown.csv`, `rf_full_train_breakdown.json` | 221 s |
| 20 | `scripts/global_depolarizing_reference.py` | `global_depol_reference.csv`, `global_depol_reference.json` | 6 s |
| 21 | `scripts/run_cairo_sensitivity.py` | `cairo_sensitivity_seeds.csv`, `cairo_sensitivity_run.json` | 404 s |
| 22 | `scripts/cairo_readout_diagnostic.py` | `cairo_readout_diagnostic.csv` | 123 s |
| 23 | `scripts/run_adaptive_attack.py` | `adaptive_attack.csv`, `adaptive_attack_run.json` | 867 s (~14 min) |
| 24 | `scripts/run_adaptive_restarts.py` | `adaptive_restarts.csv`, `adaptive_restarts_run.json` | 1,628 s (~27 min) |
| 25 | `scripts/classical_control_matched_fpr.py` | `classical_control_matched_fpr.csv`, `classical_control_matched_fpr_run.json` | 27 s |
| 26 | `scripts/logreg_margin_check.py` | `logreg_margin_check_log.txt` | not recorded |
| 27 | `scripts/effective_sample_size.py` | `effective_sample_size.csv` | not recorded |

Outputs without a folder are in `results/`. Steps 2 and 3 are Jupyter notebooks; run them from
`notebooks/` (for example with `jupyter lab`). `models/*.joblib` (serialized classical models)
are not stored in git; step 4 rebuilds them.

## Repository structure

```
.
├── data/
│   ├── raw/            # UNSW-NB15 CSV files (not in git, never modified)
│   └── processed/      # output of src/preprocessing.py (only category_levels.json is in git)
├── models/             # input subsets, evaluation split and trained model parameters (JSON)
│   └── vqc/            # VQC weights per number of layers and seed
├── notebooks/          # exploration, classical baselines, error bars, test of the baselines
├── results/            # result CSV/JSON files and run logs (*_log.txt)
│   └── figures/        # paper figures, PDF and PNG
├── scripts/            # experiment, check and plotting scripts (run with python -m scripts.<name>)
├── src/                # preprocessing, classifiers, noise models, error mitigation, attacks, metrics
├── LICENSE
├── README.md
└── requirements.txt    # exact package versions
```

Some code comments and docstrings are written in Spanish; all public documentation is in English.

## License

MIT. See `LICENSE`.

## How to cite

```bibtex
@misc{villagomez2026qmlids,
  author = {Villag{\'o}mez Rom{\'a}n, Mariano},
  title  = {Does Quantum Error Mitigation Trade Adversarial Robustness for Detection Performance?
            An Evaluation of a Variational Quantum Intrusion Detector Under Simulated Device Noise},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

M. Villagómez Román, "Does Quantum Error Mitigation Trade Adversarial Robustness for Detection
Performance? An Evaluation of a Variational Quantum Intrusion Detector Under Simulated Device Noise,"
2026. Manuscript in preparation.

Dataset: N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion
detection systems (UNSW-NB15 network data set)," Military Communications and Information Systems
Conference (MilCIS), 2015.
