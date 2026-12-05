# Quantum Error Mitigation and Adversarial Robustness of a Variational Quantum Intrusion Detector Under Device Noise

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

Check that `python3 --version` prints 3.14 before you create the environment; if another
environment is already active, `python3` may point to its interpreter instead.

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
stored in git and is never modified. This repository does not redistribute UNSW-NB15: download it from the official page and follow its terms of use.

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
`scripts/` or `src/` is not committed. Every PDF except `a_of_p.pdf` stores in its `Subject`
field the commit that drew it; `scripts/plot_a_of_p.py` does not write that field.

A new run does not give byte-identical PDFs: the `CreationDate` field always changes, and the
`Subject` field changes when the run is made from a different commit. The figure content and
the PNG files are identical to the committed ones. After the run, the PDFs in
`results/figures/` show as modified in git, and the experiment scripts refuse to run with a
dirty tree. To restore the committed PDFs:

```bash
git checkout -- results/figures
```

| Figure | Script | Input CSV (`results/`) | Commit |
|---|---|---|---|
| `a_of_p` (main text) | `scripts/plot_a_of_p.py` | `a_of_p_seeds.csv` | `a0998d4` |
| `r_of_p` (main text) | `scripts/plot_r_of_p.py` | `r_of_p_seeds.csv`, `a_of_p_seeds.csv`, `adv_constraints_ideal_val.csv` | `a0998d4` |
| `asr_vs_eps` (appendix) | `scripts/plot_appendix.py` | `r_of_p_seeds.csv` | `a0998d4` |
| `zne_only` (appendix) | `scripts/plot_appendix.py` | `r_of_p_seeds.csv`, `a_of_p_seeds.csv`, `adv_constraints_ideal_val.csv` | `a0998d4` |
| `asr_by_family` (appendix) | `scripts/plot_appendix.py` | `r_of_p_seeds.csv` | `a0998d4` |
| `classical_control` (appendix) | `scripts/plot_appendix.py` | `classical_control.csv`, `wilson_intervals.csv`, `classical_control_matched_fpr.csv` | `a0998d4` |
| `cairo` (appendix) | `scripts/plot_appendix.py` | `cairo_sensitivity_seeds.csv`, `r_of_p_seeds.csv`, `adaptive_restarts.csv` | `a0998d4` |

Commit: the code that drew the figures (stored in the PDF metadata, except for `a_of_p`). The
figure files were added to git in commit `a7af3c6`.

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

## Repository layout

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
├── SUPPLEMENT.md       # supplementary material cited by the paper
├── LICENSE
├── README.md
└── requirements.txt    # exact package versions
```

Some code comments and docstrings are written in Spanish; all public documentation is in English.

### Top-level folders

**`data/`.** `data/raw/` holds the two official UNSW-NB15 CSV files. They are not in git and
are never modified. `data/processed/` holds the output of `src/preprocessing.py`. Only
`category_levels.json` (the kept levels of each categorical column) is in git; the CSV files are
rebuilt by that script.

**`models/`.** Trained model parameters and the row selections that later steps read.
`logreg_seed42.json` and `rf_seed42.json` describe the classical baselines on all features
(the `.joblib` binaries are not in git). `vqc_input.json` holds the four VQC columns, the
angle scaler and the row positions of the training, validation and test subsamples.
`vqc_eval_split.json` holds the row positions of the evaluation set. `models/vqc/` holds the
VQC weights for each number of layers and each initialisation seed. Row selections are stored
as positions, not as copies of the data.

**`notebooks/`.** Jupyter notebooks for the first phase: data exploration
(`00_exploracion`), the classical baseline on all features (`01_baseline_clasico`), the error
bars over seeds and the TTL ablation (`02_barras_error`), and the single test run of the
classical baselines (`03_test`). Run them from `notebooks/`.

**`results/`.** Result tables (CSV), run metadata (`*_run.json`, `*.json`) and the console
log of each run (`*_log.txt`, written with `tee`). `results/figures/` holds the paper figures
as PDF and PNG. Every result file is written by one script (listed below) or notebook (steps 2
and 3 of "Repeat the experiments").

**`scripts/`.** Entry points: data checks, model training, experiments, checks of the code,
post-hoc diagnostics and plotting. Run them from the repository root as
`python -m scripts.<name>`.

**`src/`.** Library code imported by the scripts. Only `src/preprocessing.py` is also run
directly.

- `preprocessing.py`: cleaning, train/validation split and encoding of UNSW-NB15.
- `reduction.py`: feature selection by mutual information with a redundancy filter, scaling to
  angles and stratified subsamples.
- `classical_baseline.py`: seeded split, classical models and column variants (TTL ablation).
- `metrics.py`: operating points with thresholds chosen on validation.
- `quantum_classifier.py`: the VQC, simulated exactly with a NumPy statevector and trained with
  parameter-shift gradients.
- `noise_models.py`: noise model of a fake IBM backend, with all error rates scaled by lambda.
- `mitigation.py`: readout-error mitigation and zero-noise extrapolation (folding and
  extrapolation).
- `adversarial.py`: PGD and FGSM attacks in angle space, with or without feasibility
  constraints.
- `edge/`: empty placeholder.

### Scripts

Outputs are in `results/` unless another folder is given. Scripts marked "none" only print to
the console. When a `*_log.txt` file exists for a script, it is the saved console output of
that script. "Used in paper" gives the place in the manuscript (not in this repository) where
the output is used; figure names are those of `results/figures/`. An empty cell means the
place is not listed here, not that the output is unused.

**Data preparation**

| Script | Purpose | Output | Used in paper |
|---|---|---|---|
| `src/preprocessing.py` | Clean the official partition, split train/validation, encode | `data/processed/*.csv`, `data/processed/category_levels.json` |  |
| `scripts/check_data.py` | Sanity check of the raw files (shape, columns, labels, missing values) | none |  |
| `scripts/check_duplicates.py` | Duplicate counts of the raw files without the `id` column | none |  |
| `scripts/reduced_baselines.py` | Classical baselines on reduced column sets; applies the rule that fixes the number of VQC inputs | `reduced_baselines_val_seeds.csv`, `reduced_selection.json` |  |
| `scripts/build_vqc_input.py` | VQC columns, angle scaler and stratified subsamples | `models/vqc_input.json` |  |
| `scripts/build_eval_split.py` | Evaluation set for the noise curves, disjoint from the validation subsample | `models/vqc_eval_split.json` |  |

**Model training**

| Script | Purpose | Output | Used in paper |
|---|---|---|---|
| `scripts/train_final_models.py` | Train and save the classical baselines on all features | `models/logreg_seed42.json`, `models/rf_seed42.json` (and `.joblib`, not in git) | Sections IV-B and V-E (full-feature baselines) |
| `scripts/run_vqc_val.py` | Train the VQC for each number of layers and seed, apply the layer rule, train the same-rows baselines (validation only) | `vqc_val_seeds.csv`, `vqc_baselines_same_rows_val_seeds.csv`, `vqc_L_selection.json`, `models/vqc/` |  |

**Main experiments**

| Script | Purpose | Output | Used in paper |
|---|---|---|---|
| `scripts/run_vqc_test.py` | Single evaluation of the ideal VQC and the same-rows baselines on the test subsample | `vqc_test_seeds.csv`, `vqc_test_family_seeds.csv` |  |
| `scripts/shot_noise_ideal.py` | Effect of finite shots on the ideal VQC, used to fix the number of shots | `shot_noise_ideal_val.csv` | Section V-B (choice of 4,096 shots) |
| `scripts/eps_diagnostic.py` | Fix the epsilon grid of the attack on the ideal model (validation only) | `eps_diagnostic_val.csv`, `eps_grid.json` |  |
| `scripts/run_a_of_p.py` | Clean performance A(p) under scaled FakeBrisbane noise, with and without mitigation | `a_of_p_seeds.csv`, `a_of_p_run.json`, `a_of_p_log.txt` | Figures `a_of_p`, `r_of_p`, `zne_only` |
| `scripts/run_r_of_p.py` | Robustness R(p) to transfer attacks under the same noise and mitigation | `r_of_p_seeds.csv`, `r_of_p_run.json`, `r_of_p_log.txt` | Figures `r_of_p`, `asr_vs_eps`, `zne_only`, `asr_by_family`, `cairo` |
| `scripts/run_zne_equal_shots.py` | A(p) and R(p) of the ZNE configurations with the same total number of shots as the configurations without ZNE (FakeBrisbane) | `zne_equal_shots.csv`, `zne_equal_shots_run.json`, `zne_equal_shots_log.txt` | Sec. IV, V-B |
| `scripts/classical_control.py` | Feasible attack on logistic regression, random forest and VQC with the same inputs | `classical_control.csv`, `classical_control.json`, `classical_control_log.txt` | Figure `classical_control` |
| `scripts/classical_control_matched_fpr.py` | Same comparison with all models at the same validation false positive rate | `classical_control_matched_fpr.csv`, `classical_control_matched_fpr_run.json`, `classical_control_matched_fpr_log.txt` | Figure `classical_control` |
| `scripts/tuned_classical_control.py` | Feasible attack on logistic regression, random forest and gradient boosting tuned by cross-validation on the training rows, same inputs | `tuned_classical_control.csv`, `tuned_classical_control_run.json`, `tuned_classical_control_log.txt` | Sec. IV-C, VI-F, Table VI |
| `scripts/rf_full_train_breakdown.py` | Feasible attack on the random forest trained on the full training set | `rf_full_train_breakdown.csv`, `rf_full_train_breakdown.json`, `rf_full_train_breakdown_log.txt` |  |
| `scripts/run_test_final.py` | Single run of the noise and attack protocol on the test subsample | `test_final_seeds.csv`, `test_final_classical.csv`, `test_final_run.json`, `test_final_log.txt` |  |
| `scripts/wilson_intervals.py` | 95% Wilson intervals for the main tables, from versioned CSV files | `wilson_intervals.csv`, `wilson_intervals_log.txt` | Figure `classical_control` |
| `scripts/global_depolarizing_reference.py` | Analytic reference with a global depolarizing channel | `global_depol_reference.csv`, `global_depol_reference.json`, `global_depol_reference_log.txt` |  |
| `scripts/run_cairo_sensitivity.py` | A(p) and R(p) with the FakeCairoV2 noise model (sensitivity analysis) | `cairo_sensitivity_seeds.csv`, `cairo_sensitivity_run.json`, `cairo_sensitivity_log.txt` | Figure `cairo` |
| `scripts/run_adaptive_attack.py` | Adaptive attack with the gradient of the noisy score, in selected cells | `adaptive_attack.csv`, `adaptive_attack_run.json`, `adaptive_attack_log.txt` | Table V (20-step column) |
| `scripts/run_adaptive_restarts.py` | Stronger adaptive attack (random restarts, more steps) on the same flows | `adaptive_restarts.csv`, `adaptive_restarts_run.json`, `adaptive_restarts_log.txt` | Figure `cairo` |
| `scripts/run_adaptive_restarts_brisbane_readout.py` | Stronger adaptive attack in one more cell (FakeBrisbane, readout mitigation) | `adaptive_brisbane_readout.csv`, `adaptive_brisbane_readout_run.json`, `adaptive_brisbane_readout_log.txt` | Table V (last row) |
| `scripts/run_adaptive_shots.py` | Stronger adaptive attack recomputed in four cells, perturbations stored, transfer and adaptive perturbations evaluated with shots | `adaptive_shots.csv`, `adaptive_shots_run.json`, `adaptive_shots_perturbations.npz`, `adaptive_shots_log.txt` | Sec. IV-F, VI-E, Table V (shots columns) |

**Checks (tests of the code)**

| Script | Purpose | Output | Used in paper |
|---|---|---|---|
| `scripts/check_quantum_classifier.py` | Numerical checks of the VQC simulator and gradients on random data | none |  |
| `scripts/compare_simulators.py` | Agreement and speed of three exact simulators of the VQC | none |  |
| `scripts/time_vqc_circuit.py` | Timing of the VQC forward pass and gradient for each number of layers | none |  |
| `scripts/check_noise_models.py` | Checks of the scaled noise model and the qubit rule (FakeBrisbane) | none |  |
| `scripts/check_vqc_noise.py` | The trained VQC on the simulated chip matches the ideal simulator without noise | none |  |
| `scripts/check_mitigation.py` | Checks of readout mitigation (algebra and calibration in Aer) | none |  |
| `scripts/check_zne.py` | Checks of folding and extrapolation | none |  |
| `scripts/check_cairo.py` | Noise model and folding checks adapted to FakeCairoV2 | `check_cairo_log.txt` |  |
| `scripts/check_adversarial.py` | Checks of the attack code and its constraints; stores the ideal ASR per variant | `adv_constraints_ideal_val.csv` | Figures `r_of_p`, `zne_only` |
| `scripts/check_saturation.py` | Dense search over the feasible box of the free attack on the ideal model, compared with PGD | `check_saturation.csv`, `check_saturation_run.json`, `check_saturation_log.txt` | Sec. VI-C |

**Post-hoc diagnostics** (decided after seeing earlier results; labelled post-hoc in their
docstrings)

| Script | Purpose | Output | Used in paper |
|---|---|---|---|
| `scripts/rf_feasible_breakdown.py` | Which column drives the feasible attack on the random forest, and how small the perturbation can be | `rf_feasible_breakdown.csv`, `rf_feasible_breakdown.json`, `rf_feasible_breakdown_log.txt` |  |
| `scripts/cairo_readout_diagnostic.py` | Estimated readout matrices and a model without readout error, FakeCairoV2 and FakeBrisbane | `cairo_readout_diagnostic.csv`, `cairo_readout_diagnostic_log.txt` | Section VI-D (post hoc) |
| `scripts/logreg_margin_check.py` | Distance of detected attacks to the threshold under the feasible attack (counts only) | `logreg_margin_check_log.txt` | Section VI-F and Table VII (post hoc) |
| `scripts/effective_sample_size.py` | Effective sample size of the repeated 4-angle inputs and adjusted Wilson intervals | `effective_sample_size.csv`, `effective_sample_size_log.txt` | Table VI and Appendix A (post hoc) |
| `scripts/dedup_sensitivity.py` | Sensitivity of the cleaning to the deduplication key (counts only) | none | Appendix A (duplicate key check) |
| `scripts/paired_test_adaptive.py` | Paired test and bootstrap intervals, over flows and over distinct input vectors, of the readout vs no-mitigation difference of the stronger adaptive attack | `paired_test_adaptive.csv`, `paired_test_adaptive_run.json`, `paired_test_adaptive_log.txt` | Sec. VI-E |
| `scripts/tuned_union_check.py` | Union of searches of the feasible attack (as in `rf_feasible_breakdown.py`) on the tuned random forest and gradient boosting | `tuned_union_check.csv`, `tuned_union_check_run.json`, `tuned_union_check_log.txt` | Sec. VI-F, Table VI |
| `scripts/dump_per_flow_qem.py` | Regenerate and store the per-flow scores behind the stored aggregates of the main FakeBrisbane cells (lambda 0, 16, 24; no mitigation, readout, readout plus Richardson ZNE), checked against `a_of_p_seeds.csv` and `r_of_p_seeds.csv` | `per_flow_qem.npz`, `per_flow_qem_run.json`, `per_flow_qem_log.txt` | Sec. V-B, V-C (paired 95% intervals) |
| `scripts/paired_bootstrap_qem.py` | Paired bootstrap (10,000 replicates, over flows and over distinct input vectors) of seven differences in AUC, R and floor ASR between QEM configurations, read from `per_flow_qem.npz` | `paired_bootstrap_qem.json`, `paired_bootstrap_qem_log.txt` | Sec. V-B, V-C (paired 95% intervals) |

**Figures**

| Script | Purpose | Output | Used in paper |
|---|---|---|---|
| `scripts/plot_a_of_p.py` | A(p) figure | `figures/a_of_p.pdf`, `figures/a_of_p.png` | Figure `a_of_p` |
| `scripts/plot_r_of_p.py` | R(p) figure | `figures/r_of_p.pdf` | Figure `r_of_p` |
| `scripts/plot_appendix.py` | Appendix figures | `figures/asr_vs_eps.pdf`, `figures/zne_only.pdf`, `figures/asr_by_family.pdf`, `figures/classical_control.pdf`, `figures/cairo.pdf` | Figures `asr_vs_eps`, `zne_only`, `asr_by_family`, `classical_control`, `cairo` |
| `scripts/reproduce_figures.py` | Redraw every figure (PDF and PNG) from versioned CSV files; list the experiment order | `figures/*.pdf`, `figures/*.png`, `reproduce_figures_log.txt` | All figures |

## License

MIT. See `LICENSE`.

## How to cite

```bibtex
@misc{villagomez2026qmlids,
  author = {Villag{\'o}mez Rom{\'a}n, Mariano},
  title  = {Quantum Error Mitigation and Adversarial Robustness of a Variational Quantum Intrusion
            Detector Under Device Noise},
  year   = {2026},
  note   = {Manuscript in preparation}
}
```

M. Villagómez Román, "Quantum Error Mitigation and Adversarial Robustness of a Variational Quantum Intrusion
Detector Under Device Noise," 2026. Manuscript in preparation.

Dataset: N. Moustafa and J. Slay, "UNSW-NB15: a comprehensive data set for network intrusion
detection systems (UNSW-NB15 network data set)," Military Communications and Information Systems
Conference (MilCIS), 2015.
