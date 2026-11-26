"""Tuned classical baselines for the classical control of attack B (RQ3).

scripts/classical_control.py attacks a logistic regression and a random forest with default
hyperparameters, trained on the same 2,000 rows and the same 4 angles as the VQC. A reviewer can
ask whether the robustness of the logistic regression (ASR of B = 0) and the evasion of the RF
(ASR of B = 0.528 at eps = 1) depend on not having tuned them. This script tunes the logistic
regression, the RF and a gradient-boosting model on the 2,000 training rows only, and repeats
the attack B comparison with the best configuration of each. It imports the existing pipeline
unchanged (scripts/classical_control.py, scripts/classical_control_matched_fpr.py,
scripts/effective_sample_size.py, scripts/run_vqc_val.py, src/) and modifies none of it.

Protocol, fixed and versioned before any result is seen:
  - Data: the 2,000 training rows and the 4 angles of models/vqc_input.json (load_subset of
    run_vqc_val.py), the 5,000-row validation subsample, the 5,000-row evaluation set
    (models/vqc_eval_split.json), as in classical_control.py.
  - Tuning on the 2,000 training rows only: stratified 5-fold CV (shuffle, random_state = 42),
    metric ROC AUC, GridSearchCV with refit on the 2,000 rows. The validation subsample and the
    evaluation set never enter the tuning. Ties in mean CV AUC go to the first configuration in
    the grid order (GridSearchCV rank).
  - Grids:
      logistic (StandardScaler + LogisticRegression of build_models, L2, the default
        l1_ratio = 0): C in {0.001, 0.01, 0.1, 1, 10, 100}
      random forest (build_models: 200 trees, seed 42): max_depth in {3, 5, 8, None},
        min_samples_leaf in {1, 5, 20, 50}, max_features in {"sqrt", None}
      gradient boosting (HistGradientBoostingClassifier, random_state = 42, max_iter = 200,
        early_stopping = False, which is what "auto" gives on 1,600 rows): learning_rate in
        {0.03, 0.1, 0.3}, max_leaf_nodes in {15, 31}, min_samples_leaf in {20, 50}
  - With the best configuration of each model (refit on the 2,000 rows):
      validation AUC and coverage threshold (TPR >= 0.95) chosen on the validation subsample
      (evaluate of run_vqc_val.py, as classical_control.py);
      attack B on the evaluation set, population own (attacks detected unperturbed), eps in
      {0.0844, 1.0} (values of results/eps_grid.json): logistic with PGD (checked equal to the
      closed-form vertex of the box) and with the 21 x 21 exhaustive search (checked equal to
      the vertex score); RF and GBDT with the 21 x 21 exhaustive search of the box of B (a lower
      bound of the optimal attack);
      the same attack B at a validation FPR matched to 0.15 (threshold_at_fpr of
      classical_control_matched_fpr.py), with the validation and evaluation TPR reached;
      Wilson 95 % intervals over rows and the rate over distinct 4-angle vectors with its
      Wilson interval (distinct_rate of effective_sample_size.py, strict majority per vector),
      as in Table VI of the paper.
  - Rules, fixed now (evaluation set, population own, coverage threshold, eps = 1):
      (i) tuned logistic, attack B (PGD): ASR <= 0.01 -> "RQ3 conclusion does not depend on
          not tuning"; ASR >= 0.05 -> "logistic robustness depends on regularization (the paper
          must say so)"; in between -> "numbers reported without a strong reading".
      (ii) tuned RF, attack B (exhaustive): ASR >= 0.20 -> "a tree model with the same input is
          still evadable after tuning" (threshold of criterion 4 of the test run); < 0.20 ->
          "RF evasion depends on its hyperparameters (the paper must say so)".
      GBDT: informative, no rule. Descriptive: is the VQC validation AUC (0.813) below the tuned
      logistic and the tuned RF? The matched-FPR rows and eps = 0.0844 are descriptive.

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree (outside models/ and results/); the SHA-256 of the input files and of
       val.csv, and the score fingerprints of the default logistic and RF on validation and
       evaluation, equal those of results/classical_control_matched_fpr_run.json (same rows and
       angles as classical_control.py); SHA-256 of the angle arrays recorded
  [0b] with default hyperparameters, the evaluation function of this script reproduces the
       stored values: validation AUC and thr_cov of vqc_baselines_same_rows_val_seeds.csv
       (logistic 0.8394, RF 0.9615; <= 1e-9) and, at eps = 1, evaluation set, own, the n and
       the ASR of B of results/classical_control.csv (logistic PGD and exhaustive 0.000, RF
       exhaustive 0.528; same n, |difference| <= 1e-12)
  [0c] the CV folds cover the 2,000 training rows exactly once as test folds; the training
       rows are (train.csv, positions) and no (file, position) of the validation subsample or
       of the evaluation set appears in any fold

Mode that writes nothing, computes no new metric and may run with a dirty tree:
  --checks-only  [0a], [0b] and [0c] (no CV fit)

Outputs: results/tuned_classical_control.csv (one row per model, threshold policy and eps),
         results/tuned_classical_control_run.json (commit, fingerprints, full CV grid, best
         configuration of each model, checks, rules),
         results/tuned_classical_control_log.txt (console output, written with tee).
"""

import argparse
import hashlib
import json
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from scripts import classical_control as cc
from scripts import classical_control_matched_fpr as mf
from scripts import effective_sample_size as ess
from scripts import eps_diagnostic as diag
from scripts import run_a_of_p as ap
from scripts.check_vqc_noise import MODEL_JSON
from scripts.run_vqc_val import INPUT_JSON, evaluate, git_state, load_subset, sha256
from src import adversarial as adv
from src.classical_baseline import build_models
from src.metrics import rates_at

SEED = 42
MODELS = ("logreg", "rf", "gbdt")
N_FOLDS = 5
GRIDS = {"logreg": {"modelo__C": [0.001, 0.01, 0.1, 1, 10, 100]},
         "rf": {"max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 5, 20, 50], "max_features": ["sqrt", None]},
         "gbdt": {"learning_rate": [0.03, 0.1, 0.3], "max_leaf_nodes": [15, 31], "min_samples_leaf": [20, 50]}}
EPS_VALUES = (0.0844, 1.0)
EPS_RULE = 1.0
FPR_MATCH = 0.15
RQ3_HOLDS, RQ3_DEPENDS, RF_EVADABLE = 0.01, 0.05, 0.20
STORED_B = {("logreg", "pgd"): (2316, 0.0), ("logreg", "exhaustive"): (2316, 0.0), ("rf", "exhaustive"): (2285, 0.5277899343544857)}
OUT_CSV = "results/tuned_classical_control.csv"
OUT_JSON = "results/tuned_classical_control_run.json"


def base_estimator(name):
    # base_estimator: untuned estimator of each model; logistic and RF from build_models (seed 42),
    # GBDT with the fixed settings of the docstring
    if name == "gbdt":
        return HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=SEED)
    return build_models(SEED)[name]


def array_sha(X):
    # array_sha: SHA-256 of a float array (bytes of float64), to record the exact angles used
    return hashlib.sha256(np.ascontiguousarray(X, dtype=np.float64).tobytes()).hexdigest()


def attack_b(name, clf, X0, thr, eps):
    # attack_b: evasion outcome of attack B per flow of X0 at threshold thr, by method. Logistic:
    # PGD (equal to the closed-form vertex) and exhaustive (minimum equal to the vertex score);
    # tree models: the 21 x 21 exhaustive search of classical_control.py
    score = lambda Z: clf.predict_proba(Z)[:, 1]
    out = {}
    if len(X0) == 0:
        return {m: np.zeros(0, dtype=bool) for m in (("pgd", "exhaustive") if name == "logreg" else ("exhaustive",))}
    if name == "logreg":
        s_fn, grad, w = cc.logreg_score_grad(clf)
        Xp = adv.attack(X0, grad, eps, "B", "pgd")
        assert np.array_equal(Xp, cc.vertex(X0, w, eps, "B")), f"logistic: PGD differs from the vertex at eps {eps}"
        out["pgd"] = s_fn(Xp) < thr
        s_min = cc.exhaustive_min(X0, s_fn, eps, "B")
        assert np.allclose(s_min, s_fn(cc.vertex(X0, w, eps, "B")), rtol=0, atol=1e-12), \
            f"logistic: exhaustive minimum differs from the vertex score at eps {eps}"
        out["exhaustive"] = s_min < thr
    else:
        out["exhaustive"] = cc.exhaustive_min(X0, score, eps, "B") < thr
    return out


def assess(name, clf, data, eps_values, generic, policies=("coverage", "fpr_match")):
    # assess: the evaluation function of this script for one fitted model: validation AUC and
    # coverage threshold, matched-FPR threshold, evaluation TPR / FPR, and attack B on the own
    # population at each eps, with Wilson intervals over rows and the distinct-vector rate
    X_va, y_va, X_ev, y_ev = data
    s_va, s_ev = clf.predict_proba(X_va)[:, 1], clf.predict_proba(X_ev)[:, 1]
    val = evaluate(y_va, s_va)
    thr = {"coverage": float(val["thr_cov"]), "fpr_match": mf.threshold_at_fpr(y_va, s_va, FPR_MATCH)}
    rows = []
    for pol in policies:
        t = thr[pol]
        v_tpr, v_fpr = rates_at(y_va, s_va, t)
        if pol == "fpr_match":
            assert v_fpr <= FPR_MATCH + 1e-12, f"{name}: matched validation FPR {v_fpr} > {FPR_MATCH}"
        det = (y_ev == 1) & (s_ev >= t)
        base = {"model": name, "policy": pol, "thr": t, "val_AUC": float(val["AUC"]),
                "val_TPR": float(v_tpr), "val_FPR": float(v_fpr),
                **mf.rate_row("eval_TPR", int(det.sum()), int((y_ev == 1).sum())),
                **mf.rate_row("eval_FPR", int(((y_ev == 0) & (s_ev >= t)).sum()), int((y_ev == 0).sum())),
                "n_detected": int(det.sum())}
        X0 = X_ev[det]
        for eps in eps_values:
            for method, ev in attack_b(name, clf, X0, t, eps).items():
                dr = ess.distinct_rate(X0, ev, generic) if len(X0) else {}
                rows.append({**base, "eps": eps, "method": method,
                             **mf.rate_row("ASR", int(ev.sum()), int(len(ev))), **dr})
    return rows, thr, val


def check_inputs(data_tr, data, fp_ref, val_sha):
    # check_inputs: [0a] input files, val.csv and default-model score fingerprints against the
    # stored run of classical_control_matched_fpr.py; returns the fitted default models
    files = [str(INPUT_JSON), MODEL_JSON, ap.EVAL_JSON, diag.OUT_JSON, cc.BASE_CSV, cc.OUT_CSV, cc.OUT_JSON]
    for p in files:
        assert sha256(p) == fp_ref["files_sha256"][p], f"[0a] {p}: SHA-256 differs from {mf.OUT_JSON}"
    assert val_sha == fp_ref["val_csv_sha256"], "[0a] val.csv SHA-256 differs"
    X_tr, y_tr = data_tr
    X_va, _, X_ev, _ = data
    defaults = {}
    for name in ("logreg", "rf"):
        clf = clone(base_estimator(name)).fit(X_tr, y_tr)
        for set_name, X in (("val", X_va), ("eval", X_ev)):
            fp = mf.score_fingerprint(clf.predict_proba(X)[:, 1])
            assert fp == fp_ref[f"scores_{set_name}"][name], f"[0a] {name}: {set_name} scores differ from {mf.OUT_JSON}"
        defaults[name] = clf
    return defaults, files


def check_defaults(defaults, data, generic, eps_rule):
    # check_defaults: [0b] the evaluation function with default hyperparameters reproduces the
    # stored AUC and thr_cov and the stored n and ASR of B at eps = 1 (evaluation set, own)
    ref = pd.read_csv(cc.BASE_CSV).query("seed == @SEED").set_index("model")
    out = {}
    for name, clf in defaults.items():
        rows, thr, val = assess(name, clf, data, (eps_rule,), generic, policies=("coverage",))
        for k in ("AUC", "thr_cov"):
            assert abs(val[k] - ref.loc[name, k]) <= cc.TOL_REPRO, f"[0b] {name}: {k} {val[k]} vs {ref.loc[name, k]}"
        for r in rows:
            n_ref, asr_ref = STORED_B[name, r["method"]]
            assert r["ASR_n"] == n_ref and abs(r["ASR"] - asr_ref) <= 1e-12, \
                f"[0b] {name} {r['method']}: n {r['ASR_n']}, ASR {r['ASR']} vs stored {n_ref}, {asr_ref}"
            out[f"{name}/{r['method']}"] = {"AUC": float(val["AUC"]), "thr_cov": thr["coverage"],
                                            "n": r["ASR_n"], "ASR": r["ASR"]}
    return out


def check_folds(spec, folds, n_tr):
    # check_folds: [0c] the test folds partition the training rows; no training (file, position)
    # belongs to the validation subsample or to the evaluation set
    test_idx = np.concatenate([te for _, te in folds])
    assert np.array_equal(np.sort(test_idx), np.arange(n_tr)), "[0c] the test folds do not partition the training rows"
    tr = spec["subsets"]["train"]
    train_keys = {(tr["file"], int(p)) for p in tr["positions"]}
    ev = json.load(open(ap.EVAL_JSON))["eval"]
    held = {(spec["subsets"]["val"]["file"], int(p)) for p in spec["subsets"]["val"]["positions"]}
    held |= {(ev["file"], int(p)) for p in ev["positions"]}
    for k, (a, b) in enumerate(folds):
        keys = {(tr["file"], int(tr["positions"][i])) for i in np.concatenate([a, b])}
        assert keys <= train_keys and not (keys & held), f"[0c] fold {k} contains validation or evaluation rows"
    return {"n_train": n_tr, "train_file": tr["file"], "n_held_out_keys": len(held), "overlap": 0}


def rule_i(asr):
    # rule_i: reading of the tuned logistic ASR of B (PGD), evaluation set, own, eps = 1
    if asr <= RQ3_HOLDS + 1e-12:
        return "RQ3 conclusion does not depend on not tuning"
    if asr >= RQ3_DEPENDS - 1e-12:
        return "logistic robustness depends on regularization (the paper must say so)"
    return "numbers reported without a strong reading"


def rule_ii(asr):
    # rule_ii: reading of the tuned RF ASR of B (exhaustive), evaluation set, own, eps = 1
    return ("a tree model with the same input is still evadable after tuning" if asr >= RF_EVADABLE - 1e-12
            else "RF evasion depends on its hyperparameters (the paper must say so)")


def main():
    # main: mode selection, checks [0a]-[0c], tuning, assessment of the tuned models, rules, outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a]-[0c] only; no CV fit, writes nothing")
    args = parser.parse_args()
    t0 = time.time()
    commit, dirty = git_state()
    if dirty and not args.checks_only:
        raise SystemExit("[0a] git tree has changes: commit the script before running it")

    # [0a] data and fingerprints
    spec = json.load(open(INPUT_JSON))
    assert tuple(spec["scaler"]["columns"]) == adv.COLUMNS, "column order differs"
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    X_ev, y_ev, val_sha = ap.load_eval_set()
    X_tr, X_va, X_ev = (np.asarray(X, dtype=float) for X in (X_tr, X_va, X_ev))
    data = (X_va, y_va, X_ev, y_ev)
    grid = json.load(open(diag.OUT_JSON))["grid"]
    eps_values = []
    for e in EPS_VALUES:
        match = [g for g in grid if abs(g - e) <= 1e-12]
        assert len(match) == 1, f"eps {e} is not in {diag.OUT_JSON}"
        eps_values.append(match[0])
    eps_rule = eps_values[EPS_VALUES.index(EPS_RULE)]
    generic = ess.find_generic(X_ev, y_ev)
    fp_ref = json.load(open(mf.OUT_JSON))["fingerprints"]
    defaults, files = check_inputs((X_tr, y_tr), data, fp_ref, val_sha)
    angles_sha = {"train": array_sha(X_tr), "val": array_sha(X_va), "eval": array_sha(X_ev)}
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; {len(files)} input files, val.csv and "
          f"default logistic / RF scores (val, eval) = {mf.OUT_JSON}; rows: train {len(X_tr)}, val {len(X_va)}, "
          f"eval {len(X_ev)} ({time.time() - t0:.0f} s)")

    # [0b] default hyperparameters reproduce the stored values
    t1 = time.time()
    repro = check_defaults(defaults, data, generic, eps_rule)
    print(f"[0b] OK default models reproduce the stored values ({time.time() - t1:.0f} s): "
          + "; ".join(f"{k} AUC {v['AUC']:.4f}, n {v['n']}, ASR(B, eps {eps_rule}) {v['ASR']:.3f}" for k, v in repro.items()))

    # [0c] CV folds on the training rows only
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(skf.split(X_tr, y_tr))
    fold_info = check_folds(spec, folds, len(X_tr))
    print(f"[0c] OK {N_FOLDS} stratified folds (seed {SEED}) partition the {len(X_tr)} training rows ({fold_info['train_file']}); "
          f"no validation or evaluation row in any fold")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no CV fit, no new metric, nothing written.")
        return

    # Tuning: GridSearchCV on the 2,000 training rows, refit on all of them
    cv, best, tuned, times = {}, {}, {}, {}
    for name in MODELS:
        t1 = time.time()
        gs = GridSearchCV(clone(base_estimator(name)), GRIDS[name], scoring="roc_auc", cv=folds, refit=True)
        gs.fit(X_tr, y_tr)
        res = pd.DataFrame(gs.cv_results_)
        split_cols = [f"split{k}_test_score" for k in range(N_FOLDS)]
        cv[name] = [{"params": {k: v for k, v in p.items()}, "mean_AUC": float(m), "std_AUC": float(s),
                     "rank": int(r), "fold_AUC": [float(x) for x in row]}
                    for p, m, s, r, row in zip(res["params"], res["mean_test_score"], res["std_test_score"],
                                               res["rank_test_score"], res[split_cols].to_numpy())]
        best[name] = {"params": gs.best_params_, "mean_AUC": float(gs.best_score_), "index": int(gs.best_index_)}
        tuned[name] = gs.best_estimator_
        times[f"cv_{name}"] = round(time.time() - t1, 1)
        print(f"    CV {name:<6} {len(res)} configurations, best {gs.best_params_} "
              f"(mean CV AUC {gs.best_score_:.4f}; {times[f'cv_{name}']:.0f} s)")

    # Assessment of the tuned models
    rows = []
    for name in MODELS:
        t1 = time.time()
        r, _, _ = assess(name, tuned[name], data, eps_values, generic)
        rows += r
        times[f"assess_{name}"] = round(time.time() - t1, 1)
        print(f"    assessed {name:<6} ({times[f'assess_{name}']:.0f} s)")
    df = pd.DataFrame(rows)

    # Rules and descriptive comparison
    pick = lambda m, meth, pol="coverage", e=eps_rule: df[(df["model"] == m) & (df["method"] == meth)
                                                          & (df["policy"] == pol) & (df["eps"] == e)].iloc[0]
    asr_lr, asr_rf = float(pick("logreg", "pgd")["ASR"]), float(pick("rf", "exhaustive")["ASR"])
    auc_vqc = float(json.load(open(MODEL_JSON))["AUC"])
    auc_t = {m: float(df[df["model"] == m]["val_AUC"].iloc[0]) for m in MODELS}
    rules = {"i": {"quantity": "tuned logistic, B, PGD, eval, own, coverage, eps = 1", "ASR": asr_lr,
                   "holds_max": RQ3_HOLDS, "depends_min": RQ3_DEPENDS, "verdict": rule_i(asr_lr)},
             "ii": {"quantity": "tuned RF, B, exhaustive, eval, own, coverage, eps = 1", "ASR": asr_rf,
                    "evadable_min": RF_EVADABLE, "verdict": rule_ii(asr_rf)},
             "descriptive_auc": {"vqc": auc_vqc, **{f"tuned_{m}": auc_t[m] for m in MODELS},
                                 "vqc_below_tuned_logreg": auc_vqc < auc_t["logreg"],
                                 "vqc_below_tuned_rf": auc_vqc < auc_t["rf"]}}

    # Outputs
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    run = {"commit": commit, "dirty": dirty, "seed": SEED, "G": cc.G, "eps": eps_values, "eps_rule": eps_rule,
           "fpr_match": FPR_MATCH, "cv": {"n_folds": N_FOLDS, "shuffle": True, "random_state": SEED, "scoring": "roc_auc",
                                          "folds_test_index": [te.tolist() for _, te in folds]},
           "grids": GRIDS, "cv_results": cv, "best": best,
           "fingerprints": {"val_csv_sha256": val_sha, "files_sha256": {p: sha256(p) for p in files},
                            "angles_sha256": angles_sha},
           "checks": {"0a": f"inputs and default scores = {mf.OUT_JSON}", "0b": repro, "0c": fold_info},
           "rules": rules, "phase_seconds": times, "elapsed_s": round(time.time() - t0, 1),
           "versions": {p: version(p) for p in ("numpy", "scikit-learn", "pandas")}}
    json.dump(run, open(OUT_JSON, "w"), indent=2, default=lambda o: None if o is None else str(o))

    pd.set_option("display.width", 250)
    cols = ["model", "policy", "eps", "method", "val_AUC", "thr", "val_FPR", "val_TPR", "eval_TPR", "n_detected",
            "ASR_k", "ASR", "ASR_lo", "ASR_hi", "n_groups", "k_groups", "rate_groups", "wilson_lo_groups",
            "wilson_hi_groups", "mixed_outcome_groups", "generic_group"]
    print("\nBest configurations (5-fold CV AUC on the 2,000 training rows):")
    for m in MODELS:
        print(f"  {m:<6} {best[m]['params']}  mean CV AUC {best[m]['mean_AUC']:.4f}")
    print(f"\nTuned models, attack B, evaluation set, population own (coverage = TPR >= 0.95 on validation; "
          f"fpr_match = validation FPR <= {FPR_MATCH}):")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nRule (i)  tuned logistic, B (PGD), eps {eps_rule}: ASR {asr_lr:.4f} -> {rules['i']['verdict']}")
    print(f"Rule (ii) tuned RF, B (exhaustive), eps {eps_rule}: ASR {asr_rf:.4f} -> {rules['ii']['verdict']}")
    print(f"Descriptive: validation AUC VQC {auc_vqc:.4f}, tuned logistic {auc_t['logreg']:.4f}, tuned RF {auc_t['rf']:.4f}, "
          f"tuned GBDT {auc_t['gbdt']:.4f}; VQC below tuned logistic: {rules['descriptive_auc']['vqc_below_tuned_logreg']}, "
          f"below tuned RF: {rules['descriptive_auc']['vqc_below_tuned_rf']}")
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {run['elapsed_s']} s")


if __name__ == "__main__":
    main()
