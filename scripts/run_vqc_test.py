"""Phase 1, stage B: single evaluation on the 10,000-row test subsample.

Uses the L chosen in stage A (results/vqc_L_selection.json), the stored VQC weights and each
model's validation thresholds without changes. Baselines are refitted on the same 2,000 rows
with the same seeds. Before test is scored, every model must reproduce its stage A validation AUC.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.run_vqc_val import (DATA_DIR, INPUT_JSON, MODEL_DIR, RESULTS_DIR, SEEDS,
                                 git_state, load_subset, sha256)
from src.classical_baseline import build_models
from src.metrics import summary_metrics
from src.quantum_classifier import VQC
from src.reduction import to_angles

FAMILIES = ("Exploits", "Fuzzers", "Generic", "Reconnaissance", "DoS")  # fixed in the protocol
AUC_REPRO_TOL = 1e-9   # max |validation AUC now - validation AUC stored in stage A|


def load_test(spec, scaler):
    # load_test: like load_subset, but also returns the attack family of each row
    path = DATA_DIR / spec["file"]
    if sha256(path) != spec["sha256"]:
        raise RuntimeError(f"{path} does not match the SHA-256 stored in {INPUT_JSON}")
    df = pd.read_csv(path).iloc[spec["positions"]]
    if len(df) != spec["n"] or not np.isclose(df["label"].mean(), spec["prevalence"], atol=1e-4):
        raise RuntimeError(f"{path}: subsample size or prevalence differs from {INPUT_JSON}")
    return to_angles(df, scaler), df["label"].to_numpy(), df["attack_cat"].to_numpy()


def check_repro(name, seed, auc_now, auc_stored):
    # check_repro: stops before any test scoring if a model does not reproduce its stage A AUC
    if abs(auc_now - auc_stored) > AUC_REPRO_TOL:
        raise RuntimeError(f"{name} seed {seed}: validation AUC {auc_now:.12f} "
                           f"differs from stored {auc_stored:.12f}")


def family_rows(model, seed, families, scores, thr_cov, thr_bud):
    # family_rows: detection rate per family at both thresholds (attack if score >= threshold)
    rows = []
    for fam in FAMILIES:
        mask = families == fam
        rows.append({"model": model, "seed": seed, "family": fam, "n": int(mask.sum()),
                     "det_cov": float((scores[mask] >= thr_cov).mean()),
                     "det_bud": float((scores[mask] >= thr_bud).mean())})
    return rows


def main():
    # main: rebuilds every stage A model, checks it, scores test once and writes the outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run from an uncommitted tree (debug only; recorded in the outputs)")
    args = parser.parse_args()
    commit, dirty = git_state()
    if dirty and not args.allow_dirty:
        raise SystemExit("working tree has uncommitted changes: commit the script before running")
    meta = {"commit": commit, "dirty": dirty}

    spec = json.loads(INPUT_JSON.read_text())
    L = json.loads((RESULTS_DIR / "vqc_L_selection.json").read_text())["L_selected"]
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])

    # 1. Rebuild all models and check them on validation (test not loaded yet)
    models = []   # (name, seed, scoring function, thr_cov, thr_bud)
    for seed in SEEDS:
        rec = json.loads((MODEL_DIR / f"vqc_L{L}_seed{seed}.json").read_text())
        vqc = VQC(n_qubits=spec["k"], reps=L)
        vqc.theta_ = np.array(rec["theta"])
        vqc.verify_against_qiskit(X_va, vqc.theta_)
        check_repro(f"vqc_L{L}", seed, roc_auc_score(y_va, vqc.score(X_va)), rec["AUC"])
        models.append((f"vqc_L{L}", seed, vqc.score, rec["thr_cov"], rec["thr_bud"]))

    base_val = pd.read_csv(RESULTS_DIR / "vqc_baselines_same_rows_val_seeds.csv")
    for seed in SEEDS:
        for name, clf in build_models(seed).items():
            clf.fit(X_tr, y_tr)
            stored = base_val[(base_val["model"] == name) & (base_val["seed"] == seed)].iloc[0]
            score = lambda X, c=clf: c.predict_proba(X)[:, 1]   # bind this clf, not the last one
            check_repro(name, seed, roc_auc_score(y_va, score(X_va)), stored["AUC"])
            models.append((name, seed, score, stored["thr_cov"], stored["thr_bud"]))
    print(f"all {len(models)} models reproduce their stage A validation AUC")

    # 2. Single evaluation on test with the validation thresholds unchanged
    X_te, y_te, fam_te = load_test(spec["subsets"]["test"], spec["scaler"])
    rows, fam_rows = [], []
    for name, seed, score, thr_cov, thr_bud in models:
        s_te = score(X_te)
        rows.append({"model": name, "seed": seed,
                     **summary_metrics(y_te, s_te, thr_cov, thr_bud),
                     "thr_cov": float(thr_cov), "thr_bud": float(thr_bud)})
        fam_rows += family_rows(name, seed, fam_te, s_te, thr_cov, thr_bud)
    test = pd.DataFrame(rows)
    fams = pd.DataFrame(fam_rows)

    # 3. Outputs
    test.assign(**meta).to_csv(RESULTS_DIR / "vqc_test_seeds.csv", index=False)
    fams.assign(**meta).to_csv(RESULTS_DIR / "vqc_test_family_seeds.csv", index=False)

    # 4. Summary: mean and sample standard deviation over the 5 seeds
    cols = ["AUC", "F1@0.5", "TPR_cov", "FPR@TPR0.95", "alertas_falsas_100k",
            "TPR@FPR0.01", "FPR_bud"]
    print(test.groupby("model")[cols].agg(["mean", "std"]).round(3).to_string())
    print(fams.groupby(["family", "model"])[["n", "det_cov", "det_bud"]].mean()
              .round(3).unstack("model").to_string())


if __name__ == "__main__":
    main()