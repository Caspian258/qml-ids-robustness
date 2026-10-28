"""Phase 1, stage A: VQC on validation only.

Trains the VQC for L in {1, 2, 3} with 5 initialisation seeds on the 2,000-row training subsample,
chooses both thresholds and reports metrics on the 5,000-row validation subsample, applies the
L rule fixed before seeing results, and trains the classical baselines (RF, logistic) on the
same rows and angles. Test data is not read here (stage B).
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.classical_baseline import build_models
from src.metrics import choose_thresholds, summary_metrics
from src.quantum_classifier import VQC
from src.reduction import to_angles

INPUT_JSON = Path("models/vqc_input.json")
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models/vqc")
RESULTS_DIR = Path("results")
SEEDS = (42, 43, 44, 45, 46)   # initialisation seeds of the VQC; model seeds of the baselines
L_GRID = (1, 2, 3)             # ansatz layers swept by the L rule
AUC_TOL = 0.01                 # L rule tolerance on the mean validation AUC
MAXITER = 300                  # L-BFGS-B iteration cap
N_QISKIT_CHECK = 50            # validation rows checked against StatevectorEstimator per model


def sha256(path):
    # sha256: hex digest of a file, read in 1 MB blocks
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state():
    # git_state: short commit hash and whether the tree differs from it,
    # ignoring models/ and results/ (outputs of this script)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!models", ":!results"],
                            capture_output=True, text=True, check=True).stdout.strip()
    return commit, bool(status)


def load_subset(spec, scaler):
    # load_subset: checks the CSV's SHA-256, takes the stored row positions and
    # returns (angles X, labels y); fails if size or prevalence differ from the JSON
    path = DATA_DIR / spec["file"]
    if sha256(path) != spec["sha256"]:
        raise RuntimeError(f"{path} does not match the SHA-256 stored in {INPUT_JSON}")
    df = pd.read_csv(path).iloc[spec["positions"]]
    if len(df) != spec["n"] or not np.isclose(df["label"].mean(), spec["prevalence"], atol=1e-4):
        raise RuntimeError(f"{path}: subsample size or prevalence differs from {INPUT_JSON}")
    return to_angles(df, scaler), df["label"].to_numpy()


def evaluate(y_val, s_val):
    # evaluate: chooses both thresholds on validation and returns the metric row plus thresholds
    thr = choose_thresholds(y_val, s_val)
    row = summary_metrics(y_val, s_val, thr["thr_cov"], thr["thr_bud"])
    row.update(thr_cov=float(thr["thr_cov"]), thr_bud=float(thr["thr_bud"]))
    return row


def main():
    # main: runs the VQC grid, the L rule and the same-rows baselines; writes CSV and JSON outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true",
                        help="run from an uncommitted tree (debug only; recorded in the outputs)")
    args = parser.parse_args()
    commit, dirty = git_state()
    if dirty and not args.allow_dirty:
        raise SystemExit("working tree has uncommitted changes: commit the script before running")
    meta = {"commit": commit, "dirty": dirty}

    spec = json.loads(INPUT_JSON.read_text())
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # 1. VQC: L x seed grid; each fitted model is checked against Qiskit and saved as JSON
    rows = []
    for L in L_GRID:
        for seed in SEEDS:
            t0 = time.perf_counter()
            model = VQC(n_qubits=spec["k"], reps=L).fit(X_tr, y_tr, seed=seed, maxiter=MAXITER)
            secs = time.perf_counter() - t0
            diff = model.verify_against_qiskit(X_va, model.theta_, n_rows=N_QISKIT_CHECK)
            row = {"model": "vqc", "L": L, "seed": seed, "n_params": model.n_params,
                   **evaluate(y_va, model.score(X_va)),
                   "final_loss": float(model.result_.fun), "nit": int(model.result_.nit),
                   "hit_maxiter": int(model.result_.nit) >= MAXITER,
                   "qiskit_diff": diff, "fit_seconds": secs}
            rows.append(row)
            record = {**row, **meta, "message": str(model.result_.message),
                      "theta0": model.theta0_.tolist(), "theta": model.theta_.tolist(),
                      "loss_history": model.loss_history_}
            (MODEL_DIR / f"vqc_L{L}_seed{seed}.json").write_text(json.dumps(record, indent=2))
            print(f"L={L} seed={seed}  AUC={row['AUC']:.4f}  TPR@FPR0.01={row['TPR@FPR0.01']:.3f}  "
                  f"loss={row['final_loss']:.4f}  it={row['nit']}  {secs:.0f}s")
    vqc = pd.DataFrame(rows)

    # 2. L rule (fixed before seeing results): smallest L whose mean validation AUC
    #    is within AUC_TOL of the best mean
    mean_auc = vqc.groupby("L")["AUC"].mean()
    L_star = int(min(L for L in L_GRID if mean_auc[L] >= mean_auc.max() - AUC_TOL))
    selection = {"rule": f"smallest L with mean val AUC >= best mean - {AUC_TOL}",
                 "mean_auc": {int(L): float(a) for L, a in mean_auc.items()},
                 "L_selected": L_star, "any_hit_maxiter": bool(vqc["hit_maxiter"].any()), **meta}

    # 3. Classical baselines on exactly the same 2,000 rows and the same angles
    base_rows = []
    for seed in SEEDS:
        for name, clf in build_models(seed).items():
            clf.fit(X_tr, y_tr)
            base_rows.append({"model": name, "seed": seed,
                              **evaluate(y_va, clf.predict_proba(X_va)[:, 1])})
    base = pd.DataFrame(base_rows)

    # 4. Outputs
    vqc.assign(**meta).to_csv(RESULTS_DIR / "vqc_val_seeds.csv", index=False)
    base.assign(**meta).to_csv(RESULTS_DIR / "vqc_baselines_same_rows_val_seeds.csv", index=False)
    (RESULTS_DIR / "vqc_L_selection.json").write_text(json.dumps(selection, indent=2))

    # 5. Summary: mean and sample standard deviation over the 5 seeds
    cols = ["AUC", "F1@0.5", "FPR@TPR0.95", "alertas_falsas_100k", "TPR@FPR0.01"]
    table = pd.concat([vqc.assign(model="vqc_L" + vqc["L"].astype(str)), base])
    print(table.groupby("model")[cols].agg(["mean", "std"]).round(3).to_string())
    print(f"mean val AUC by L: {selection['mean_auc']}  ->  L = {L_star}")
    if selection["any_hit_maxiter"]:
        print("WARNING: at least one VQC fit reached the iteration cap")


if __name__ == "__main__":
    main()