"""Per-flow values of the main FakeBrisbane cells, for the paired bootstrap of the QEM differences.

Post hoc. Rule: docs_rules/paired_bootstrap_rule.md (committed before this script was run).
results/a_of_p_seeds.csv and results/r_of_p_seeds.csv store only aggregates per cell. This
script regenerates the per-flow scores behind those aggregates for the cells of the rule and
stores them. It imports the pipeline of scripts/run_a_of_p.py and scripts/run_r_of_p.py and
modifies none of it: same chain, scaled noise model, exact distribution before measurement,
analytic readout, folding c = 1, 3, 5, calibration, QEM configurations, policy R thresholds and
the same random generators (keys [seed, lam, set, factor] and [seed, lam, 3, factor, variant,
eps index]), so the shot samples are exactly those of the stored runs.

Cells: lambda in {0, 16, 24}; configurations none/-, readout/-, both/richardson; 4,096 shots,
seeds 42-46. Attack: transfer, free variant, eps = 0.372; floor: variant "none", eps = 0.

Checks (the script stops and writes nothing if any fails):
  [0a] clean git tree outside results/; evaluation set integrity (load_eval_set of run_a_of_p)
  [0b] the ideal free perturbation at eps = 0.372 has the fingerprint of results/r_of_p_run.json
  [0c] lambda = 0 reproduces the validation AUC of the trained model
  [0d] every cell reproduces the stored rows: AUC, F1, TPR and FPR at coverage of
       results/a_of_p_seeds.csv; thr_cov_R, n_det, ASR, TPR_adv and AUC_adv (attack and floor)
       of results/r_of_p_seeds.csv (tolerance 1e-12; n_det exact)
  [0e] cluster counts of the rule: 1,814 normal and 2,052 attack (input vector, label) groups

Outputs: results/per_flow_qem.npz (scores, thresholds, labels, cluster ids),
         results/per_flow_qem_run.json (commit, inputs, checks, run time),
         results/per_flow_qem_log.txt (console output, written with tee).
"""

import hashlib
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts import run_a_of_p as ap
from scripts import run_r_of_p as rr
from src import adversarial as adv
from src.quantum_classifier import VQC

LAMBDAS = (0.0, 16.0, 24.0)
CONFIGS = (("none", "-"), ("readout", "-"), ("both", "richardson"))
EPS = 0.372
KEYS = (("none", 0.0), ("free", EPS))                    # floor and attack, as in run_r_of_p
TOL = 1e-12
EXPECTED_CLUSTERS = {"normal": 1814, "attack": 2052}
R_COLS = ("thr_cov_R", "ASR", "TPR_adv", "AUC_adv")
OUT_NPZ = "results/per_flow_qem.npz"
OUT_JSON = "results/per_flow_qem_run.json"


def sha256(path):
    # sha256: hex digest of a file, to record the exact inputs and outputs
    return ap.sha256(path)


def cluster_ids(ang, y):
    # cluster_ids: id of the (input vector, label) group of each row, normal groups first
    # (0 .. n_norm - 1) and attack groups after; vectors compared after rounding to 12 decimals
    ids = np.empty(len(y), dtype=np.int64)
    offset, counts = 0, {}
    for lab, name in ((0, "normal"), (1, "attack")):
        m = y == lab
        _, inv = np.unique(np.round(ang[m], 12), axis=0, return_inverse=True)
        ids[m] = inv.ravel() + offset
        counts[name] = int(inv.max() + 1)
        offset += counts[name]
    return ids, counts


def ref_row(df, lam, seed, cfg, extrap, variant=None, eps=None):
    # ref_row: the single stored row of a cell (and of a variant/eps in the R(p) table)
    m = (df["lam"] == lam) & (df["seed"] == seed) & (df["config"] == cfg) & (df["extrap"] == extrap)
    if variant is not None:
        m &= (df["variant"] == variant) & np.isclose(df["eps"], eps)
    r = df[m]
    assert len(r) == 1, f"[0d] stored row not found: {lam}, {seed}, {cfg}/{extrap}, {variant}@{eps}"
    return r.iloc[0]


def main():
    # main: checks, per-flow scores of every cell, reproduction of the stored rows, outputs
    commit, dirty = ap.git_state()
    if dirty:
        sys.exit("Git tree has changes outside results/: commit the script before running it.")
    t0 = time.time()

    info = json.load(open(ap.MODEL_JSON))
    theta = np.array(info["theta"])
    thr_f = {"thr_cov": info["thr_cov"], "thr_bud": info["thr_bud"]}
    ang_val, y_val = ap.load_val_subsample()
    ang_ev, y_ev, val_sha = ap.load_eval_set()
    atk = y_ev == 1
    fam_atk = rr.eval_families()[atk]
    ref_a = pd.read_csv(rr.A_OF_P_CSV)
    ref_r = pd.read_csv(rr.OUT_CSV)
    run_r = json.load(open(rr.OUT_JSON))
    grid = json.load(open(rr.GRID_JSON))["grid"]
    eps_idx = {e: i for i, e in enumerate(grid)}
    assert EPS in eps_idx, f"eps {EPS} not in the grid {grid}"
    groups, counts = cluster_ids(ang_ev, y_ev)
    assert counts == EXPECTED_CLUSTERS, f"[0e] cluster counts {counts} != {EXPECTED_CLUSTERS}"
    print(f"[0a] commit {commit}, tree clean; evaluation set {len(y_ev)} flows ({atk.sum()} attacks); "
          f"[0e] clusters {counts}")

    # Ideal transfer perturbation (free, eps = 0.372), identical to run_r_of_p
    vqc = VQC(n_qubits=ap.N, reps=info["L"])
    _, grad_s = adv.make_score_grad(vqc, theta)
    pert = adv.attack(ang_ev[atk], grad_s, EPS, "free", "pgd")
    fp = rr.fingerprint(pert)
    assert fp == run_r["perturbation_sha256"][f"free@{EPS}"], "[0b] perturbation fingerprint differs from R(p)"
    print(f"[0b] OK free@{EPS} perturbation = R(p) fingerprint")

    qc, x, th = ap.build_circuit(ap.N, info["L"])
    params = list(x) + list(th)
    values = {"val": rr.with_theta(ang_val, theta), "eval": rr.with_theta(ang_ev, theta)}
    b = ap.FakeBrisbane()
    chain = ap.select_chain(b)
    assert list(chain) == run_r["chain"], f"chain {chain} != R(p) chain {run_r['chain']}"
    tqc = ap.transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    folded = {c: ap.fold_global(tqc, c) for c in ap.FACTORS}
    preps = ap.calibration_preps(b, chain)

    shape = (len(LAMBDAS), len(CONFIGS), len(ap.SEEDS))
    s_clean = np.empty(shape + (len(y_ev),))
    s_adv = np.empty(shape + (int(atk.sum()),))
    s_floor = np.empty(shape + (int(atk.sum()),))
    thr = np.empty(shape)
    max_diff = 0.0
    z_ideal_ev = None
    for li, lam in enumerate(LAMBDAS):
        t_lam = time.time()
        model = ap.build_noise_model(b, lam, chain)
        A = ap.forward_mats(b, chain, lam)
        P = {(s, c): ap.apply_tensored(ap.exact_probs(folded[c], params, values[s], chain, model), A)
             for s in ("val", "eval") for c in ap.FACTORS}
        P_cal = [ap.apply_tensored(ap.exact_probs(pc, None, None, chain, model), A)[0] for pc in preps]
        P_adv = {("none", 0.0): {c: P["eval", c][atk] for c in ap.FACTORS},
                 ("free", EPS): {c: ap.apply_tensored(ap.exact_probs(folded[c], params, rr.with_theta(pert, theta),
                                                                     chain, model), A) for c in ap.FACTORS}}
        if lam == 0.0:
            auc0 = roc_auc_score(y_val, ap.score(ap.parity(P["val", 1], ap.N)))
            assert abs(auc0 - info["AUC"]) < ap.AUC_TOL, f"[0c] lam = 0: AUC {auc0} vs {info['AUC']}"
            z_ideal_ev = ap.parity(P["eval", 1], ap.N)
            print(f"[0c] OK lam = 0 reproduces the validation AUC ({auc0:.6f})")

        lam_code = int(round(lam * 10))
        for si, seed in enumerate(ap.SEEDS):
            # same generators as run_a_of_p / run_r_of_p, so the shot samples are identical
            probs = {(s, c): ap.sample(P[s, c], np.random.default_rng([seed, lam_code, ap.SET_CODE[s], c]))
                     for s in ("val", "eval") for c in ap.FACTORS}
            cal = [ap.sample(P_cal[k][None, :], np.random.default_rng([seed, lam_code, ap.SET_CODE["cal"], k]))[0]
                   for k in (0, 1)]
            probs_adv = {(v, e): {c: ap.sample(P_adv[v, e][c], np.random.default_rng(
                [seed, lam_code, rr.ADV_CODE, c, rr.VAR_CODE[v], eps_idx[e]])) for c in ap.FACTORS}
                for v, e in KEYS}
            mats = ap.readout_matrices(cal[0], cal[1], ap.N)
            z = {s: ap.z_by_config({c: probs[s, c] for c in ap.FACTORS}, mats) for s in ("val", "eval")}
            z_adv = {k: ap.z_by_config(probs_adv[k], mats) for k in KEYS}
            for ci, cfg_key in enumerate(CONFIGS):
                cfg, extrap = cfg_key
                clean = ap.evaluate(y_val, z["val"][cfg_key], y_ev, z["eval"][cfg_key], z_ideal_ev, thr_f)
                rr.check_clean(ref_a, lam, seed, cfg, extrap, clean)       # [0d] A(p) rows
                t = ap.choose_thresholds(y_val, ap.score(z["val"][cfg_key]))["thr_cov"]
                sc = ap.score(z["eval"][cfg_key])
                s_clean[li, ci, si], thr[li, ci, si] = sc, t
                s_floor[li, ci, si] = ap.score(z_adv["none", 0.0][cfg_key])
                s_adv[li, ci, si] = ap.score(z_adv["free", EPS][cfg_key])
                for (v, e), s_k in ((("none", 0.0), s_floor[li, ci, si]), (("free", EPS), s_adv[li, ci, si])):
                    got = {"thr_cov_R": t, **rr.adv_metrics(sc[atk], s_k, sc[~atk], t, fam_atk)}
                    ref = ref_row(ref_r, lam, seed, cfg, extrap, v, e)
                    assert int(ref["n_det"]) == got["n_det"], f"[0d] n_det differs: {lam}, {seed}, {cfg}, {v}"
                    for col in R_COLS:
                        d = abs(float(ref[col]) - float(got[col]))
                        max_diff = max(max_diff, d)
                        assert d <= TOL, f"[0d] {col} differs: {lam}, {seed}, {cfg}/{extrap}, {v}@{e}: {d:.2e}"
        print(f"    lam = {lam:<4} [0d] OK 3 configurations x 5 seeds = stored rows ({time.time() - t_lam:.0f} s)")
    print(f"[0d] max difference to the stored rows {max_diff:.1e} (tolerance {TOL:g})")

    np.savez_compressed(OUT_NPZ, lambdas=np.array(LAMBDAS), configs=np.array([f"{c}/{e}" for c, e in CONFIGS]),
                        seeds=np.array(ap.SEEDS), y=y_ev, attack_positions=np.flatnonzero(atk), groups=groups,
                        s_clean=s_clean, s_adv=s_adv, s_floor=s_floor, thr_cov_R=thr)
    meta = {"commit": commit, "dirty": dirty, "rule": "docs_rules/paired_bootstrap_rule.md",
            "val_csv_sha256": val_sha, "chain": list(chain), "lambdas": list(LAMBDAS),
            "configs": [f"{c}/{e}" for c, e in CONFIGS], "seeds": list(ap.SEEDS), "shots": ap.SHOTS,
            "eps": EPS, "variant": "free", "perturbation_sha256": fp, "clusters": counts,
            "inputs_sha256": {p: sha256(p) for p in (rr.A_OF_P_CSV, rr.OUT_CSV, rr.OUT_JSON)},
            "checks": {"max_diff_stored_rows": max_diff, "tol": TOL},
            "npz_sha256": sha256(OUT_NPZ), "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scikit-learn")}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2)
    print(f"\nOutputs: {OUT_NPZ}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
