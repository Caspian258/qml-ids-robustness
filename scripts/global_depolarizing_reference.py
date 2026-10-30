"""Phase 3, step 11: analytic reference for the global depolarizing channel.

Under a global depolarizing channel E_p(rho) = (1 - p) rho + p I / 2^n, the expectation of the
traceless parity observable only shrinks: <Z^4>_p = (1 - p) <Z^4>. So the score moves toward 0.5,
s_p = 0.5 + (1 - p)(s - 0.5), without changing the order of the flows. No circuit is simulated.

Two versions, both with policy R (coverage threshold re-chosen on the 5,000-row validation subsample
with the same p and the same shots):
  exact (N = infinity): by construction AUC, detected attacks and ASR do not depend on p;
                        the script checks it (<= 1e-12) instead of assuming it
  shots (N = 4,096):    parity sampled as Binomial(N, (1 + z_p) / 2), seeds 42-46 (as in
                        shot_noise_ideal.py); the signal shrinks by (1 - p) and the shot error
                        does not, so AUC and ASR may change; this isolates the role of variance
                        with a single knob (b, expected, not measured before this run)

Fixed before running (2026-10-30): 1 - p in {1, 1/2, 1/4, 1/8, 1/16, 1/32}, that is
p in {0, 0.5, 0.75, 0.875, 0.9375, 0.96875}; powers of two make (1 - p) * z exact in floating point.
Cells: floor (eps = 0, fresh shot samples), free {0.372, 1.0}, B 1.0, with the same ideal PGD
perturbations as R(p). Evaluation set, attacks only perturbed.

Checks (any failure stops the script):
  [0a] clean git tree
  [0b] the perturbations have the SHA-256 fingerprints stored in results/r_of_p_run.json
  [0c] p = 0, exact: ASR, n_det and AUC_adv equal the lambda = 0 / exact / no-QEM rows of
       results/r_of_p_seeds.csv (<= 1e-12); thr_cov_R within 1e-9 (Aer vs NumPy rounding)
  [0d] exact: for every p, AUC, n_det, ASR and AUC_adv equal those of p = 0 (<= 1e-12)
Outputs: results/global_depol_reference.csv and .json.
Run from the repository root: python -m scripts.global_depolarizing_reference
"""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts import run_a_of_p as ap
from scripts import run_r_of_p as rp
from scripts.run_vqc_val import git_state
from scripts.shot_noise_ideal import sample_parity
from src import adversarial as adv
from src.quantum_classifier import VQC

K_HALVINGS = (0, 1, 2, 3, 4, 5)                  # 1 - p = 2^-k
CELLS = (("none", 0.0), ("free", 0.372), ("free", 1.0), ("B", 1.0))
OUT_CSV = "results/global_depol_reference.csv"
OUT_JSON = "results/global_depol_reference.json"
TOL, THR_TOL = 1e-12, 1e-9


def score(z):
    # score: VQC score from <ZZZZ>, as in Phase 1 (same formula as ap.score)
    return (1 - z) / 2


def cell_rows(z_val, z_ev, z_adv, y_val, atk, fam_atk):
    # cell_rows: policy R threshold on validation, clean metrics on the evaluation set, and the
    # adversarial metrics of run_r_of_p.adv_metrics for every cell. z_adv maps a cell to the
    # parities of the (perturbed or re-sampled) attack flows. Returns a list of dicts.
    s_val, s_ev = score(z_val), score(z_ev)
    thr = ap.choose_thresholds(y_val, s_val)["thr_cov"]
    y_ev = atk.astype(int)
    clean = {"thr_cov_R": thr, "AUC": roc_auc_score(y_ev, s_ev),
             "TPR_cov": float(np.mean(s_ev[atk] >= thr)), "FPR_cov": float(np.mean(s_ev[~atk] >= thr))}
    rows = []
    for v, e in CELLS:
        m = rp.adv_metrics(s_ev[atk], score(z_adv[v, e]), s_ev[~atk], thr, fam_atk)
        rows.append({"variant": v, "eps": e, **clean, **m})
    return rows


def main():
    # main: checks, ideal parities, exact and shot versions for every p, invariance checks, outputs
    t_start = time.time()
    commit, dirty = git_state()
    if dirty:
        raise SystemExit("[0a] git tree has changes: commit the script before running it")
    print(f"[0a] commit {commit}, clean tree")

    info = json.load(open(ap.MODEL_JSON))
    theta = np.array(info["theta"])
    ang_val, y_val = ap.load_val_subsample()
    ang_ev, y_ev, _ = ap.load_eval_set()
    atk = y_ev == 1
    fam_atk = rp.eval_families()[atk]
    grid = json.load(open(rp.GRID_JSON))["grid"]
    eps_idx = {e: i for i, e in enumerate(grid)}
    X_atk = ang_ev[atk]

    # Ideal perturbations, identical to R(p): same model, gradient and attack call
    vqc = VQC(n_qubits=ap.N, reps=info["L"])
    s_np, grad_s = adv.make_score_grad(vqc, theta)
    pert = {(v, e): adv.attack(X_atk, grad_s, e, v, "pgd") for v, e in CELLS if e > 0}
    ref_fp = json.load(open(rp.OUT_JSON))["perturbation_sha256"]
    for (v, e), X in pert.items():
        assert rp.fingerprint(X) == ref_fp[f"{v}@{e}"], f"[0b] perturbation {v}@{e} differs from R(p)"
    print(f"[0b] OK: {len(pert)} perturbations match the fingerprints of {rp.OUT_JSON}")

    # Ideal parities <ZZZZ> (exact, NumPy simulator); consistency with the score used by the attack
    z0_val = vqc.expval(ang_val, theta)
    z0_ev = vqc.expval(ang_ev, theta)
    z0_adv = {("none", 0.0): z0_ev[atk], **{k: vqc.expval(X, theta) for k, X in pert.items()}}
    gap = np.max(np.abs(score(z0_ev) - s_np(ang_ev)))
    assert gap <= TOL, f"[0b] expval and the attack score disagree: {gap:.2e}"

    rows = []
    for k in K_HALVINGS:
        f = 2.0 ** -k                       # 1 - p, a power of two
        p = 1.0 - f
        zv, ze = f * z0_val, f * z0_ev      # exact shrink of the signal
        za = {c: f * z for c, z in z0_adv.items()}
        for r in cell_rows(zv, ze, za, y_val, atk, fam_atk):
            rows.append({"p": p, "one_minus_p": f, "N": "exact", "seed": -1, **r})
        for seed in ap.SEEDS:
            rng = lambda *code: np.random.default_rng([seed, k, *code])   # independent generator per sample set
            zv_s = sample_parity(zv, ap.SHOTS, rng(0))
            ze_s = sample_parity(ze, ap.SHOTS, rng(1))
            za_s = {(v, e): sample_parity(za[v, e], ap.SHOTS, rng(3, rp.VAR_CODE[v], eps_idx[e])) for v, e in CELLS}
            for r in cell_rows(zv_s, ze_s, za_s, y_val, atk, fam_atk):
                rows.append({"p": p, "one_minus_p": f, "N": ap.SHOTS, "seed": seed, **r})
    df = pd.DataFrame(rows)

    # [0c] p = 0 exact reproduces the lambda = 0 / exact / no-QEM rows of R(p)
    ref = pd.read_csv(rp.OUT_CSV, dtype={"N": str})
    ref = ref[(ref["lam"] == 0) & (ref["N"] == "exact") & (ref["config"] == "none")]
    ex = df[df["N"] == "exact"]
    for v, e in CELLS:
        a = ex[(ex["p"] == 0) & (ex["variant"] == v) & np.isclose(ex["eps"], e)].iloc[0]
        b = ref[(ref["variant"] == v) & np.isclose(ref["eps"], e)]
        assert len(b) == 1, f"[0c] reference row not found: {v}@{e}"
        b = b.iloc[0]
        for c in ("ASR", "n_det", "AUC_adv"):
            assert abs(a[c] - b[c]) <= TOL, f"[0c] {v}@{e} {c}: {a[c]} vs {b[c]}"
        assert abs(a["thr_cov_R"] - b["thr_cov_R"]) <= THR_TOL, f"[0c] {v}@{e} thr: {a['thr_cov_R']} vs {b['thr_cov_R']}"
    print(f"[0c] OK: p = 0 exact reproduces {rp.OUT_CSV} (lambda = 0, exact, no QEM) in {len(CELLS)} cells")

    # [0d] exact invariance under the global depolarizing channel
    base = ex[ex["p"] == 0].set_index(["variant", "eps"])
    for _, r in ex.iterrows():
        b = base.loc[(r["variant"], r["eps"])]
        for c in ("AUC", "n_det", "ASR", "AUC_adv"):
            assert abs(r[c] - b[c]) <= TOL, f"[0d] p={r['p']} {r['variant']}@{r['eps']} {c}: {r[c]} vs {b[c]}"
    print(f"[0d] OK: exact AUC, n_det, ASR and AUC_adv do not depend on p ({len(K_HALVINGS)} values of p)")

    # Summary: shots, mean ± s.d. over seeds; exact ASR for reference; typical signal vs shot error
    sh = df[df["N"] != "exact"].copy()
    sh["cell"] = sh["variant"] + "@" + sh["eps"].map(lambda e: f"{e:g}")
    agg = sh.groupby(["p", "cell"])["ASR"].agg(["mean", "std"]).unstack("cell")
    clean = sh[sh["variant"] == "none"].groupby("p")[["AUC", "FPR_cov"]].agg(["mean", "std"])
    se_z = 1.0 / np.sqrt(ap.SHOTS)          # upper bound of the shot standard error of z
    print(f"\nMedian |z| on the evaluation set vs shot s.e. of z (<= {se_z:.4f}):")
    for k in K_HALVINGS:
        print(f"  1 - p = 1/{2 ** k:<2d}  median |z_p| = {2.0 ** -k * np.median(np.abs(z0_ev)):.4f}")
    pd.set_option("display.width", 200)
    print("\nASR with 4,096 shots (mean / s.d. over 5 seeds), policy R:")
    print(agg.round(3).to_string())
    print("\nClean AUC and FPR at the coverage threshold with shots (mean / s.d.):")
    print(clean.round(4).to_string())
    print("\nExact ASR (same for every p by [0d]): "
          + ", ".join(f"{v}@{e:g} {base.loc[(v, e), 'ASR']:.3f}" for v, e in CELLS))

    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    json.dump({"commit": commit, "p": [1.0 - 2.0 ** -k for k in K_HALVINGS], "shots": ap.SHOTS,
               "seeds": list(ap.SEEDS), "cells": [f"{v}@{e}" for v, e in CELLS],
               "n_attacks": int(atk.sum()), "checks": ["0a", "0b", "0c", "0d"],
               "median_abs_z_ideal_eval": float(np.median(np.abs(z0_ev))),
               "elapsed_s": round(time.time() - t_start, 1)}, open(OUT_JSON, "w"), indent=2)
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON} (commit {commit}); total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
