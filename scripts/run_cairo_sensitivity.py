"""Sensitivity analysis on FakeCairoV2 (paper appendix): A(p) and R(p) with the reduced protocol.

Protocol, fixed and versioned before running:
  - evaluation set of models/vqc_eval_split.json (5,000 rows) and validation subsample (5,000 rows)
    for the R policy thresholds, the same sets as A(p) and R(p)
  - FakeCairoV2 scaled by lambda with src/noise_models.py; same qubit rule (chain (10, 12, 15, 18),
    cx on 10->12 and 18->15, ecr on 15->12), same transpilation (optimization_level = 1, seed 42)
  - lambda in {0, 1, 8, 16, 24}; ceiling 0.5 / 0.012 = 41.7 (scripts/check_cairo.py)
  - QEM: none, readout, readout + ZNE Richardson, readout + ZNE linear; folding c = 1, 3, 5
  - R policy: thresholds re-chosen on the validation subsample with the same lambda, QEM and shots
  - 4,096 shots; exact (N = inf) + 5 seeds (42-46), with the same generators as run_r_of_p.py
    (validation, evaluation, calibration and perturbed samples)
  - floor (eps = 0), free attack with eps in {0.372, 1.0} and variant B with eps = 1.0; the
    perturbations are those of R(p): computed once on the ideal model, independent of lambda,
    QEM and backend, and checked against the SHA-256 fingerprints of results/r_of_p_run.json
  - outputs: A(p) (clean AUC and coverage FPR) and R(p) (ASR, floor, excess over the floor)
The only change with respect to R(p) is the backend; it is a sensitivity check, not a
replacement of the FakeBrisbane curves.

Replication criteria, fixed before running (printed as SÍ / NO; if one is NO it is reported as
not replicated, without readjusting anything):
  (1) with readout mitigation, the exact ASR of the free attack with eps = 1 varies <= 0.05
      between lambda = 0 and 24 (max - min over the lambda grid)
  (2) the excess of B (eps = 1) over the floor, paired by seed and averaged over the 5 seeds,
      is <= 0.01 in every cell (lambda x QEM)
  (3) with lambda = 0, the floor of readout + ZNE Richardson is larger than that of readout
      alone (mean of the 5 seeds)
  (4) there is at least one cell (lambda in {16, 24}, eps in {0.372, 1.0}, free attack, exact
      ASR) in which:
      (a) |ASR without QEM - ASR with readout mitigation| > 0.05, and
      (b) in that same cell, |ASR with readout mitigation - ASR at lambda = 0 (same eps)| <= 0.05.
      All cells are reported, whether they meet it or not.
      Reason: 0.05 is the same tolerance as criterion (1), so that "flat" and "changes" do not
      overlap; both eps are used because on FakeBrisbane the effect appeared at eps = 0.372 with
      lambda = 16 and at eps = 1.0 with lambda = 24.

Pre-checks (any failure stops the script, except [0d] with shots, which is reported):
  [0a] clean tree; SHA-256, size and prevalence of the evaluation set; disjoint from the
       validation subsample (load_eval_set of run_a_of_p.py); chain (10, 12, 15, 18);
       perturbation fingerprints equal to results/r_of_p_run.json
  [0b] Aer vs multinomial (precheck of run_a_of_p.py, lambda = 8, on Cairo)
  [0c] lambda = 0 reproduces the Phase 1 validation AUC
  [0d] lambda = 0 (empty noise model, independent of the backend): the exact clean score on
       the evaluation set equals the NumPy ideal (<= 1e-9); exact thresholds and clean metrics
       equal the lambda = 0 rows of FakeBrisbane (r_of_p_seeds.csv, a_of_p_seeds.csv; <= 1e-9).
       With shots they should be identical; any difference is printed and saved, never adjusted.
       The ASR of each key is compared too (report only).
  [0e] lambda = 0, without sampling: the perturbed score of Aer equals the NumPy simulator (<= 1e-9)
Modes that write nothing to results/ and may run with a dirty tree:
  --checks-only  [0a]-[0e] with lambda = 0 only; prints no attack metric
  --time-lam L   computes one full lambda cell and prints only the elapsed times
"""

import argparse
import json
import sys
import time
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qiskit_ibm_runtime.fake_provider import FakeCairoV2
from sklearn.metrics import roc_auc_score

from scripts import run_a_of_p as ap
from scripts import run_r_of_p as rr
from scripts import run_test_final as tf
from src import adversarial as adv
from src.quantum_classifier import VQC

LAMBDAS = (0.0, 1.0, 8.0, 16.0, 24.0)                        # same grid as the test run
CONFIGS = (("none", "-"), ("readout", "-"), ("both", "richardson"), ("both", "linear"))
EPS_FREE = (0.372, 1.0)
EPS_B = (1.0,)
EXPECTED_CHAIN = (10, 12, 15, 18)
EXACT_TOL = 1e-9                                             # [0d] exact and [0e]
SAME_TOL = 1e-12                                             # [0d] shots: "identical"
CRIT1_RANGE, CRIT2_EXCESS, CRIT4_DELTA = 0.05, 0.01, 0.05
CRIT4_LAMS = (16.0, 24.0)                                    # criterion (4): lambdas of the cells
A_OF_P_CSV = "results/a_of_p_seeds.csv"
OUT_CSV = "results/cairo_sensitivity_seeds.csv"
OUT_JSON = "results/cairo_sensitivity_run.json"
VERSIONS = ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scikit-learn")


def setup():
    # setup: loads data and model, computes the ideal perturbations, checks their fingerprints
    # against R(p) and prepares the Cairo chain, transpiled circuit, folds and calibration preps
    assert (LAMBDAS, CONFIGS, EPS_FREE, EPS_B) == (tf.LAMBDAS, tf.CONFIGS, tf.EPS_FREE, tf.EPS_B), \
        "the reduced protocol differs from the test run"
    info = json.load(open(ap.MODEL_JSON))
    theta = np.array(info["theta"])
    ang_val, y_val = ap.load_val_subsample()
    ang_ev, y_ev, val_sha = ap.load_eval_set()               # SHA-256, size, prevalence, disjoint
    fam = rr.eval_families()
    atk = y_ev == 1

    grid = json.load(open(rr.GRID_JSON))["grid"]
    eps_free, eps_b = tf.pick_eps(grid, EPS_FREE), tf.pick_eps(grid, EPS_B)
    vqc = VQC(n_qubits=ap.N, reps=info["L"])
    s_np, grad_s = adv.make_score_grad(vqc, theta)
    X_atk = ang_ev[atk]
    pert = {("free", e): adv.attack(X_atk, grad_s, e, "free", "pgd") for e in eps_free}
    pert.update({("B", e): adv.attack(X_atk, grad_s, e, "B", "pgd") for e in eps_b})
    ref_fp = json.load(open(rr.OUT_JSON))["perturbation_sha256"]
    fps = {f"{v}@{e}": rr.fingerprint(X) for (v, e), X in pert.items()}
    for k, h in fps.items():
        assert ref_fp[k] == h, f"[0a] perturbation {k} differs from R(p): {h} vs {ref_fp[k]}"

    qc, x, th = ap.build_circuit(ap.N, info["L"])
    b = FakeCairoV2()
    chain = ap.select_chain(b)
    assert chain == EXPECTED_CHAIN, f"[0a] chain {chain} differs from {EXPECTED_CHAIN}"
    tqc = ap.transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    links = [(i.operation.name, [tqc.find_bit(q).index for q in i.qubits]) for i in tqc.data
             if i.operation.num_qubits == 2]
    return SimpleNamespace(
        info=info, theta=theta, thr_f={"thr_cov": info["thr_cov"], "thr_bud": info["thr_bud"]},
        y_val=y_val, y_ev=y_ev, val_sha=val_sha, atk=atk, fam_atk=fam[atk], ang_ev=ang_ev,
        grid=grid, eps_idx={e: i for i, e in enumerate(grid)}, eps_free=eps_free, eps_b=eps_b,
        pert=pert, keys=[("none", 0.0)] + list(pert), fps=fps, s_np=s_np,
        z_ideal_ev=1 - 2 * s_np(ang_ev),                     # ideal <ZZZZ> from score s = (1 - z) / 2
        params=list(x) + list(th),
        values={"val": rr.with_theta(ang_val, theta), "eval": rr.with_theta(ang_ev, theta)},
        b=b, chain=chain, tqc=tqc, links=links,
        folded={c: ap.fold_global(tqc, c) for c in ap.FACTORS}, preps=ap.calibration_preps(b, chain))


def exact_distributions(ctx, lam):
    # exact_distributions: distributions after the model's readout (analytic), for validation,
    # evaluation, the two calibration preps and every perturbation key, for each fold factor
    model = ap.build_noise_model(ctx.b, lam, ctx.chain)
    A = ap.forward_mats(ctx.b, ctx.chain, lam)
    P = {(s, c): ap.apply_tensored(ap.exact_probs(ctx.folded[c], ctx.params, ctx.values[s], ctx.chain, model), A)
         for s in ("val", "eval") for c in ap.FACTORS}
    P_cal = [ap.apply_tensored(ap.exact_probs(pc, None, None, ctx.chain, model), A)[0] for pc in ctx.preps]
    P_adv = {("none", 0.0): {c: P["eval", c][ctx.atk] for c in ap.FACTORS}}
    for k, X in ctx.pert.items():
        P_adv[k] = {c: ap.apply_tensored(ap.exact_probs(ctx.folded[c], ctx.params, rr.with_theta(X, ctx.theta),
                                                        ctx.chain, model), A) for c in ap.FACTORS}
    return P, P_cal, P_adv


def check_ideal(ctx, P, P_adv):
    # check_ideal: [0c] Phase 1 validation AUC, [0d] exact clean score = NumPy ideal and
    # [0e] exact perturbed score = NumPy, all at lambda = 0
    auc0 = roc_auc_score(ctx.y_val, ap.score(ap.parity(P["val", 1], ap.N)))
    assert abs(auc0 - ctx.info["AUC"]) < ap.AUC_TOL, f"[0c] lam = 0: AUC {auc0} vs Phase 1 {ctx.info['AUC']}"
    d_clean = float(np.max(np.abs(ap.parity(P["eval", 1], ap.N) - ctx.z_ideal_ev)))
    assert d_clean <= EXACT_TOL, f"[0d] exact clean curve vs NumPy ideal: {d_clean:.2e}"
    d_adv = max(float(np.max(np.abs(ap.score(ap.parity(P_adv[k][1], ap.N)) - ctx.s_np(X)))) for k, X in ctx.pert.items())
    assert d_adv <= EXACT_TOL, f"[0e] perturbed score of Aer vs NumPy: {d_adv:.2e}"
    print(f"[0c] OK: validation AUC {auc0:.6f}; [0d] OK: exact clean curve = ideal (max {d_clean:.1e}); "
          f"[0e] OK: Aer = NumPy on the perturbed flows (max {d_adv:.1e})")
    return {"auc_val_lam0": auc0, "exact_curve_maxdiff": d_clean, "perturbed_maxdiff": d_adv}


def lambda_cell(ctx, lam, P, P_cal, P_adv, metrics=True):
    # lambda_cell: for one lambda, the exact and 5 shot seeds; per seed and QEM config the R
    # policy threshold, the clean metrics and (if metrics) the adversarial metrics per key.
    # Same generators as run_r_of_p.py. Returns the rows and the thresholds by (seed, config)
    lam_code = int(round(lam * 10))
    rows, thr_by = [], {}
    for seed in (None,) + ap.SEEDS:
        if seed is None:                                       # N = inf: unsampled distributions
            probs, cal, probs_adv = P, P_cal, P_adv
        else:
            probs = {(s, c): ap.sample(P[s, c], np.random.default_rng([seed, lam_code, ap.SET_CODE[s], c]))
                     for s in ("val", "eval") for c in ap.FACTORS}
            cal = [ap.sample(P_cal[k][None, :], np.random.default_rng([seed, lam_code, ap.SET_CODE["cal"], k]))[0]
                   for k in (0, 1)]
            probs_adv = {(v, e): {c: ap.sample(P_adv[v, e][c], np.random.default_rng(
                [seed, lam_code, rr.ADV_CODE, c, rr.VAR_CODE[v], ctx.eps_idx[e]])) for c in ap.FACTORS}
                for v, e in ctx.keys}
        mats = ap.readout_matrices(cal[0], cal[1], ap.N)
        z = {s: ap.z_by_config({c: probs[s, c] for c in ap.FACTORS}, mats) for s in ("val", "eval")}
        z_adv = {k: ap.z_by_config(probs_adv[k], mats) for k in ctx.keys}
        seed_id = -1 if seed is None else seed
        for cfg_key in CONFIGS:
            cfg, extrap = cfg_key
            thr = ap.choose_thresholds(ctx.y_val, ap.score(z["val"][cfg_key]))["thr_cov"]   # R policy
            thr_by[seed_id, cfg, extrap] = thr
            clean = ap.evaluate(ctx.y_val, z["val"][cfg_key], ctx.y_ev, z["eval"][cfg_key], ctx.z_ideal_ev, ctx.thr_f)
            s_ev = ap.score(z["eval"][cfg_key])
            for v, e in ctx.keys:
                row = {"lam": lam, "N": "exact" if seed is None else ap.SHOTS, "seed": seed_id,
                       "config": cfg, "extrap": extrap, "variant": v, "eps": e, "thr_cov_R": thr,
                       **{f"clean_{k}": clean[k] for k in rr.REPRO_COLS}}
                if metrics:
                    row.update(rr.adv_metrics(s_ev[ctx.atk], ap.score(z_adv[v, e][cfg_key]),
                                              s_ev[~ctx.atk], thr, ctx.fam_atk))
                rows.append(row)
    return rows, thr_by


def check_brisbane_lam0(rows):
    # check_brisbane_lam0: [0d] the lambda = 0 rows against the lambda = 0 rows of FakeBrisbane.
    # Exact: thresholds and clean metrics must match (<= 1e-9, stops otherwise). Shots: every
    # difference > 1e-12 is listed and returned, never adjusted. ASR is compared as a report.
    a_ref = pd.read_csv(A_OF_P_CSV).query("lam == 0").set_index(["seed", "config", "extrap"])
    r_ref = pd.read_csv(rr.OUT_CSV).query("lam == 0")
    r_ref = r_ref.assign(eps=r_ref["eps"].round(6)).set_index(["seed", "config", "extrap", "variant", "eps"])
    diffs, max_exact = [], 0.0
    for r in rows:
        k = (r["seed"], r["config"], r["extrap"])
        kr = k + (r["variant"], round(r["eps"], 6))
        pairs = [("thr_cov_R", r["thr_cov_R"], r_ref.loc[kr, "thr_cov_R"])]
        pairs += [(f"clean_{c}", r[f"clean_{c}"], a_ref.loc[k, c]) for c in rr.REPRO_COLS]
        if "ASR" in r:
            pairs.append(("ASR", r["ASR"], r_ref.loc[kr, "ASR"]))
        for name, got, ref in pairs:
            d = abs(float(got) - float(ref))
            if r["seed"] == -1 and name != "ASR":
                max_exact = max(max_exact, d)
                assert d <= EXACT_TOL, f"[0d] exact {name} {kr}: {got} vs Brisbane {ref}"
            elif d > SAME_TOL:
                diffs.append({"key": [str(x) for x in kr], "col": name, "cairo": float(got),
                              "brisbane": float(ref), "absdiff": d})
    print(f"[0d] exact: thresholds and clean metrics = Brisbane lambda = 0 (max {max_exact:.1e}); "
          f"shots/ASR: {'identical' if not diffs else f'{len(diffs)} DIFFERENCES (reported, not adjusted)'}")
    for d in diffs[:20]:
        print(f"     DIFFERS {d['key']} {d['col']}: Cairo {d['cairo']} vs Brisbane {d['brisbane']} ({d['absdiff']:.1e})")
    return {"exact_maxdiff": max_exact, "n_differences": len(diffs), "differences": diffs}


def criterion4(ex, eps_free):
    # criterion4: every cell (lambda in CRIT4_LAMS, eps in eps_free) of the exact free-attack ASR,
    # with (a) |none - readout| > 0.05 and (b) |readout - readout at lambda = 0, same eps| <= 0.05;
    # at lambda = 0 the calibration matrices are the identity, so none = readout there
    cells = []
    for e in eps_free:
        f = ex[(ex["variant"] == "free") & np.isclose(ex["eps"], e)]
        no = f[f["config"] == "none"].set_index("lam")["ASR"]
        ro = f[f["config"] == "readout"].set_index("lam")["ASR"]
        for lam in CRIT4_LAMS:
            a, b = float(no[lam] - ro[lam]), float(ro[lam] - ro[0.0])
            cells.append({"lam": lam, "eps": e, "ASR_none": float(no[lam]), "ASR_readout": float(ro[lam]),
                          "ASR_lam0": float(ro[0.0]), "none_minus_readout": a, "readout_minus_lam0": b,
                          "a_ok": abs(a) > CRIT4_DELTA, "b_ok": abs(b) <= CRIT4_DELTA,
                          "ok": abs(a) > CRIT4_DELTA and abs(b) <= CRIT4_DELTA})
    return cells


def criteria(df, eps_free):
    # criteria: the four replication criteria of the docstring, as a dict of values and SÍ / NO
    eps_hi = eps_free[-1]
    ex = df[df["seed"] == -1]
    sh = df[df["seed"] >= 0]
    sel = lambda d, cfg, v, e: d[(d["config"] == cfg) & (d["variant"] == v) & np.isclose(d["eps"], e)]
    ro = sel(ex, "readout", "free", eps_hi).set_index("lam")["ASR"]
    c1 = float(ro.max() - ro.min())
    idx = ["lam", "seed", "config", "extrap"]
    floor = sh[sh["variant"] == "none"].set_index(idx)["ASR"]
    asr_b = sh[sh["variant"] == "B"].set_index(idx)["ASR"]
    excess = (asr_b - floor).groupby(level=["lam", "config", "extrap"]).mean()
    f0 = sh[(sh["lam"] == 0) & (sh["variant"] == "none")].groupby(["config", "extrap"])["ASR"].mean()
    cells4 = criterion4(ex, eps_free)
    return {"1_exact_free_range": c1, "1_ok": bool(c1 <= CRIT1_RANGE),
            "2_max_B_excess": float(excess.max()), "2_ok": bool(excess.max() <= CRIT2_EXCESS),
            "3_floor_readout": float(f0[("readout", "-")]), "3_floor_both_rich": float(f0[("both", "richardson")]),
            "3_ok": bool(f0[("both", "richardson")] > f0[("readout", "-")]),
            "4_cells": cells4, "4_n_cells_met": sum(c["ok"] for c in cells4),
            "4_ok": any(c["ok"] for c in cells4)}


def summary(df, crit):
    # summary: per QEM config, mean over seeds of clean AUC, coverage FPR, ASR per key, floor and
    # excess over the floor; exact ASR with readout mitigation; replication criteria
    pd.set_option("display.width", 200)
    sh = df[df["seed"] >= 0].assign(col=lambda d: d["variant"] + "@" + d["eps"].round(3).astype(str))
    for cfg, extrap in CONFIGS:
        t = sh[(sh["config"] == cfg) & (sh["extrap"] == extrap)]
        tab = t.pivot_table(index="lam", columns="col", values="ASR", aggfunc="mean")
        for c in [c for c in tab.columns if not c.startswith("none")]:
            tab[f"exc_{c}"] = tab[c] - tab["none@0.0"]
        tab["AUC"] = t.groupby("lam")["clean_AUC"].mean()
        tab["FPR_cov"] = t.groupby("lam")["clean_FPR_cov_R"].mean()
        print(f"\nCairo, {cfg}/{extrap}: ASR (mean of {len(ap.SEEDS)} seeds), floor = none@0.0, "
              f"excess over the floor, clean AUC and coverage FPR")
        print(tab.round(3).to_string())
    for cfg in ("none", "readout"):
        e = df[(df["seed"] == -1) & (df["config"] == cfg) & (df["variant"] != "none")]
        print(f"\nExact ASR, {cfg}:")
        print(e.pivot_table(index="lam", columns=["variant", "eps"], values="ASR").round(3).to_string())
    print("\nReplication criteria:")
    for k in ("1", "2", "3", "4"):
        vals = {kk: v for kk, v in crit.items() if kk.startswith(k + "_") and not kk.endswith("_ok") and kk != "4_cells"}
        print(f"  ({k}) {'SÍ' if crit[k + '_ok'] else 'NO'}  " + ", ".join(f"{kk[2:]} = {v:.4f}" for kk, v in vals.items()))
    print("  (4) cells (exact ASR, free attack):")
    print(pd.DataFrame(crit["4_cells"]).round(4).to_string(index=False))


def main():
    # main: mode selection, pre-checks, lambda sweep, criteria and outputs (full run: clean tree only)
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a]-[0e] with lambda = 0; writes nothing")
    parser.add_argument("--time-lam", type=float, default=None, help="time one lambda cell; writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    full = not args.checks_only and args.time_lam is None
    if dirty and full:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()

    ctx = setup()
    t_setup = time.time() - t0
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; chain {ctx.chain}, 2-qubit gates {ctx.links}; "
          f"evaluation {len(ctx.y_ev)} rows, {ctx.atk.sum()} attacks; perturbations = R(p) (SHA-256)")

    if args.time_lam is not None:                              # timing: one cell, no metric printed
        t1 = time.time()
        P, P_cal, P_adv = exact_distributions(ctx, args.time_lam)
        t2 = time.time()
        lambda_cell(ctx, args.time_lam, P, P_cal, P_adv)
        t3 = time.time()
        print(f"timing: setup {t_setup:.0f} s; lambda = {args.time_lam:g}: exact distributions {t2 - t1:.0f} s, "
              f"seeds and metrics {t3 - t2:.0f} s, cell {t3 - t1:.0f} s")
        return

    t_pre = time.time()
    pre = ap.precheck(ctx.b, ctx.chain, ctx.tqc, ctx.params, ctx.values["val"])
    print(f"[0b] OK: Aer vs multinomial ({time.time() - t_pre:.0f} s)")

    rows, checks = [], {}
    for lam in (LAMBDAS[:1] if args.checks_only else LAMBDAS):
        t_lam = time.time()
        P, P_cal, P_adv = exact_distributions(ctx, lam)
        if lam == 0.0:
            checks["ideal"] = check_ideal(ctx, P, P_adv)
        cell, _ = lambda_cell(ctx, lam, P, P_cal, P_adv, metrics=full)
        if lam == 0.0:
            checks["brisbane_lam0"] = check_brisbane_lam0(cell)
        rows += cell
        print(f"    lam = {lam:<4} done ({time.time() - t_lam:.0f} s)")
    if args.checks_only:
        print("Checks finished; no attack metric was computed and nothing was written.")
        return

    df = pd.DataFrame(rows)
    crit = criteria(df, ctx.eps_free)
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    meta = {"commit": commit, "backend": ctx.b.name, "calibration_date": str(ctx.b.properties().last_update_date),
            "chain": list(ctx.chain), "two_qubit_gates": ctx.links, "val_csv_sha256": ctx.val_sha,
            "lambdas": list(LAMBDAS), "configs": [list(c) for c in CONFIGS], "factors": list(ap.FACTORS),
            "eps_free": ctx.eps_free, "eps_B": ctx.eps_b, "shots": ap.SHOTS, "seeds": list(ap.SEEDS),
            "n_eval": int(len(ctx.y_ev)), "n_attacks": int(ctx.atk.sum()), "perturbation_sha256": ctx.fps,
            "precheck": pre, "checks": checks, "criteria": crit, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in VERSIONS}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)
    summary(df, crit)
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
