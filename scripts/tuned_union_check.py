"""Post hoc union lower bound of attack B for the tuned RF and GBDT (descriptive, no rule).

scripts/tuned_classical_control.py (8071aea, results 4a7daf1) found, with the 21 x 21 exhaustive
search of the box of B, a lower ASR for the tuned RF at eps = 1 (0.109) than at eps = 0.0844
(0.117), although the box of eps = 1 contains the box of eps = 0.0844: the 21 x 21 grids are not
nested across eps, so a coarse grid can miss narrow evasion regions of a deep tree model. This
script recomputes, for the tuned RF and GBDT, the "union of searches" lower bound of
scripts/rf_feasible_breakdown.py: 21 x 21 grid, 41 x 41 grid and 1D scans of 401 points in sbytes
only and in tcprtt only, OR-accumulated per flow over the nested boxes of the eps grid up to
eps = 1. It reuses rf_union_cum of scripts/effective_sample_size.py (built on
rf_feasible_breakdown.scan_1d and classical_control.exhaustive_min) unchanged. Post hoc and
descriptive: no decision rule; it does not change the verdicts of tuned_classical_control.py.

Protocol (fixed before running):
  - Models: the tuned RF and GBDT, rebuilt from the best configurations stored in
    results/tuned_classical_control_run.json (same base estimators, seed 42, refit on the same
    2,000 training rows); coverage threshold (TPR >= 0.95) chosen on the validation subsample.
  - Evaluation set, population own (attacks detected unperturbed), attack B, eps = 1.
  - Report per model: n, ASR of the 21 x 21 search at eps = 1 (stored value), ASR of the union
    lower bound accumulated over the eps grid, the flows evaded by the union and not by the
    21 x 21 search at eps = 1, Wilson 95 % intervals over rows, and the rate over distinct
    4-angle vectors with its Wilson interval (distinct_rate of effective_sample_size.py).

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree (outside models/ and results/)
  [0b] the default RF (classical_control.py) reproduces its stored AUC and thr_cov, n = 2285 and
       the stored union lower bound at eps = 1 of results/rf_feasible_breakdown.csv
       (ASRcum_B_union = 0.5715536105032822; |difference| <= 1e-12)
  [0c] the rebuilt tuned RF and GBDT reproduce results/tuned_classical_control.csv: validation
       AUC and coverage threshold (<= 1e-12), n_detected, and the 21 x 21 ASR of B at eps = 1
       (same evaded count)

Mode that writes nothing, computes no new metric and may run with a dirty tree:
  --checks-only  [0a], [0b] and [0c]

Outputs: results/tuned_union_check.csv (one row per model), results/tuned_union_check_run.json,
         results/tuned_union_check_log.txt (console output, written with tee).
"""

import argparse
import json
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.base import clone

from scripts import classical_control as cc
from scripts import classical_control_matched_fpr as mf
from scripts import effective_sample_size as ess
from scripts import eps_diagnostic as diag
from scripts import rf_feasible_breakdown as rfb
from scripts import run_a_of_p as ap
from scripts import tuned_classical_control as tcc
from scripts.run_vqc_val import INPUT_JSON, evaluate, git_state, load_subset
from src.classical_baseline import build_models

EPS = 1.0
MODELS = ("rf", "gbdt")
STORED_DEFAULT_UNION = 0.5715536105032822      # results/rf_feasible_breakdown.csv, eps = 1
REPRO_TOL = 1e-12
OUT_CSV = "results/tuned_union_check.csv"
OUT_JSON = "results/tuned_union_check_run.json"


def own_population(clf, X_va, y_va, X_ev, y_ev):
    # own_population: validation AUC and coverage threshold of a fitted model, its score function
    # and the evaluation attacks it detects unperturbed
    val = evaluate(y_va, clf.predict_proba(X_va)[:, 1])
    score = lambda Z, c=clf: c.predict_proba(Z)[:, 1]
    thr = float(val["thr_cov"])
    return val, score, thr, X_ev[(y_ev == 1) & (score(X_ev) >= thr)]


def main():
    # main: mode selection, checks [0a]-[0c], union lower bound of the tuned models, outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a]-[0c] only; no new metric, writes nothing")
    args = parser.parse_args()
    t0 = time.time()
    commit, dirty = git_state()
    if dirty and not args.checks_only:
        raise SystemExit("[0a] git tree has changes: commit the script before running it")
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}")

    spec = json.load(open(INPUT_JSON))
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    X_ev, y_ev, _ = ap.load_eval_set()
    grid = [e for e in json.load(open(diag.OUT_JSON))["grid"] if e > 0]
    assert grid[-1] == EPS, f"the largest eps of the grid is {grid[-1]}, not {EPS}"
    generic = ess.find_generic(X_ev, y_ev)

    # [0b] default RF: stored AUC, thr_cov, n and union lower bound at eps = 1
    t1 = time.time()
    rf0 = build_models(cc.SEED)["rf"].fit(X_tr, y_tr)
    val0, score0, thr0, X0 = own_population(rf0, X_va, y_va, X_ev, y_ev)
    ref = pd.read_csv(cc.BASE_CSV).query("seed == @cc.SEED").set_index("model")
    for k in ("AUC", "thr_cov"):
        assert abs(val0[k] - ref.loc["rf", k]) <= cc.TOL_REPRO, f"[0b] default RF: {k} does not reproduce"
    stored = pd.read_csv(rfb.OUT_CSV, float_precision="round_trip").set_index("eps").loc[EPS]
    assert len(X0) == int(stored["n"]) == 2285, f"[0b] default RF: {len(X0)} detected"
    assert float(stored["ASRcum_B_union"]) == STORED_DEFAULT_UNION, "[0b] stored union value differs from the protocol"
    u0 = ess.rf_union_cum(X0, score0, thr0, grid)
    assert abs(u0.mean() - STORED_DEFAULT_UNION) <= REPRO_TOL, f"[0b] default RF union {u0.mean()} vs stored"
    print(f"[0b] OK default RF: AUC {val0['AUC']:.4f}, n {len(X0)}, union lower bound at eps = {EPS} "
          f"{u0.mean():.4f} = {rfb.OUT_CSV} ({time.time() - t1:.0f} s)")

    # [0c] tuned RF and GBDT rebuilt from the stored best configurations
    t1 = time.time()
    best = json.load(open(tcc.OUT_JSON))["best"]
    tref = pd.read_csv(tcc.OUT_CSV, float_precision="round_trip")
    tref = tref[(tref["policy"] == "coverage") & (tref["eps"] == EPS) & (tref["method"] == "exhaustive")].set_index("model")
    pops = {}
    for m in MODELS:
        clf = clone(tcc.base_estimator(m)).set_params(**best[m]["params"]).fit(X_tr, y_tr)
        val, score, thr, Xm = own_population(clf, X_va, y_va, X_ev, y_ev)
        r = tref.loc[m]
        assert abs(val["AUC"] - r["val_AUC"]) <= REPRO_TOL and abs(thr - r["thr"]) <= REPRO_TOL, \
            f"[0c] {m}: AUC {val['AUC']} / thr {thr} vs stored {r['val_AUC']} / {r['thr']}"
        assert len(Xm) == int(r["n_detected"]), f"[0c] {m}: {len(Xm)} detected vs stored {r['n_detected']}"
        g21 = cc.exhaustive_min(Xm, score, EPS, "B", g=21) < thr
        assert int(g21.sum()) == int(r["ASR_k"]), f"[0c] {m}: 21 x 21 evaded {g21.sum()} vs stored {r['ASR_k']}"
        pops[m] = {"params": best[m]["params"], "AUC": float(val["AUC"]), "thr": thr, "score": score, "X0": Xm, "g21": g21}
    print(f"[0c] OK tuned models rebuilt from {tcc.OUT_JSON} reproduce {tcc.OUT_CSV} ({time.time() - t1:.0f} s): "
          + "; ".join(f"{m} {p['params']}, AUC {p['AUC']:.4f}, n {len(p['X0'])}, 21 x 21 ASR {p['g21'].mean():.4f}"
                      for m, p in pops.items()))
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no new metric was computed and nothing was written.")
        return

    # Union lower bound of the tuned models
    rows, times, per_flow = [], {}, {}
    for m, p in pops.items():
        t1 = time.time()
        union = ess.rf_union_cum(p["X0"], p["score"], p["thr"], grid)
        times[m] = round(time.time() - t1, 1)
        g21 = p["g21"]
        rows.append({"model": m, "eps": EPS, "thr": p["thr"], "val_AUC": p["AUC"],
                     **mf.rate_row("ASR_G21", int(g21.sum()), len(g21)),
                     **mf.rate_row("ASR_union", int(union.sum()), len(union)),
                     "n_union_only": int(np.sum(union & ~g21)), "n_G21_only": int(np.sum(g21 & ~union)),
                     **ess.distinct_rate(p["X0"], union, generic)})
        per_flow[m] = {"G21_evaded": "".join("1" if v else "0" for v in g21),
                       "union_evaded": "".join("1" if v else "0" for v in union)}
        print(f"    {m}: union done ({times[m]:.0f} s)")
    df = pd.DataFrame(rows)
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    run = {"commit": commit, "dirty": dirty, "post_hoc": True, "rule": None, "eps": EPS, "eps_grid": grid,
           "searches": {"G21": 21, "G41": rfb.G2, "scan_1d_points": rfb.G1, "accumulated_over": "nested boxes of the eps grid"},
           "tuned_from": {"file": tcc.OUT_JSON, "params": {m: p["params"] for m, p in pops.items()}},
           "checks": {"0b_default_rf_union": float(u0.mean()), "0c": {m: {"AUC": p["AUC"], "thr": p["thr"], "n": len(p["X0"]),
                                                                         "ASR_G21": float(p["g21"].mean())} for m, p in pops.items()}},
           "results": df.to_dict(orient="records"), "per_flow": per_flow, "union_seconds": times,
           "elapsed_s": round(time.time() - t0, 1), "versions": {p: version(p) for p in ("numpy", "scikit-learn", "pandas")}}
    json.dump(run, open(OUT_JSON, "w"), indent=2, default=lambda o: None if o is None else str(o))

    pd.set_option("display.width", 250)
    cols = ["model", "ASR_G21_n", "ASR_G21_k", "ASR_G21", "ASR_union_k", "ASR_union", "ASR_union_lo", "ASR_union_hi",
            "n_union_only", "n_G21_only", "n_groups", "k_groups", "rate_groups", "wilson_lo_groups", "wilson_hi_groups",
            "mixed_outcome_groups", "generic_group"]
    print(f"\nTuned models, attack B, evaluation set, own, coverage threshold, eps = {EPS} (union accumulated over {grid}):")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {run['elapsed_s']} s")


if __name__ == "__main__":
    main()
