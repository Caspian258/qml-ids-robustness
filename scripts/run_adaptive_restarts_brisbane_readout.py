"""Stronger adaptive attack in one more cell: FakeBrisbane, lambda = 16, readout mitigation.

scripts/run_adaptive_restarts.py (commit c48f18c, results 0dfe45e) ran the stronger attack
(5 starts x 50 steps) in FakeCairoV2 lambda = 0 none, FakeCairoV2 lambda = 16 readout and
FakeBrisbane lambda = 16 none, but not in FakeBrisbane lambda = 16 readout, the cell where readout
mitigation recovers clean AUC. This script adds that cell. It imports the existing pipeline
unchanged (scripts/run_adaptive_restarts.py, scripts/run_adaptive_attack.py and, through them,
src/ and the earlier run scripts) and modifies none of it.

Protocol, fixed and versioned before any result is seen:
  - Cell: FakeBrisbane, lambda = 16, readout mitigation with the exact calibration matrices of the
    cell (build_cell of run_adaptive_attack), policy R threshold of the existing exact row of
    results/r_of_p_seeds.csv (not re-chosen). Exact expectation values only (N = inf, no shots).
  - eps = 0.372 (the eps grid value), free variant.
  - Flows: the same 300 attacks of run_adaptive_attack (detected in every one of its 7 cells,
    stratified by attack_cat, np.random.default_rng(42); 258 distinct input vectors). They are
    redrawn here with the same functions and must equal the stored positions (check [0a]).
  - Attacks, on those 300 flows:
      (a) transfer: the stored ideal (noiseless) PGD perturbation, evaluated in this cell
      (b) adaptive, 1 start x 20 steps (attack_cell of run_adaptive_attack)
      (c) adaptive strong, 5 starts x 50 steps (strong_attack of run_adaptive_restarts): the
          original flow plus the same 4 random starts (np.random.default_rng(42), checked
          against the stored SHA-256), step 2.5 * eps / 50; a flow is evaded if any start evades.
    (a) and (b) were already computed in this cell by run_adaptive_attack (d1c8565); here they
    are recomputed and must match the stored per-flow outcomes and fingerprints (check [0b]).
  - Decision rule, fixed now. Let
        D = ASR_strong(FakeBrisbane, lambda = 16, readout) - ASR_strong(FakeBrisbane, lambda = 16, none),
    both on the same 300 flows, eps = 0.372, 5 starts x 50 steps.
        D >  0.05 -> "small trade-off in this cell" (readout mitigation recovers clean AUC and the
                     strong attacker gains more than 0.05)
        D <= 0.05 -> "no trade-off above the tolerance"
    The tolerance 0.05 is that of criterion (4) of the FakeCairoV2 run (CRIT4_DELTA of
    run_cairo_sensitivity.py). With 300 flows it is whole flows: D > 0.05 means the readout cell
    has more than 15 flows evaded beyond the no-QEM cell. ASR_strong(none) is the value stored
    by run_adaptive_restarts (0.570), recomputed here in check [0e].

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree; evaluation set, chains and ideal perturbation fingerprints (setup of
       run_cairo_sensitivity.py); val.csv SHA-256 and ideal fingerprints equal to those of
       results/adaptive_attack_run.json and results/adaptive_restarts_run.json; structure
       condition of the parameter shift; each of the 7 cells of run_adaptive_attack reproduces
       its existing exact row (check_cell); the redrawn 300 flow positions equal the stored ones
       in both JSONs, with 258 distinct inputs; thresholds equal to the stored ones; the 300
       flows are detected in the readout cell; random starts equal to the stored SHA-256
  [0b] (a) and (b) in the readout cell equal the stored outcomes of run_adaptive_attack on every
       flow; (b) also has the same perturbation fingerprint
  [0e] FakeBrisbane lambda = 16 none, strong attack recomputed with the same starts and seed:
       same SHA-256 of the 1500 final points, same outcome of every start and flow, and
       ASR_strong equal to the stored 0.570 (171 / 300). It cannot be checked without the full
       5 x 50 run in that cell: the stored fingerprint covers all final points together, so a
       subset cannot be compared to it; the whole cell is recomputed (about as long as (c)).
  [0c] after (c): ASR_strong >= ASR of (b) in the readout cell (as in run_adaptive_restarts; if
       it fails, both values are printed and nothing is written)

Mode that writes nothing to results/, prints no new attack metric and may run with a dirty tree:
  --checks-only  [0a] and [0b] (not [0e], which costs a full strong run)

Outputs: results/adaptive_brisbane_readout.csv (one row per attack and cell),
         results/adaptive_brisbane_readout_run.json (commit, seeds, flow positions, checks,
         per-flow outcomes, fingerprints, rule, phase times, versions).
"""

import argparse
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts import run_adaptive_attack as aa
from scripts import run_adaptive_restarts as rs
from scripts import run_a_of_p as ap
from scripts import run_cairo_sensitivity as cs
from scripts import run_r_of_p as rr
from src import adversarial as adv

SEED = 42
CELL = ("FakeBrisbane", 16.0, "readout")
NO_QEM = ("FakeBrisbane", 16.0, "none")
EPS_TARGET = 0.372
N_DISTINCT = 258                               # distinct inputs among the 300 flows (stored)
STORED_N_STRONG_NO_QEM = 171                   # 0.570 * 300, results/adaptive_restarts.csv
TOL = cs.CRIT4_DELTA                           # 0.05, criterion (4) of the FakeCairoV2 run
WEAK_JSON = aa.OUT_JSON                        # results/adaptive_attack_run.json (d1c8565)
STRONG_JSON = rs.OUT_JSON                      # results/adaptive_restarts_run.json (0dfe45e)
OUT_CSV = "results/adaptive_brisbane_readout.csv"
OUT_JSON = "results/adaptive_brisbane_readout_run.json"


def decide(n_ro, n_none, n):
    # decide: the decision rule on whole flows. D = (n_ro - n_none) / n; D > TOL (more than
    # TOL * n flows) is a small trade-off in this cell, otherwise no trade-off above the tolerance
    diff = n_ro - n_none
    label = "small trade-off in this cell" if diff > TOL * n + 1e-9 else "no trade-off above the tolerance"
    return diff / n, label


def row(key, attack, starts, steps, thr, evaded, auc):
    # row: one output row (cell, attack) with the number of evaded flows, the ASR and clean AUC
    return {"backend": key[0], "lam": key[1], "config": key[2], "eps": None, "N": "exact",
            "attack": attack, "starts": starts, "steps": steps, "thr_cov_R": thr,
            "n_flows": len(evaded), "n_evaded": int(evaded.sum()), "ASR": float(evaded.mean()),
            "AUC_clean_exact": auc}


def main():
    # main: mode selection, checks [0a], [0b], [0e], attack (c), check [0c], rule and outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a] and [0b]; no new metric, writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()
    times = {}

    # [0a] data, model, fingerprints, backends, both previous runs
    ctx = cs.setup()
    backends = aa.build_backends(ctx)
    weak_prev, strong_prev = json.load(open(WEAK_JSON)), json.load(open(STRONG_JSON))
    for label, prev in (("run_adaptive_attack", weak_prev), ("run_adaptive_restarts", strong_prev)):
        assert prev["val_csv_sha256"] == ctx.val_sha, f"[0a] val.csv differs from the run of {label}"
        assert prev["ideal_perturbation_sha256"] == ctx.fps, f"[0a] ideal perturbations differ from {label}"
    eps = cs.tf.pick_eps(ctx.grid, (EPS_TARGET,))[0]
    assert eps == strong_prev["eps"], f"[0a] eps {eps} differs from run_adaptive_restarts {strong_prev['eps']}"

    # [0a] the 7 cells of run_adaptive_attack reproduce their exact rows; flows redrawn and compared
    refs = {name: aa.exact_rows(path) for name, path in aa.REF_CSV.items()}
    cells, thr, det, ev_tr_all = {}, {}, {}, {}
    for key in aa.CELLS:
        cells[key] = aa.build_cell(key, backends, ctx.theta)
        thr[key], det[key], ev_tr_all[key], _ = aa.check_cell(cells[key], ctx, refs[key[0]])
    pool = np.flatnonzero(np.all([det[key] for key in aa.CELLS], axis=0))
    sel, alloc = aa.select_flows(pool, ctx.fam_atk)
    assert sel.tolist() == weak_prev["flows"]["attack_index"], "[0a] flows differ from run_adaptive_attack"
    assert sel.tolist() == strong_prev["flows"]["attack_index"], "[0a] flows differ from run_adaptive_restarts"
    X0 = ctx.ang_ev[ctx.atk][sel]
    n = len(sel)
    n_unique = len(np.unique(X0, axis=0))
    assert n_unique == N_DISTINCT == weak_prev["flows"]["n_distinct_inputs"], f"[0a] {n_unique} distinct inputs"
    for key in (CELL, NO_QEM):
        name = cells[key].name
        assert thr[key] == weak_prev["thresholds"][name], f"[0a] {name}: threshold differs from run_adaptive_attack"
        assert np.all(aa.cell_score(cells[key], X0) >= thr[key]), f"[0a] {name}: a selected flow is not detected"
    assert thr[NO_QEM] == strong_prev["thresholds"][cells[NO_QEM].name], "[0a] no-QEM threshold differs"
    starts = rs.random_starts(X0, eps)
    assert rr.fingerprint(starts) == strong_prev["attack"]["random_starts_sha256"], "[0a] random starts differ"
    auc = {key: float(roc_auc_score(ctx.y_ev, aa.cell_score(cells[key], ctx.ang_ev))) for key in (CELL, NO_QEM)}
    times["0a"] = round(time.time() - t0, 1)
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; previous runs {weak_prev['commit']} and "
          f"{strong_prev['commit']}; 7 cells = existing exact rows; {len(pool)} attacks detected in every cell; "
          f"redrawn {n} flows = stored positions ({n_unique} distinct inputs); thresholds and random starts "
          f"= stored; eps = {eps} ({times['0a']:.0f} s)")

    # [0b] (a) transfer and (b) adaptive 20 steps in the readout cell, against run_adaptive_attack
    t1 = time.time()
    cell = cells[CELL]
    stored = weak_prev["per_flow"][f"{cell.name}@{eps}"]
    ev_a = ev_tr_all[CELL][eps][sel]
    assert np.array_equal(ev_a, rs.from_bits(stored["transfer_evaded"])), "[0b] (a) outcomes differ from stored"
    X_b, ev_b = aa.attack_cell(cell, X0, eps, thr[CELL])
    assert rr.fingerprint(X_b) == stored["adaptive_perturbation_sha256"], "[0b] (b) perturbation differs from stored"
    assert np.array_equal(ev_b, rs.from_bits(stored["adaptive_evaded"])), "[0b] (b) outcomes differ from stored"
    times["0b"] = round(time.time() - t1, 1)
    print(f"[0b] OK {cell.name}: (a) transfer and (b) 1 start x 20 steps = run_adaptive_attack "
          f"(outcome of every flow, fingerprint of (b); {times['0b']:.0f} s)")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no new attack metric was computed and nothing was written.")
        return

    # [0e] strong attack without QEM recomputed: same final points and outcomes as run_adaptive_restarts
    t1 = time.time()
    ev_none, fp_none = rs.strong_attack(cells[NO_QEM], X0, starts, eps, thr[NO_QEM])
    stored_none = strong_prev["per_flow"][cells[NO_QEM].name]
    n_none = int(ev_none.any(axis=0).sum())
    assert fp_none == stored_none["final_points_sha256"], "[0e] no-QEM final points differ from run_adaptive_restarts"
    assert [rs.bits(v) for v in ev_none] == stored_none["evaded_by_start"], "[0e] no-QEM outcomes differ"
    assert n_none == STORED_N_STRONG_NO_QEM, f"[0e] no-QEM strong ASR {n_none / n:.4f} differs from 0.570"
    times["0e"] = round(time.time() - t1, 1)
    print(f"[0e] OK {cells[NO_QEM].name}: 5 starts x 50 steps reproduces run_adaptive_restarts "
          f"(final points SHA-256, every start and flow; ASR_strong = {n_none / n:.4f}; {times['0e']:.0f} s)")

    # (c) strong attack in the readout cell
    t1 = time.time()
    ev_c, fp_c = rs.strong_attack(cell, X0, starts, eps, thr[CELL])
    any_c = ev_c.any(axis=0)
    times["c"] = round(time.time() - t1, 1)
    print(f"    {cell.name:<28} strong attack done ({times['c']:.0f} s)")

    # [0c] strong >= weak in the readout cell
    if any_c.sum() < ev_b.sum():
        sys.exit(f"[0c] FAILED {cell.name}: strong ASR {any_c.mean():.4f} < 20-step ASR {ev_b.mean():.4f}; "
                 f"nothing was written.")
    print("[0c] OK strong ASR >= 20-step adaptive ASR in the readout cell")

    # Rule and outputs
    D, verdict = decide(int(any_c.sum()), n_none, n)
    rows = [row(CELL, "transfer", 1, adv.K, thr[CELL], ev_a, auc[CELL]),
            row(CELL, "adaptive", 1, adv.K, thr[CELL], ev_b, auc[CELL]),
            row(CELL, "adaptive_strong", 1 + rs.N_RANDOM, rs.STEPS, thr[CELL], any_c, auc[CELL]),
            row(NO_QEM, "adaptive_strong", 1 + rs.N_RANDOM, rs.STEPS, thr[NO_QEM], ev_none.any(axis=0), auc[NO_QEM])]
    df = pd.DataFrame(rows).assign(eps=eps, D_strong_readout_minus_none=D, verdict=verdict, commit=commit)
    df.to_csv(OUT_CSV, index=False)
    eval_index = np.flatnonzero(ctx.atk)[sel]
    meta = {"commit": commit, "dirty": dirty, "previous_runs": {"adaptive_attack": weak_prev["commit"],
                                                                "adaptive_restarts": strong_prev["commit"]},
            "val_csv_sha256": ctx.val_sha, "ideal_perturbation_sha256": ctx.fps,
            "cell": list(CELL), "no_qem_cell": list(NO_QEM), "eps": eps, "N": "exact",
            "seeds": {"flow_selection": SEED, "random_starts": rs.SEED, "transpiler": 42},
            "attack": {"weak": {"starts": 1, "steps": adv.K}, "strong": {"starts": 1 + rs.N_RANDOM,
                       "random_starts": rs.N_RANDOM, "steps": rs.STEPS, "step_size": 2.5 * eps / rs.STEPS,
                       "random_starts_sha256": rr.fingerprint(starts)}},
            "thresholds": {cells[k].name: thr[k] for k in (CELL, NO_QEM)},
            "auc_clean_exact": {cells[k].name: auc[k] for k in (CELL, NO_QEM)},
            "flows": {"n": n, "pool_detected_in_every_cell": int(len(pool)), "allocation": alloc,
                      "n_distinct_inputs": int(n_unique), "attack_index": sel.tolist(),
                      "eval_index": eval_index.tolist()},
            "checks": {"0a": "7 cells = exact rows; flows, thresholds, random starts = stored",
                       "0b": "(a) outcomes and (b) fingerprint and outcomes = run_adaptive_attack",
                       "0e": "no-QEM strong attack: final points SHA-256 and outcomes = run_adaptive_restarts",
                       "0c": {"n_strong": int(any_c.sum()), "n_weak": int(ev_b.sum())}},
            "rule": {"D": D, "tolerance": TOL, "verdict": verdict, "n_strong_readout": int(any_c.sum()),
                     "n_strong_none": n_none},
            "per_flow": {"transfer_evaded": rs.bits(ev_a), "adaptive_evaded": rs.bits(ev_b),
                         "adaptive_perturbation_sha256": rr.fingerprint(X_b),
                         "strong_evaded": rs.bits(any_c), "strong_evaded_by_start": [rs.bits(v) for v in ev_c],
                         "strong_final_points_sha256": fp_c},
            "phase_seconds": times, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in cs.VERSIONS}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    pd.set_option("display.width", 220)
    cols = ["backend", "lam", "config", "attack", "starts", "steps", "n_evaded", "ASR", "AUC_clean_exact"]
    print(f"\nExact ASR at eps = {eps} on the same {n} flows:")
    print(df[cols].round(4).to_string(index=False))
    print(f"\nD = ASR_strong(readout) - ASR_strong(none) = {any_c.mean():.4f} - {n_none / n:.4f} = {D:.4f} "
          f"(tolerance {TOL}) -> {verdict}")
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
