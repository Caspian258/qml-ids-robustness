"""Strong adaptive attack evaluated with shots (4,096 shots, seeds 42-46).

scripts/run_adaptive_restarts.py and scripts/run_adaptive_restarts_brisbane_readout.py ran the
strong adaptive attack (5 starts x 50 steps, eps = 0.372) on 300 flows with exact expectation
values only, and stored per-flow outcomes and SHA-256 fingerprints, not the perturbations. The
paper reads the drop of the ASR with shots as random decisions, not robustness, using the
TRANSFER perturbations. This script recomputes the strong attack in four cells, stores the
perturbations, and evaluates transfer and adaptive perturbations with exactly the shot
machinery of run_r_of_p.py / run_cairo_sensitivity.py. It imports the existing pipeline
unchanged (scripts/run_adaptive_restarts.py, scripts/run_adaptive_attack.py and, through them,
src/ and the earlier run scripts) and modifies none of it.

Protocol, fixed and versioned before any result is seen:
  - Cells (backend, lambda, QEM): FakeCairoV2 0 none (ideal reference), FakeCairoV2 16 readout,
    FakeBrisbane 16 none, FakeBrisbane 16 readout. eps = 0.372, free variant.
  - Flows: the same 300 attacks of run_adaptive_attack, redrawn and checked against the stored
    positions.
  - Strong attack, recomputed in each cell exactly as stored: original flow plus the same 4
    random starts (np.random.default_rng(42)), 50 sign steps of 2.5 * eps / 50, exact adaptive
    gradient of the cell (rs.pgd_from, same batch layout as rs.strong_attack). The 5 final
    points of every flow are stored in results/adaptive_shots_perturbations.npz.
  - Adaptive perturbation of a flow, fixed now: among its 5 final points, the one with the
    lowest exact score in that cell (first one on ties). It evades in exact values iff any start
    evades, so the exact strong ASR is unchanged.
  - Shots: 4,096 shots, seeds 42-46, generators of run_r_of_p.py / lambda_cell of
    run_cairo_sensitivity.py, fold factor c = 1 (the circuit fold_global(tqc, 1) used there):
        validation  [seed, lam_code, SET_CODE["val"], 1]     (only for check [0c])
        evaluation  [seed, lam_code, SET_CODE["eval"], 1]    clean detection
        calibration [seed, lam_code, SET_CODE["cal"], k]     readout matrices recalibrated per seed
        floor       [seed, lam_code, ADV_CODE, 1, VAR_CODE["none"], eps_idx[0]]   eps = 0, new samples
        transfer    [seed, lam_code, ADV_CODE, 1, VAR_CODE["free"], eps_idx[eps]]
        adaptive    [seed, lam_code, ADV_CODE, 1, ADAPT_CODE = 3, eps_idx[eps]]    new, independent
    with lam_code = round(10 lambda). Floor and transfer samples are drawn over all attacks of the
    evaluation set (as stored) and restricted to the 300 flows; the adaptive samples are drawn
    over the 300 flows. Threshold: thr_cov_R of the stored shot row of that cell and seed
    (r_of_p_seeds.csv for FakeBrisbane, cairo_sensitivity_seeds.csv for FakeCairoV2); not re-chosen.
  - Metrics per cell and seed, on the 300 flows (same definitions as the paper): det = clean shot
    score >= thr; ASR = fraction of det flows whose attacked shot score is < thr, for the floor,
    the transfer and the adaptive perturbation; excess = ASR - floor; TPR_clean = mean(det);
    TPR_clean - TPR_attack with TPR_attack = fraction of the 300 attacked flows with score >= thr.
    Then mean and s.d. (ddof = 1) over the 5 seeds, and the number of detected flows.
  - Rules, fixed before running:
      (i) per lambda = 16 cell, with g = mean over seeds of (ASR_adaptive - ASR_transfer):
          g <= 0.05 -> "paper reading holds (shot drop is random decisions)";
          g >  0.05 -> "shot drop is partly a transfer gap".
      (ii) D_shots = mean over seeds of ASR_adaptive(FakeBrisbane 16 readout) - ASR_adaptive(FakeBrisbane
          16 none): D_shots > 0.05 -> "small trade-off also with shots"; otherwise "trade-off only
          with exact values".
      Descriptive only: ASR of FakeCairoV2 lambda = 0 minus that of each lambda = 16 cell (transfer
      and adaptive, mean over seeds).

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree (full run); setup() of run_cairo_sensitivity.py; val.csv SHA-256 and ideal
       fingerprints equal to both stored runs; the 7 cells of run_adaptive_attack reproduce their
       exact rows; redrawn flows equal the stored positions (258 distinct inputs); exact
       thresholds equal the stored ones; the 300 flows are detected in each cell; random starts
       equal the stored SHA-256; one stored shot row per cell and seed
  [0c] in each cell and seed: the shot threshold recomputed from the validation samples, and the
       transfer ASR, n_det and TPR_adv of free@eps and the floor ASR on all detected attacks of
       the evaluation set, equal the stored shot row (<= 1e-12)
  [0b] full run only, first: the recomputed strong attack reproduces the stored SHA-256 of the
       final points and the outcome of every start and flow (181, 146, 171, 190 / 300 evaded)

Mode that writes nothing, computes no new metric and may run with a dirty tree:
  --checks-only  [0a] and [0c]

Outputs: results/adaptive_shots.csv (one row per cell and seed),
         results/adaptive_shots_run.json (commit, checks, per-flow results in bits, summaries, rules),
         results/adaptive_shots_perturbations.npz (per cell: final points (5, 300, 4), chosen
         points (300, 4), chosen start (300,)),
         results/adaptive_shots_log.txt (console output, written with tee).
"""

import argparse
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from scripts import run_adaptive_attack as aa
from scripts import run_adaptive_restarts as rs
from scripts import run_a_of_p as ap
from scripts import run_cairo_sensitivity as cs
from scripts import run_r_of_p as rr
from src.mitigation import mitigate_readout, parity

REFERENCE = ("FakeCairoV2", 0.0, "none")
CELLS = (REFERENCE, ("FakeCairoV2", 16.0, "readout"), ("FakeBrisbane", 16.0, "none"), ("FakeBrisbane", 16.0, "readout"))
TRADEOFF = (("FakeBrisbane", 16.0, "readout"), ("FakeBrisbane", 16.0, "none"))   # rule (ii): readout - none
EPS_TARGET = 0.372
FOLD = 1                                       # fold factor of the none / readout configurations
ADAPT_CODE = 3                                 # variant code of the adaptive samples (0, 1, 2 are taken)
N_DISTINCT = 258
STORED_N_STRONG = {"FakeCairoV2/lam0/none": 181, "FakeCairoV2/lam16/readout": 146,
                   "FakeBrisbane/lam16/none": 171, "FakeBrisbane/lam16/readout": 190}
SHOT_TOL = 1e-12
GAP_TOL, D_TOL = 0.05, 0.05
WEAK_JSON = aa.OUT_JSON                        # results/adaptive_attack_run.json
STRONG_JSON = rs.OUT_JSON                      # results/adaptive_restarts_run.json
BR_JSON = "results/adaptive_brisbane_readout_run.json"
OUT_CSV = "results/adaptive_shots.csv"
OUT_JSON = "results/adaptive_shots_run.json"
OUT_NPZ = "results/adaptive_shots_perturbations.npz"


def stored_strong(name, strong_prev, br_prev):
    # stored_strong: stored per-start outcomes and final-point fingerprint of the strong attack of
    # one cell (run_adaptive_restarts for three cells, the Brisbane readout run for the fourth)
    if name in strong_prev["per_flow"]:
        p = strong_prev["per_flow"][name]
        return p["evaded_by_start"], p["final_points_sha256"]
    assert name == aa.cell_name(TRADEOFF[0]), f"[0a] no stored strong attack for {name}"
    return br_prev["per_flow"]["strong_evaded_by_start"], br_prev["per_flow"]["strong_final_points_sha256"]


def strong_points(cell, x0, starts, eps):
    # strong_points: the strong attack of rs.strong_attack (same batch layout: original start
    # first, then the random starts), returning the final points, shape (1 + N_RANDOM, flows, 4),
    # and their fingerprint computed on the same (starts * flows, 4) array
    all_starts = np.concatenate([x0[None, :, :], starts]).reshape(-1, x0.shape[1])
    base = np.tile(x0, (1 + len(starts), 1))
    x = rs.pgd_from(cell, all_starts, base, eps, rs.STEPS)
    assert np.max(np.abs(x - base)) <= eps + 1e-12 and x.min() >= 0.0 and x.max() <= np.pi
    return x.reshape(1 + len(starts), len(x0), x0.shape[1]), rr.fingerprint(x)


def shot_rows(path, lam, config):
    # shot_rows: stored shot rows (seed >= 0) of (lambda, QEM, no extrapolation) of a results CSV,
    # indexed by (seed, variant, rounded eps)
    df = pd.read_csv(path, float_precision="round_trip")
    df = df[(df["seed"] >= 0) & np.isclose(df["lam"], lam) & (df["config"] == config) & (df["extrap"] == "-")]
    return df.assign(eps_r=df["eps"].round(6)).set_index(["seed", "variant", "eps_r"])


def exact_dists(cell, circ, X_by_key):
    # exact_dists: distributions after the analytic readout of the cell for each set of angles,
    # on the circuit `circ` (fold factor 1), and the two calibration distributions
    bk = cell.bk
    P = {k: ap.apply_tensored(ap.exact_probs(circ, bk.params, rr.with_theta(X, cell.theta), bk.chain, cell.model), cell.A)
         for k, X in X_by_key.items()}
    P_cal = [ap.apply_tensored(ap.exact_probs(pc, None, None, bk.chain, cell.model), cell.A)[0] for pc in bk.preps]
    return P, P_cal


def shot_scores(cell, P, P_cal, seed, ctx, eps, keys):
    # shot_scores: shot scores of one cell and seed with the generators of run_r_of_p.py; readout
    # matrices recalibrated from the sampled calibration preps of this seed; keys selects the sets
    lam_code = int(round(cell.lam * 10))
    rng = lambda *code: np.random.default_rng([seed, lam_code, *code])
    cal = [ap.sample(P_cal[k][None, :], rng(ap.SET_CODE["cal"], k))[0] for k in (0, 1)]
    mats = ap.readout_matrices(cal[0], cal[1], ap.N)
    codes = {"val": (ap.SET_CODE["val"], FOLD), "eval": (ap.SET_CODE["eval"], FOLD),
             "floor": (rr.ADV_CODE, FOLD, rr.VAR_CODE["none"], ctx.eps_idx[0.0]),
             "transfer": (rr.ADV_CODE, FOLD, rr.VAR_CODE["free"], ctx.eps_idx[eps]),
             "adaptive": (rr.ADV_CODE, FOLD, ADAPT_CODE, ctx.eps_idx[eps])}
    out = {}
    for k in keys:
        probs = ap.sample(P[k], rng(*codes[k]))
        if cell.config == "readout":
            probs = mitigate_readout(probs, mats)
        out[k] = ap.score(parity(probs, ap.N))
    return out


def seed_metrics(s, sel, thr):
    # seed_metrics: metrics on the selected flows for one cell and seed: detected count, floor,
    # transfer and adaptive ASR (conditioned on clean detection), excesses and TPR drops
    det = s["eval_atk"][sel] >= thr
    asr = lambda v: float(np.mean(v[det] < thr)) if det.any() else np.nan
    tpr_c = float(det.mean())
    m = {"n_det": int(det.sum()), "TPR_clean": tpr_c,
         "ASR_floor": asr(s["floor"][sel]), "ASR_transfer": asr(s["transfer"][sel]), "ASR_adaptive": asr(s["adaptive"])}
    m.update({"excess_transfer": m["ASR_transfer"] - m["ASR_floor"], "excess_adaptive": m["ASR_adaptive"] - m["ASR_floor"],
              "adaptive_minus_transfer": m["ASR_adaptive"] - m["ASR_transfer"],
              "TPR_drop_transfer": tpr_c - float(np.mean(s["transfer"][sel] >= thr)),
              "TPR_drop_adaptive": tpr_c - float(np.mean(s["adaptive"] >= thr))})
    per_flow = {"detected": rs.bits(det), "floor_evaded": rs.bits(s["floor"][sel] < thr),
                "transfer_evaded": rs.bits(s["transfer"][sel] < thr), "adaptive_evaded": rs.bits(s["adaptive"] < thr)}
    return m, per_flow


def main():
    # main: mode selection, checks [0a] and [0c], check [0b] (strong attack), shots, rules, outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a] and [0c]; no new metric, writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()
    times = {}

    # [0a] data, model, fingerprints, backends, stored runs, flows, thresholds, random starts
    ctx = cs.setup()
    backends = aa.build_backends(ctx)
    weak_prev, strong_prev, br_prev = (json.load(open(p)) for p in (WEAK_JSON, STRONG_JSON, BR_JSON))
    for label, prev in (("adaptive_attack", weak_prev), ("adaptive_restarts", strong_prev), ("brisbane_readout", br_prev)):
        assert prev["val_csv_sha256"] == ctx.val_sha, f"[0a] val.csv differs from the run of {label}"
        assert prev["ideal_perturbation_sha256"] == ctx.fps, f"[0a] ideal perturbations differ from {label}"
    eps = cs.tf.pick_eps(ctx.grid, (EPS_TARGET,))[0]
    assert eps == strong_prev["eps"] == br_prev["eps"], f"[0a] eps {eps} differs from the stored runs"
    refs = {name: aa.exact_rows(path) for name, path in aa.REF_CSV.items()}
    cells, thr_ex, det_ex = {}, {}, {}
    for key in aa.CELLS:
        cells[key] = aa.build_cell(key, backends, ctx.theta)
        thr_ex[key], det_ex[key], _, _ = aa.check_cell(cells[key], ctx, refs[key[0]])
    pool = np.flatnonzero(np.all([det_ex[key] for key in aa.CELLS], axis=0))
    sel, _ = aa.select_flows(pool, ctx.fam_atk)
    for label, prev in (("adaptive_attack", weak_prev), ("adaptive_restarts", strong_prev), ("brisbane_readout", br_prev)):
        assert sel.tolist() == prev["flows"]["attack_index"], f"[0a] flows differ from {label}"
    X0 = ctx.ang_ev[ctx.atk][sel]
    n = len(sel)
    assert len(np.unique(X0, axis=0)) == N_DISTINCT, "[0a] distinct inputs differ from 258"
    for key in CELLS:
        name = cells[key].name
        assert thr_ex[key] == weak_prev["thresholds"][name], f"[0a] {name}: threshold differs from run_adaptive_attack"
        assert np.all(aa.cell_score(cells[key], X0) >= thr_ex[key]), f"[0a] {name}: a selected flow is not detected"
    starts = rs.random_starts(X0, eps)
    assert rr.fingerprint(starts) == strong_prev["attack"]["random_starts_sha256"], "[0a] random starts differ"
    stored_rows = {}
    for key in CELLS:
        sr = shot_rows(aa.REF_CSV[key[0]], key[1], key[2])
        assert sr.index.is_unique, f"[0a] {cells[key].name}: stored shot rows are not unique"
        for seed in ap.SEEDS:
            for v, e in (("free", eps), ("none", 0.0)):
                assert (seed, v, round(e, 6)) in sr.index, f"[0a] {cells[key].name}: no stored shot row seed {seed} {v}@{e}"
        stored_rows[key] = sr
    times["0a"] = round(time.time() - t0, 1)
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; stored runs {weak_prev['commit']}, "
          f"{strong_prev['commit']}, {br_prev['commit']}; 7 cells = existing exact rows; redrawn {n} flows = stored "
          f"positions ({N_DISTINCT} distinct inputs); exact thresholds and random starts = stored; flows detected "
          f"in the 4 cells; shot rows for seeds {ap.SEEDS[0]}-{ap.SEEDS[-1]} in every cell; eps = {eps} ({times['0a']:.0f} s)")

    # [0c] shot machinery against the stored shot rows, every cell and seed
    t1 = time.time()
    circ = {"FakeCairoV2": ctx.folded[FOLD], "FakeBrisbane": ap.fold_global(backends["FakeBrisbane"].tqc, FOLD)}
    X_val = ctx.values["val"][:, :ap.N]
    P, P_cal, thr_sh, worst = {}, {}, {}, 0.0
    for key in CELLS:
        cell = cells[key]
        P[key], P_cal[key] = exact_dists(cell, circ[key[0]], {"val": X_val, "eval": ctx.ang_ev,
                                                              "transfer": ctx.pert["free", eps]})
        P[key]["floor"] = P[key]["eval"][ctx.atk]
        for seed in ap.SEEDS:
            s = shot_scores(cell, P[key], P_cal[key], seed, ctx, eps, ("val", "eval", "floor", "transfer"))
            r_tr = stored_rows[key].loc[(seed, "free", round(eps, 6))]
            r_fl = stored_rows[key].loc[(seed, "none", 0.0)]
            thr = float(r_tr["thr_cov_R"])
            thr_sh[key, seed] = thr
            s_atk, s_norm = s["eval"][ctx.atk], s["eval"][~ctx.atk]
            m_tr = rr.adv_metrics(s_atk, s["transfer"], s_norm, thr, ctx.fam_atk)
            m_fl = rr.adv_metrics(s_atk, s["floor"], s_norm, thr, ctx.fam_atk)
            pairs = [("thr_cov_R", ap.choose_thresholds(ctx.y_val, s["val"])["thr_cov"], thr),
                     ("thr floor row", float(r_fl["thr_cov_R"]), thr),
                     ("ASR transfer", m_tr["ASR"], r_tr["ASR"]), ("TPR_adv transfer", m_tr["TPR_adv"], r_tr["TPR_adv"]),
                     ("n_det", m_tr["n_det"], r_tr["n_det"]), ("ASR floor", m_fl["ASR"], r_fl["ASR"])]
            for label, got, want in pairs:
                d = abs(float(got) - float(want))
                assert d <= SHOT_TOL, f"[0c] {cell.name}, seed {seed}: {label} {got} vs stored {want}"
                worst = max(worst, d)
        print(f"[0c] OK {cell.name:<28} seeds {ap.SEEDS[0]}-{ap.SEEDS[-1]}: shot threshold, transfer ASR, TPR_adv, n_det "
              f"and floor ASR = stored rows")
    times["0c"] = round(time.time() - t1, 1)
    print(f"[0c] max difference {worst:.1e} (tolerance {SHOT_TOL:g}; {times['0c']:.0f} s)")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); [0b] runs at the start of the full run; "
              f"no new metric was computed and nothing was written.")
        return

    # [0b] strong attack recomputed in every cell: same final points and outcomes as stored
    final, chosen, chosen_start, t_cells = {}, {}, {}, {}
    for key in CELLS:
        t1 = time.time()
        cell = cells[key]
        xf, fp = strong_points(cell, X0, starts, eps)
        s_f = aa.cell_score(cell, xf.reshape(-1, ap.N)).reshape(xf.shape[:2])
        ev = s_f < thr_ex[key]
        by_start, fp_stored = stored_strong(cell.name, strong_prev, br_prev)
        assert fp == fp_stored, f"[0b] {cell.name}: final points SHA-256 differs from the stored run"
        assert [rs.bits(v) for v in ev] == by_start, f"[0b] {cell.name}: per-start outcomes differ from the stored run"
        assert int(ev.any(axis=0).sum()) == STORED_N_STRONG[cell.name], f"[0b] {cell.name}: {ev.any(axis=0).sum()} evaded"
        j = np.argmin(s_f, axis=0)                              # rule: lowest exact score among the 5 final points
        final[key], chosen_start[key], chosen[key] = xf, j, xf[j, np.arange(n)]
        assert np.array_equal(aa.cell_score(cell, chosen[key]) < thr_ex[key], ev.any(axis=0))
        t_cells[cell.name] = round(time.time() - t1, 1)
        print(f"[0b] OK {cell.name:<28} strong attack = stored (final points SHA-256, every start and flow; "
              f"{STORED_N_STRONG[cell.name]}/{n} evaded; {t_cells[cell.name]:.0f} s)")
    times["0b"] = round(sum(t_cells.values()), 1)

    # Shots: transfer and adaptive perturbations, every cell and seed
    t1 = time.time()
    rows, per_flow = [], {}
    for key in CELLS:
        cell = cells[key]
        P[key].update(exact_dists(cell, circ[key[0]], {"adaptive": chosen[key]})[0])
        for seed in ap.SEEDS:
            s = shot_scores(cell, P[key], P_cal[key], seed, ctx, eps, ("eval", "floor", "transfer", "adaptive"))
            s["eval_atk"] = s["eval"][ctx.atk]
            m, pf = seed_metrics(s, sel, thr_sh[key, seed])
            rows.append({"backend": key[0], "lam": key[1], "config": key[2], "eps": eps, "N": ap.SHOTS, "seed": seed,
                         "thr_cov_R": thr_sh[key, seed], "n_flows": n, **m})
            per_flow[f"{cell.name}@{seed}"] = pf
    times["shots"] = round(time.time() - t1, 1)
    df = pd.DataFrame(rows)

    # Summaries over seeds, rules, descriptive drop with respect to the reference
    metric_cols = ["n_det", "ASR_floor", "ASR_transfer", "ASR_adaptive", "excess_transfer", "excess_adaptive",
                   "adaptive_minus_transfer", "TPR_drop_transfer", "TPR_drop_adaptive"]
    g = df.groupby(["backend", "lam", "config"], sort=False)[metric_cols]
    summ = g.mean().join(g.std(ddof=1), rsuffix="_sd").reset_index()
    mean_of = lambda key, col: float(df[(df["backend"] == key[0]) & (df["lam"] == key[1])
                                        & (df["config"] == key[2])][col].mean())
    rule_i = {}
    for key in CELLS[1:]:
        gap = mean_of(key, "adaptive_minus_transfer")
        rule_i[cells[key].name] = {"mean_adaptive_minus_transfer": gap, "verdict":
                                   "paper reading holds (shot drop is random decisions)" if gap <= GAP_TOL + 1e-12
                                   else "shot drop is partly a transfer gap"}
    paired = df.set_index(["backend", "lam", "config", "seed"])["ASR_adaptive"]
    d_seed = [float(paired[TRADEOFF[0] + (sd,)] - paired[TRADEOFF[1] + (sd,)]) for sd in ap.SEEDS]
    D_shots = float(np.mean(d_seed))
    rule_ii = {"D_shots": D_shots, "D_by_seed": d_seed, "sd": float(np.std(d_seed, ddof=1)),
               "verdict": "small trade-off also with shots" if D_shots > D_TOL + 1e-12 else "trade-off only with exact values"}
    drop_ref = {cells[key].name: {a: mean_of(REFERENCE, f"ASR_{a}") - mean_of(key, f"ASR_{a}") for a in ("transfer", "adaptive")}
                for key in CELLS[1:]}

    # Outputs
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    np.savez(OUT_NPZ, **{f"{cells[k].name.replace('/', '_')}__{part}": arr for k in CELLS
                         for part, arr in (("final_points", final[k]), ("chosen_points", chosen[k]),
                                           ("chosen_start", chosen_start[k]))},
             attack_index=sel)
    meta = {"commit": commit, "dirty": dirty,
            "previous_runs": {"adaptive_attack": weak_prev["commit"], "adaptive_restarts": strong_prev["commit"],
                              "adaptive_brisbane_readout": br_prev["commit"]},
            "val_csv_sha256": ctx.val_sha, "ideal_perturbation_sha256": ctx.fps,
            "cells": [list(k) for k in CELLS], "reference": list(REFERENCE), "eps": eps,
            "attack": {"starts": 1 + rs.N_RANDOM, "steps": rs.STEPS, "seed": rs.SEED,
                       "random_starts_sha256": rr.fingerprint(starts),
                       "choice": "lowest exact score in the cell among the 5 final points (first on ties)"},
            "shots": {"shots": ap.SHOTS, "seeds": list(ap.SEEDS), "fold": FOLD, "adaptive_variant_code": ADAPT_CODE,
                      "generators": "run_r_of_p.py; adaptive [seed, lam_code, ADV_CODE, 1, 3, eps_idx]",
                      "thresholds": {f"{cells[k].name}@{sd}": thr_sh[k, sd] for k in CELLS for sd in ap.SEEDS}},
            "exact_thresholds": {cells[k].name: thr_ex[k] for k in CELLS},
            "flows": {"n": n, "attack_index": sel.tolist(), "n_distinct_inputs": N_DISTINCT},
            "checks": {"0a": "7 cells = exact rows; flows, thresholds, random starts = stored; shot rows present",
                       "0c_max_diff": worst,
                       "0b": {cells[k].name: "final points SHA-256 and per-start outcomes = stored" for k in CELLS}},
            "final_points_sha256": {cells[k].name: rr.fingerprint(final[k].reshape(-1, ap.N)) for k in CELLS},
            "chosen_points_sha256": {cells[k].name: rr.fingerprint(chosen[k]) for k in CELLS},
            "chosen_start_counts": {cells[k].name: np.bincount(chosen_start[k], minlength=1 + rs.N_RANDOM).tolist()
                                    for k in CELLS},
            "summary": summ.to_dict(orient="records"),
            "rules": {"i": {"tolerance": GAP_TOL, "cells": rule_i}, "ii": {"tolerance": D_TOL, **rule_ii},
                      "drop_reference_minus_cell": drop_ref},
            "per_flow": per_flow, "phase_seconds": times, "cell_seconds_0b": t_cells,
            "elapsed_s": round(time.time() - t0, 1), "versions": {p: version(p) for p in cs.VERSIONS}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    pd.set_option("display.width", 250)
    cols = ["backend", "lam", "config", "seed", "n_det", "ASR_floor", "ASR_transfer", "ASR_adaptive", "excess_transfer",
            "excess_adaptive", "TPR_drop_transfer", "TPR_drop_adaptive"]
    print(f"\nShots ({ap.SHOTS}), eps = {eps}, same {n} flows; ASR conditioned on clean shot detection:")
    print(df[cols].round(4).to_string(index=False))
    print("\nMean (and s.d.) over the 5 seeds:")
    print(summ.round(4).to_string(index=False))
    print("\nRule (i), mean of ASR_adaptive - ASR_transfer (tolerance 0.05):")
    for name, r in rule_i.items():
        print(f"  {name:<28} {r['mean_adaptive_minus_transfer']:+.4f} -> {r['verdict']}")
    print(f"\nRule (ii), D_shots = ASR_adaptive(readout) - ASR_adaptive(none), FakeBrisbane lambda = 16: "
          f"{D_shots:+.4f} (s.d. over seeds {rule_ii['sd']:.4f}; tolerance 0.05) -> {rule_ii['verdict']}")
    print("\nDescriptive: ASR of FakeCairoV2 lambda = 0 minus ASR of each cell (mean over seeds):")
    for name, d in drop_ref.items():
        print(f"  {name:<28} transfer {d['transfer']:+.4f}, adaptive {d['adaptive']:+.4f}")
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}, {OUT_NPZ}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
