"""Saturation of the free ideal attack near 0.76: box geometry or a weak 20-step PGD?

The ideal (noiseless) ASR of the free PGD attack flattens near 0.76 for the largest eps of the
grid (0.763 on the validation subsample, 0.768 on the evaluation set at eps = 1). This script
asks whether the flows that PGD does not evade could be evaded by ANY point of their feasible
box, using a dense search that does not depend on gradients. Ideal model only, exact values,
no noise, no shots. It imports the existing pipeline unchanged (src/adversarial.py,
src/quantum_classifier.py, scripts/run_cairo_sensitivity.py and, through it, the earlier run
scripts) and modifies none of it.

Protocol, fixed and versioned before any result is seen:
  - Model: the Phase 1 VQC (models/vqc/vqc_L1_seed42.json), NumPy statevector simulator,
    score s = (1 - <ZZZZ>) / 2; ideal coverage threshold thr_cov of the same JSON (not re-chosen).
  - Attack: free variant (the 4 features), eps = 1, box [x0 - 1, x0 + 1] intersected with
    [0, pi]^4 (feasible_box of src/adversarial.py).
  - Populations: (V) the 2,321 attacks of the validation subsample detected by the ideal model
    (stored PGD ASR 0.763, results/adv_constraints_ideal_val.csv); (E) the 2,311 attacks of the
    evaluation set detected by the ideal model (stored PGD ASR 0.768,
    results/r_of_p_run.json, asr_ideal_thr_phase1 free@1.0).
  - Coefficient tensor: each x_i enters one RY gate, so the score is multilinear in
    (1, cos x_i, sin x_i) for each qubit: s(x) = sum_abcd C[a,b,c,d] f_a(x_1) f_b(x_2) f_c(x_3) f_d(x_4)
    with f = (1, cos, sin). C (3 x 3 x 3 x 3) is obtained from the 81 simulator evaluations on
    the nodes {0, pi/2, pi}^4 and the inverse of the 3 x 3 node matrix on each axis.
  - Grid search: 41 equally spaced points per axis inside each flow's box (np.linspace(lo, hi,
    41)), 41^4 = 2,825,761 points per flow, evaluated with C by separable contraction, in
    blocks of flows. The grid minimum of each flow is then re-evaluated with the simulator.
  - Refinement: from the best grid point of each flow, 50 steps of projected sign descent,
    x <- clip(x - 0.01 sign(ds/dx), lo, hi), with the exact ideal input gradient
    (make_score_grad of src/adversarial.py). The refinement score is the lowest simulator score
    among its 51 iterates (start included).
  - Search score of a flow = min(grid minimum, refinement score, score of the stored 20-step
    PGD point at eps = 1). Evasion: score < thr_cov. ASR_search = evaded fraction.
    The PGD point is included, so no flow can be evaded by PGD and not by the search: the
    count "PGD only" is 0 by construction and is reported as a check.
  - Report per population: ASR_PGD, ASR_search, their difference, flows evaded by the search
    and not by PGD and vice versa, and among the flows not evaded by the search, the minimum
    and median of (search score - thr_cov). Also, as description only, the ASR of the grid
    alone and of the refinement alone.
  - Decision rule, fixed now: with gain = ASR_search - ASR_PGD,
        gain <= 0.01 in BOTH populations -> "saturation explained by the box geometry"
        gain >  0.01 in either            -> "20-step PGD is weak in the free box"
    (0.01 is 23.2 flows in V and 23.1 flows in E.)

Checks (the script stops if any fails; nothing is written in that case):
  [0a] the tensor reproduces the simulator score on 10,000 uniform random points of [0, pi]^4
       (np.random.default_rng(42)): max |difference| <= 1e-10; plus the setup() checks of
       run_cairo_sensitivity.py (evaluation set SHA-256, ideal perturbations = R(p) fingerprints)
  [0b] the 20-step PGD recomputed (adv.attack, free, eps = 1) reproduces the stored ASRs:
       V 0.7634640241275312 on 2,321 detected flows, E 0.7684984855041108 on 2,311 (<= 1e-12)
  [0c] full run only: at each flow's grid minimum, the tensor value equals the simulator
       score (<= 1e-10); every search point lies inside its box; "PGD only" count is 0

Mode that writes nothing, computes no new metric and may run with a dirty tree:
  --checks-only  [0a] and [0b]

Outputs: results/check_saturation.csv (one row per population),
         results/check_saturation_run.json (commit, inputs, checks, per-flow outcomes, rule),
         results/check_saturation_log.txt (console output, written with tee).
"""

import argparse
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from scripts import run_a_of_p as ap
from scripts import run_adaptive_restarts as rs
from scripts import run_cairo_sensitivity as cs
from scripts import run_r_of_p as rr
from scripts.check_vqc_noise import load_val_subsample
from src import adversarial as adv
from src.quantum_classifier import VQC

SEED = 42
EPS = 1.0
N_GRID = 41                                    # grid points per axis
REF_STEPS, REF_STEP = 50, 0.01                 # refinement
N_CHECK = 10_000                               # [0a] random points
TENSOR_TOL, REPRO_TOL = 1e-10, 1e-12
BLOCK = 16                                     # flows per block of the grid contraction
GAIN_TOL = 0.01
NODES = np.array([0.0, np.pi / 2, np.pi])      # nodes of the coefficient fit
VAL_CSV_REF = "results/adv_constraints_ideal_val.csv"
STORED = {"V": {"ASR": 0.7634640241275312, "n": 2321}, "E": {"ASR": 0.7684984855041108, "n": 2311}}
OUT_CSV = "results/check_saturation.csv"
OUT_JSON = "results/check_saturation_run.json"


def basis(t):
    # basis: features (1, cos t, sin t) of angles t, shape t.shape + (3,)
    t = np.asarray(t, dtype=float)
    return np.stack([np.ones_like(t), np.cos(t), np.sin(t)], axis=-1)


def coefficient_tensor(score):
    # coefficient_tensor: C[a,b,c,d] of the multilinear expansion of the score, from the 81
    # simulator values on NODES^4 and the inverse of the 3 x 3 node matrix on each axis
    mesh = np.stack(np.meshgrid(NODES, NODES, NODES, NODES, indexing="ij"), axis=-1).reshape(-1, 4)
    S = score(mesh).reshape(3, 3, 3, 3)
    Minv = np.linalg.inv(basis(NODES))                     # M[i, a] = f_a(node_i)
    return np.einsum("ijkl,ai,bj,ck,dl->abcd", S, Minv, Minv, Minv, Minv)


def tensor_score(C, X):
    # tensor_score: the multilinear expansion evaluated at the rows of X (rows, 4)
    F = basis(X)
    return np.einsum("abcd,na,nb,nc,nd->n", C, F[:, 0], F[:, 1], F[:, 2], F[:, 3])


def grid_axes(lo, hi):
    # grid_axes: N_GRID equally spaced points per axis inside each box, shape (flows, 4, N_GRID)
    k = np.linspace(0.0, 1.0, N_GRID)
    return lo[:, :, None] + (hi - lo)[:, :, None] * k[None, None, :]


def grid_minimum(C, lo, hi):
    # grid_minimum: for each flow, the lowest tensor score over the N_GRID^4 grid of its box and
    # the grid point where it is reached. Separable contraction, one axis at a time, in blocks
    axes = grid_axes(lo, hi)
    n = len(lo)
    best_val, best_x = np.empty(n), np.empty((n, 4))
    for s in range(0, n, BLOCK):
        A = axes[s:s + BLOCK]
        B = basis(A)                                        # (m, 4, N_GRID, 3)
        T = np.einsum("abcd,nld->nabcl", C, B[:, 3])
        T = np.einsum("nabcl,nkc->nabkl", T, B[:, 2])
        T = np.einsum("nabkl,njb->najkl", T, B[:, 1])
        G = B[:, 0] @ T.reshape(len(A), 3, -1)               # (m, N_GRID, N_GRID^3): indices i, (j, k, l)
        G = G.reshape(len(A), -1)
        idx = np.argmin(G, axis=1)
        best_val[s:s + BLOCK] = G[np.arange(len(A)), idx]
        ijkl = np.stack(np.unravel_index(idx, (N_GRID,) * 4), axis=1)
        best_x[s:s + BLOCK] = np.take_along_axis(A, ijkl[:, :, None], axis=2)[:, :, 0]
    return best_val, best_x


def refine(x_start, lo, hi, score, grad_s):
    # refine: REF_STEPS projected sign-descent steps of size REF_STEP from x_start; returns the
    # lowest simulator score among the iterates (start included) and the point where it occurs
    x = x_start.copy()
    best_s, best_x = score(x), x.copy()
    for _ in range(REF_STEPS):
        x = np.clip(x - REF_STEP * np.sign(grad_s(x)), lo, hi)
        s = score(x)
        better = s < best_s
        best_s, best_x[better] = np.where(better, s, best_s), x[better]
    return best_s, best_x


def search(X0, X_pgd, C, score, grad_s, thr):
    # search: grid + refinement + stored PGD point for one population; returns per-flow results
    # and the [0c] differences
    lo, hi = adv.feasible_box(X0, EPS, None)
    g_val, g_x = grid_minimum(C, lo, hi)
    g_sim = score(g_x)
    d_grid = float(np.max(np.abs(g_val - g_sim)))
    r_val, r_x = refine(g_x, lo, hi, score, grad_s)
    p_val = score(X_pgd)
    cand = np.stack([g_sim, r_val, p_val])                 # (3, flows)
    pts = np.stack([g_x, r_x, X_pgd])
    which = np.argmin(cand, axis=0)
    best = cand[which, np.arange(len(X0))]
    best_x = pts[which, np.arange(len(X0))]
    inside = bool(np.all(best_x >= lo - 1e-12) and np.all(best_x <= hi + 1e-12)
                  and np.all(g_x >= lo - 1e-12) and np.all(g_x <= hi + 1e-12))
    return {"grid": g_sim, "refine": r_val, "pgd": p_val, "best": best, "best_x": best_x,
            "which": which, "d_grid": d_grid, "inside": inside, "thr": thr}


def summary_row(name, res, thr):
    # summary_row: one output row per population (ASRs, discordant counts, margins of the
    # flows not evaded by the search)
    ev_p, ev_s = res["pgd"] < thr, res["best"] < thr
    margin = res["best"][~ev_s] - thr
    n = len(ev_p)
    return {"population": name, "n_detected": n, "thr_cov": thr, "eps": EPS,
            "ASR_PGD": float(ev_p.mean()), "ASR_search": float(ev_s.mean()),
            "gain": float(ev_s.mean() - ev_p.mean()),
            "n_search_only": int(np.sum(ev_s & ~ev_p)), "n_pgd_only": int(np.sum(ev_p & ~ev_s)),
            "ASR_grid_only": float(np.mean(res["grid"] < thr)), "ASR_refine_only": float(np.mean(res["refine"] < thr)),
            "n_not_evaded": int((~ev_s).sum()),
            "margin_min": float(margin.min()) if len(margin) else np.nan,
            "margin_median": float(np.median(margin)) if len(margin) else np.nan}


def main():
    # main: mode selection, checks [0a] and [0b], search, check [0c], rule and outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a] and [0b]; no new metric, writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()
    times = {}

    # Data and model: setup() of the Cairo run (evaluation set, fingerprints) and the val subsample
    ctx = cs.setup()
    thr = float(ctx.info["thr_cov"])
    assert thr == json.load(open(rr.GRID_JSON))["thr_cov"], "[0a] thr_cov differs from results/eps_grid.json"
    vqc = VQC(n_qubits=ap.N, reps=ctx.info["L"])
    score, grad_s = adv.make_score_grad(vqc, ctx.theta)
    X_val, y_val = load_val_subsample()

    # [0a] coefficient tensor against the simulator
    C = coefficient_tensor(score)
    U = np.random.default_rng(SEED).uniform(0.0, np.pi, size=(N_CHECK, 4))
    d_tensor = float(np.max(np.abs(tensor_score(C, U) - score(U))))
    assert d_tensor <= TENSOR_TOL, f"[0a] tensor vs simulator {d_tensor:.2e} > {TENSOR_TOL}"
    times["0a"] = round(time.time() - t0, 1)
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; evaluation set and ideal perturbations "
          f"= R(p) (setup); thr_cov = {thr}; tensor 3x3x3x3 = simulator on {N_CHECK} random points "
          f"(max {d_tensor:.1e}, tolerance {TENSOR_TOL:g}; {times['0a']:.0f} s)")

    # [0b] populations and 20-step PGD against the stored ASRs
    t1 = time.time()
    pops = {}
    X0 = X_val[(y_val == 1) & (score(X_val) >= thr)]
    pops["V"] = (X0, adv.attack(X0, grad_s, EPS, "free", "pgd"))
    X_atk = ctx.ang_ev[ctx.atk]
    det = score(X_atk) >= thr
    eps_e = cs.tf.pick_eps(ctx.grid, (EPS,))[0]
    pops["E"] = (X_atk[det], ctx.pert["free", eps_e][det])
    ref_v = pd.read_csv(VAL_CSV_REF, float_precision="round_trip")
    ref_v = ref_v[(ref_v["eps"] == EPS) & (ref_v["variant"] == "free") & (ref_v["method"] == "pgd")].iloc[0]
    ref_e = json.load(open(rr.OUT_JSON))["asr_ideal_thr_phase1"][f"free@{eps_e}"]
    assert (ref_v["ASR"], int(ref_v["n_detected"]), ref_e) == (STORED["V"]["ASR"], STORED["V"]["n"], STORED["E"]["ASR"]), \
        "[0b] stored reference values differ from the protocol"
    asr_pgd = {}
    for name, (X0, Xp) in pops.items():
        assert len(X0) == STORED[name]["n"], f"[0b] {name}: {len(X0)} detected flows, expected {STORED[name]['n']}"
        assert np.max(np.abs(Xp - X0)) <= EPS + 1e-12 and Xp.min() >= 0 and Xp.max() <= adv.ANGLE_MAX
        asr_pgd[name] = float(np.mean(score(Xp) < thr))
        assert abs(asr_pgd[name] - STORED[name]["ASR"]) <= REPRO_TOL, f"[0b] {name}: PGD ASR {asr_pgd[name]}"
    times["0b"] = round(time.time() - t1, 1)
    print(f"[0b] OK 20-step PGD (free, eps = {EPS}) reproduces the stored ASRs: V {asr_pgd['V']:.4f} on "
          f"{len(pops['V'][0])} flows, E {asr_pgd['E']:.4f} on {len(pops['E'][0])} flows ({times['0b']:.0f} s)")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no new metric was computed and nothing was written.")
        return

    # Search in both populations
    res = {}
    for name, (X0, Xp) in pops.items():
        t1 = time.time()
        res[name] = search(X0, Xp, C, score, grad_s, thr)
        times[f"search_{name}"] = round(time.time() - t1, 1)
        print(f"    population {name}: search done ({times[f'search_{name}']:.0f} s)")

    # [0c] grid minimum = simulator, points inside the box, no "PGD only" flow
    rows = [summary_row(name, res[name], thr) for name in pops]
    for name, r in zip(pops, rows):
        assert res[name]["d_grid"] <= TENSOR_TOL, f"[0c] {name}: grid minimum tensor vs simulator {res[name]['d_grid']:.2e}"
        assert res[name]["inside"], f"[0c] {name}: a search point is outside its box"
        assert r["n_pgd_only"] == 0, f"[0c] {name}: {r['n_pgd_only']} flows evaded by PGD and not by the search"
    print(f"[0c] OK grid minimum: tensor = simulator (max {max(res[n]['d_grid'] for n in pops):.1e}); "
          f"all points inside the box; no flow evaded by PGD only")

    # Rule and outputs
    gains = {r["population"]: r["gain"] for r in rows}
    verdict = ("saturation explained by the box geometry" if all(g <= GAIN_TOL + 1e-12 for g in gains.values())
               else "20-step PGD is weak in the free box")
    df = pd.DataFrame(rows).assign(verdict=verdict, commit=commit)
    df.to_csv(OUT_CSV, index=False)
    meta = {"commit": commit, "dirty": dirty, "model": ap.MODEL_JSON, "thr_cov": thr, "eps": EPS,
            "val_csv_sha256": ctx.val_sha, "ideal_perturbation_sha256": ctx.fps,
            "stored_references": {"V": {"file": VAL_CSV_REF, **STORED["V"]},
                                  "E": {"file": rr.OUT_JSON, "key": f"free@{eps_e}", **STORED["E"]}},
            "search": {"grid_points_per_axis": N_GRID, "refine_steps": REF_STEPS, "refine_step": REF_STEP,
                       "nodes": NODES.tolist(), "tensor_check_points": N_CHECK, "tensor_check_seed": SEED},
            "coefficient_tensor": C.tolist(),
            "checks": {"0a_tensor_maxdiff": d_tensor, "0b_asr_pgd": asr_pgd,
                       "0c_grid_maxdiff": {n: res[n]["d_grid"] for n in pops}},
            "results": {r["population"]: {k: v for k, v in r.items() if k != "population"} for r in rows},
            "rule": {"gain_tolerance": GAIN_TOL, "gains": gains, "verdict": verdict},
            "per_flow": {n: {"pgd_evaded": rs.bits(res[n]["pgd"] < thr), "search_evaded": rs.bits(res[n]["best"] < thr),
                             "search_score": np.round(res[n]["best"], 12).tolist(),
                             "best_source": "".join("grp"[w] for w in res[n]["which"]),
                             "best_points_sha256": rr.fingerprint(res[n]["best_x"])} for n in pops},
            "phase_seconds": times, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in cs.VERSIONS}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    pd.set_option("display.width", 220)
    cols = ["population", "n_detected", "ASR_PGD", "ASR_search", "gain", "n_search_only", "n_pgd_only",
            "ASR_grid_only", "ASR_refine_only", "n_not_evaded", "margin_min", "margin_median"]
    print(f"\nIdeal exact ASR, free attack, eps = {EPS}, thr_cov = {thr:.6f} "
          f"(V = validation subsample, E = evaluation set):")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nRule: gain V {gains['V']:.4f}, E {gains['E']:.4f} (tolerance {GAIN_TOL}) -> {verdict}")
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
