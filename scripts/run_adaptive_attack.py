"""Adaptive attack on the noisy pipeline (declared sensitivity analysis for audit finding 12).

All attacks of R(p), of the test run and of the FakeCairoV2 run are computed on the noiseless
model and transferred. This script adds a reduced ADAPTIVE attack: the same PGD, with the
gradient of the exact noisy score of each cell. It imports the existing pipeline unchanged
(src/adversarial.py, src/noise_models.py, src/mitigation.py, scripts/run_a_of_p.py through
scripts/run_r_of_p.py, scripts/run_cairo_sensitivity.py) and modifies none of it.

Protocol, fixed and versioned before any result is seen:
  - Exact expectation values only (N = inf): distribution before measurement from the density
    matrix, analytic readout of the scaled model, exact calibration; no shots, no ZNE.
  - Thresholds: policy R thresholds (thr_cov_R) read from the existing exact rows (seed = -1) of
    results/r_of_p_seeds.csv (FakeBrisbane) and results/cairo_sensitivity_seeds.csv (FakeCairoV2).
    They are not re-chosen. [0d] only verifies that the validation subsample gives them back.
  - Cells (backend, lambda, QEM):
        FakeCairoV2   16  readout        FakeBrisbane  16  none
        FakeCairoV2   24  readout        FakeBrisbane  16  readout
                                         FakeBrisbane  24  none
    plus lambda = 0 as a sanity cell, once on each transpiled circuit (FakeBrisbane and
    FakeCairoV2, no QEM; with lambda = 0 the calibration matrices are the identity).
  - Attack: free variant, eps in {0.372, 1.0} (the values of the eps grid). PGD of
    src/adversarial.py, called unchanged: 20 sign steps, step 2.5 * eps / 20, start at the
    original flow, projection to [0, pi]^4 and to the eps ball. Only the gradient changes: it is
    the gradient of the exact noisy score of the cell, s = (1 - z) / 2, with z the parity after
    the analytic readout and, in the readout cells, after readout mitigation with the exact
    calibration matrices of that cell. The attacker knows the noise model and the mitigation;
    like the transfer attack, it lowers the score and does not use the threshold.
  - Gradient: parameter shift (+-pi/2) on the four input angles. It is exact for the transpiled
    noisy circuit because (i) each input x_i enters the transpiled circuit in exactly one gate, an
    rz whose angle is x_i + constant (checked on the circuit object at every run, the script stops
    otherwise); (ii) the noise model attaches channels to gates by name and qubits, never by
    angle, so the rest of the circuit is a fixed linear map; (iii) analytic readout, readout
    mitigation and the parity are linear in the probabilities. The score is then
    a + b cos(x_i) + c sin(x_i) in each input, for which the two-term shift rule is exact.
    Verification against central finite differences (h = 1e-4) in [0c].
  - Flows: 300 attacks of the evaluation set, drawn from the attacks detected (clean exact score
    >= threshold of the cell) in EVERY cell, the two lambda = 0 cells included (fixed
    denominator, finding 14). Stratified by attack_cat with proportional allocation (floor of
    300 * share, then one more to the largest remainders, ties by category name); inside each
    category, sampling without replacement with a single np.random.default_rng(42), categories
    in alphabetical order, candidates in ascending position. The positions are stored.
  - Report, for each cell and eps, on the same 300 flows: transfer ASR (existing ideal
    perturbations, checked against the SHA-256 fingerprints of results/r_of_p_run.json),
    adaptive ASR, their paired difference (adaptive - transfer), the number of flows evaded by
    the adaptive attack only and by the transfer attack only, and the ideal exact ASR on the
    same flows (transfer ASR of the lambda = 0 cell of the same backend).
  - Interpretation rule, fixed now, per cell and eps, with d = adaptive ASR - transfer ASR:
        d <= 0.02 -> "transfer gap negligible";  d >= 0.05 -> "transfer gap material";
        otherwise "between thresholds (not classified)".
    FakeCairoV2, lambda = 16, readout, eps = 0.372: if |adaptive ASR - ideal exact ASR on the
    same flows| <= 0.05, the -0.12 effect is read as a transfer gap; otherwise as robustness
    against this adaptive attack.
    With 300 flows the limits are whole flows: 0.02 = 6 flows, 0.05 = 15 flows.

Checks before the main loop (the script stops if any fails):
  [0a] clean git tree; SHA-256, size and prevalence of the evaluation set and no overlap with
       the validation subsample; FakeCairoV2 chain (10, 12, 15, 18); FakeBrisbane chain equal to
       results/r_of_p_run.json; ideal perturbations equal to the fingerprints of R(p) (all by
       setup() of run_cairo_sensitivity.py); structure condition (i) of the parameter shift
  [0d] in each cell, the exact clean scores reproduce the existing exact row: threshold from the
       validation subsample, TPR_clean and clean AUC to 1e-9 and n_det exactly; the transferred
       perturbations reproduce the existing exact ASR and TPR_adv of both eps to 1e-9
  [0c] parameter shift against central finite differences (h = 1e-4) in every cell, on 20 of the
       300 flows (np.random.default_rng([42, 1])), at the original flow and at its ideal
       eps = 1.0 perturbation; max |difference| reported; tolerance 1e-7 (the truncation error of
       the finite difference is h^2 / 6 times the third derivative, about 1e-9)
  [0b] lambda = 0 cells: the adaptive perturbations equal the stored ideal ones (same gradient;
       max |difference| <= 1e-12, the rounding of the fingerprints) and each flow has the same
       evasion outcome, so adaptive ASR = transfer ASR exactly
The checks run in the order [0a], [0d], flow selection, [0c], [0b].

Mode that writes nothing to results/, prints no attack metric and may run with a dirty tree:
  --checks-only  [0a], [0d], flow selection, [0c] and [0b]

Outputs: results/adaptive_attack.csv (one row per cell and eps),
         results/adaptive_attack_run.json (commit, versions, fingerprints, flow positions,
         checks, per-flow outcomes, interpretation).
"""

import argparse
import json
import sys
import time
from importlib.metadata import version
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts import run_a_of_p as ap
from scripts import run_cairo_sensitivity as cs
from scripts import run_r_of_p as rr
from src import adversarial as adv
from src.mitigation import apply_tensored, mitigate_readout, parity, readout_matrices
from src.noise_models import build_noise_model, select_chain

SEED = 42
CELLS = (("FakeBrisbane", 0.0, "none"), ("FakeCairoV2", 0.0, "none"),       # sanity cells
         ("FakeCairoV2", 16.0, "readout"), ("FakeCairoV2", 24.0, "readout"),
         ("FakeBrisbane", 16.0, "none"), ("FakeBrisbane", 16.0, "readout"),
         ("FakeBrisbane", 24.0, "none"))
REF_CSV = {"FakeBrisbane": rr.OUT_CSV, "FakeCairoV2": cs.OUT_CSV}           # existing exact rows
N_FLOWS = 300
N_GRAD = 20                                    # flows of the gradient check [0c]
FD_H, GRAD_TOL = 1e-4, 1e-7                    # [0c]
REPRO_TOL = 1e-9                               # [0d]
SAME_TOL = 1e-12                               # [0b]
NEGLIGIBLE, MATERIAL, IDEAL_BAND = 0.02, 0.05, 0.05
RULE_CELL = ("FakeCairoV2", 16.0, "readout")   # cell of the second interpretation rule
RULE_EPS = 0.372
OUT_CSV = "results/adaptive_attack.csv"
OUT_JSON = "results/adaptive_attack_run.json"


def cell_name(key):
    # cell_name: short text label of a cell key (backend, lambda, QEM), for prints and JSON keys
    return f"{key[0]}/lam{key[1]:g}/{key[2]}"


def check_shift_structure(tqc, x_params):
    # check_shift_structure: condition (i) of the docstring. Each input parameter must appear in
    # exactly one instruction of the transpiled circuit, an rz with angle x_i + constant
    # (derivative 1 and no other parameter). Returns the angle expressions; stops otherwise
    found = []
    for p in x_params:
        hits = [inst.operation for inst in tqc.data
                if any(p in getattr(a, "parameters", ()) for a in inst.operation.params)]
        assert len(hits) == 1 and hits[0].name == "rz", \
            f"[0a] {p.name} enters {[h.name for h in hits]}: the parameter shift is not exact"
        angle = hits[0].params[0]
        assert set(angle.parameters) == {p} and abs(float(angle.gradient(p)) - 1.0) < 1e-12, \
            f"[0a] rz angle {angle} is not {p.name} + constant: the parameter shift is not exact"
        found.append(str(angle))
    return found


def build_backends(ctx):
    # build_backends: chain, transpiled circuit and calibration preps of each backend.
    # FakeCairoV2 comes from setup() of run_cairo_sensitivity.py; FakeBrisbane is built with the
    # same calls as run_r_of_p.py and its chain is checked against results/r_of_p_run.json
    qc, x, th = ap.build_circuit(ap.N, ctx.info["L"])
    assert [p.name for p in list(x) + list(th)] == [p.name for p in ctx.params], "parameter order differs"
    b = ap.FakeBrisbane()
    chain = select_chain(b)
    ref_chain = tuple(json.load(open(rr.OUT_JSON))["chain"])
    assert chain == ref_chain, f"[0a] FakeBrisbane chain {chain} differs from R(p) {ref_chain}"
    tqc = ap.transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    out = {"FakeBrisbane": SimpleNamespace(b=b, chain=chain, tqc=tqc, params=list(x) + list(th), x=list(x),
                                           preps=ap.calibration_preps(b, chain)),
           "FakeCairoV2": SimpleNamespace(b=ctx.b, chain=ctx.chain, tqc=ctx.tqc, params=ctx.params,
                                          x=ctx.params[:ap.N], preps=ctx.preps)}
    for bk in out.values():
        bk.shift_angles = check_shift_structure(bk.tqc, bk.x)
    return out


def build_cell(key, backends, theta):
    # build_cell: noise model, analytic readout matrices and (readout cells) the exact calibration
    # matrices of one cell, computed as in the exact rows of run_r_of_p.py
    name, lam, config = key
    bk = backends[name]
    model = build_noise_model(bk.b, lam, bk.chain)
    A = ap.forward_mats(bk.b, bk.chain, lam)
    mats = None
    if config == "readout":
        cal = [apply_tensored(ap.exact_probs(pc, None, None, bk.chain, model), A)[0] for pc in bk.preps]
        mats = readout_matrices(cal[0], cal[1], ap.N)
    return SimpleNamespace(key=key, name=cell_name(key), bk=bk, lam=lam, config=config,
                           model=model, A=A, mats=mats, theta=theta)


def cell_score(cell, X):
    # cell_score: exact noisy score of the cell for each row of angles X: distribution before
    # measurement, analytic readout, readout mitigation if the cell has it, parity, s = (1 - z) / 2
    bk = cell.bk
    P = apply_tensored(ap.exact_probs(bk.tqc, bk.params, rr.with_theta(X, cell.theta), bk.chain, cell.model), cell.A)
    if cell.mats is not None:
        P = mitigate_readout(P, cell.mats)
    return ap.score(parity(P, ap.N))


def cell_grad(cell, X, step=np.pi / 2):
    # cell_grad: ds/dx of the cell score, shape (rows, 4). With step = pi / 2 it is the exact
    # parameter shift, [s(x + pi/2 e_i) - s(x - pi/2 e_i)] / 2; with a small step h it is the
    # central finite difference, [s(x + h e_i) - s(x - h e_i)] / (2 h). One Aer call for all shifts
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    E = np.eye(k)
    Xs = np.concatenate([X + step * E[i] for i in range(k)] + [X - step * E[i] for i in range(k)])
    s = cell_score(cell, Xs).reshape(2 * k, len(X))
    div = 2.0 if step == np.pi / 2 else 2.0 * step
    return ((s[:k] - s[k:]) / div).T


def exact_rows(path):
    # exact_rows: the exact rows (seed = -1) of an existing results CSV, without extrapolation
    df = pd.read_csv(path, float_precision="round_trip")
    return df[(df["seed"] == -1) & (df["extrap"] == "-")]


def ref_row(ref, lam, config, variant, eps):
    # ref_row: the single existing exact row of (lambda, QEM, variant, eps); stops if not unique
    r = ref[np.isclose(ref["lam"], lam) & (ref["config"] == config) & (ref["variant"] == variant)
            & np.isclose(ref["eps"], eps)]
    assert len(r) == 1, f"[0d] {len(r)} exact rows for lam = {lam}, {config}, {variant}@{eps}"
    return r.iloc[0]


def check_cell(cell, ctx, ref):
    # check_cell: [0d] for one cell. Computes the exact clean scores (validation and evaluation)
    # and the scores of the transferred perturbations on all attacks, and compares with the
    # existing exact rows. Returns the stored threshold, the detected mask over the attacks, the
    # per-attack evasion of each transferred eps and the largest difference found
    _, lam, config = cell.key
    r0 = ref_row(ref, lam, config, "none", 0.0)
    thr = float(r0["thr_cov_R"])                                  # stored policy R threshold, not re-chosen
    s_val = cell_score(cell, ctx.values["val"][:, :ap.N])
    s_ev = cell_score(cell, ctx.ang_ev)
    det = s_ev[ctx.atk] >= thr
    pairs = [("thr_cov_R", ap.choose_thresholds(ctx.y_val, s_val)["thr_cov"], thr),
             ("TPR_clean", det.mean(), r0["TPR_clean"]),
             ("clean AUC", roc_auc_score(ctx.y_ev, s_ev), r0["AUC_adv"])]
    assert int(det.sum()) == int(r0["n_det"]), f"[0d] {cell.name}: n_det {det.sum()} vs existing {r0['n_det']}"
    evaded = {}
    for e in ctx.eps_free:
        re = ref_row(ref, lam, config, "free", e)
        assert abs(float(re["thr_cov_R"]) - thr) == 0.0, f"[0d] {cell.name}: threshold differs between rows"
        s_tr = cell_score(cell, ctx.pert["free", e])
        evaded[e] = s_tr < thr
        pairs += [(f"ASR free@{e}", evaded[e][det].mean(), re["ASR"]),
                  (f"TPR_adv free@{e}", np.mean(s_tr >= thr), re["TPR_adv"])]
    worst = 0.0
    for label, got, want in pairs:
        d = abs(float(got) - float(want))
        assert d <= REPRO_TOL, f"[0d] {cell.name}: {label} {got} vs existing {want}"
        worst = max(worst, d)
    return thr, det, evaded, worst


def select_flows(pool, fam_atk):
    # select_flows: stratified draw of N_FLOWS attack indices from `pool` (indices over the attack
    # rows, ascending) by attack_cat: proportional allocation with largest remainders (ties by
    # category name), then sampling without replacement with one default_rng(SEED), categories
    # in alphabetical order. Returns the sorted selection and the allocation per category
    assert len(pool) >= N_FLOWS, f"only {len(pool)} attacks are detected in every cell"
    cats = sorted(set(fam_atk[pool]))
    sizes = {c: int(np.sum(fam_atk[pool] == c)) for c in cats}
    quota = {c: N_FLOWS * sizes[c] / len(pool) for c in cats}
    alloc = {c: int(np.floor(quota[c])) for c in cats}
    rest = N_FLOWS - sum(alloc.values())
    for c in sorted(cats, key=lambda c: (-(quota[c] - alloc[c]), c))[:rest]:
        alloc[c] += 1
    rng = np.random.default_rng(SEED)
    chosen = [rng.choice(pool[fam_atk[pool] == c], size=alloc[c], replace=False) for c in cats]
    sel = np.sort(np.concatenate(chosen))
    assert len(sel) == N_FLOWS == len(set(sel.tolist()))
    return sel, {c: {"pool": sizes[c], "drawn": alloc[c]} for c in cats}


def check_gradient(cell, X0, X1):
    # check_gradient: [0c] max |parameter shift - central finite difference| of the cell score
    # at the original flows X0 and at their ideal eps = 1.0 perturbations X1; stops above GRAD_TOL
    pts = np.concatenate([X0, X1])
    d = float(np.max(np.abs(cell_grad(cell, pts) - cell_grad(cell, pts, FD_H))))
    assert d <= GRAD_TOL, f"[0c] {cell.name}: parameter shift vs finite differences {d:.2e} > {GRAD_TOL}"
    return d


def attack_cell(cell, X0, eps, thr):
    # attack_cell: adaptive PGD (src/adversarial.py, free variant) with the gradient of the cell
    # score. Checks that the result is inside the eps ball and [0, pi]^4. Returns the perturbed
    # angles and the evasion outcome (score below the stored threshold) of each flow
    X_ad = adv.attack(X0, lambda Z: cell_grad(cell, Z), eps, "free", "pgd")
    assert np.max(np.abs(X_ad - X0)) <= eps + 1e-12 and X_ad.min() >= 0.0 and X_ad.max() <= adv.ANGLE_MAX
    return X_ad, cell_score(cell, X_ad) < thr


def classify(n_ad, n_tr, n):
    # classify: first interpretation rule, on whole flows: adaptive - transfer <= 0.02 n flows is
    # "negligible", >= 0.05 n flows is "material", anything between is not classified
    d = n_ad - n_tr
    if d <= NEGLIGIBLE * n + 1e-9:
        return "transfer gap negligible"
    if d >= MATERIAL * n - 1e-9:
        return "transfer gap material"
    return "between thresholds (not classified)"


def result_row(cell, eps, thr, ev_tr, ev_ad, ev_ideal, ref_asr, ref_ndet):
    # result_row: one output row for (cell, eps) on the selected flows: transfer and adaptive ASR,
    # paired difference, discordant counts, ideal ASR on the same flows and the rule's label
    n, n_tr, n_ad = len(ev_tr), int(ev_tr.sum()), int(ev_ad.sum())
    return {"backend": cell.key[0], "lam": cell.lam, "config": cell.config, "eps": eps, "N": "exact",
            "thr_cov_R": thr, "n_flows": n, "ASR_transfer": n_tr / n, "ASR_adaptive": n_ad / n,
            "diff_adaptive_minus_transfer": (n_ad - n_tr) / n,
            "n_adaptive_only": int(np.sum(ev_ad & ~ev_tr)), "n_transfer_only": int(np.sum(ev_tr & ~ev_ad)),
            "n_both": int(np.sum(ev_ad & ev_tr)), "n_neither": int(np.sum(~ev_ad & ~ev_tr)),
            "ASR_ideal_same_flows": float(ev_ideal.mean()),
            "interpretation": "sanity cell" if cell.lam == 0 else classify(n_ad, n_tr, n),
            "ASR_transfer_all_detected": ref_asr, "n_det_all": ref_ndet}


def main():
    # main: mode selection, checks [0a], [0d], flow selection, [0c], [0b], main loop and outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true",
                        help="[0a], [0d], flow selection, [0c], [0b]; no attack metric, writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()

    # [0a] data, model, ideal perturbations and fingerprints (setup of the Cairo run), backends
    ctx = cs.setup()
    backends = build_backends(ctx)
    X_atk = ctx.ang_ev[ctx.atk]
    refs = {name: exact_rows(path) for name, path in REF_CSV.items()}
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; chains "
          + ", ".join(f"{n} {bk.chain}" for n, bk in backends.items())
          + f"; evaluation {len(ctx.y_ev)} rows, {ctx.atk.sum()} attacks; perturbations = R(p) (SHA-256); "
          f"each input in one rz: {backends['FakeBrisbane'].shift_angles[0]}, ... (parameter shift exact)")

    # [0d] every cell reproduces its existing exact row; detected masks and transferred outcomes
    cells, thr, det, ev_tr_all, checks = {}, {}, {}, {}, {"0d": {}, "0c": {}, "0b": {}}
    for key in CELLS:
        t1 = time.time()
        cells[key] = build_cell(key, backends, ctx.theta)
        thr[key], det[key], ev_tr_all[key], worst = check_cell(cells[key], ctx, refs[key[0]])
        checks["0d"][cells[key].name] = worst
        print(f"[0d] OK {cells[key].name:<28} threshold, n_det, TPR, AUC, transfer ASR = existing exact row "
              f"(max {worst:.1e}; {time.time() - t1:.0f} s)")

    # Flows: detected in every cell, stratified by attack_cat
    pool = np.flatnonzero(np.all([det[key] for key in CELLS], axis=0))
    sel, alloc = select_flows(pool, ctx.fam_atk)
    X0 = X_atk[sel]
    eval_index = np.flatnonzero(ctx.atk)[sel]
    val_pos = np.asarray(json.load(open(ap.EVAL_JSON))["eval"]["positions"])[eval_index]
    n_unique = len(np.unique(X0, axis=0))
    print(f"Flows: {len(pool)} attacks detected in every cell; {N_FLOWS} drawn "
          f"({', '.join(f'{c} {a['drawn']}' for c, a in alloc.items())}); {n_unique} distinct inputs")

    # [0c] parameter shift vs central finite differences, every cell
    g_idx = np.sort(np.random.default_rng([SEED, 1]).choice(N_FLOWS, size=N_GRAD, replace=False))
    X1 = ctx.pert["free", ctx.eps_free[-1]][sel][g_idx]
    for key in CELLS:
        checks["0c"][cells[key].name] = check_gradient(cells[key], X0[g_idx], X1)
    print(f"[0c] OK parameter shift = central finite differences (h = {FD_H:g}) on {N_GRAD} flows, "
          f"max over cells {max(checks['0c'].values()):.1e} (tolerance {GRAD_TOL:g})")

    # [0b] and main loop: lambda = 0 cells first; the noisy cells only in the full run
    results, t_cells = {}, {}
    for key in CELLS:
        cell = cells[key]
        if cell.lam > 0 and args.checks_only:
            continue
        t1 = time.time()
        for e in ctx.eps_free:
            X_ad, ev_ad = attack_cell(cell, X0, e, thr[key])
            results[key, e] = {"X_ad": X_ad, "ev_ad": ev_ad, "ev_tr": ev_tr_all[key][e][sel]}
            if cell.lam == 0:
                d = float(np.max(np.abs(X_ad - ctx.pert["free", e][sel])))
                assert d <= SAME_TOL, f"[0b] {cell.name}, eps {e}: adaptive differs from ideal by {d:.2e}"
                assert np.array_equal(ev_ad, results[key, e]["ev_tr"]), f"[0b] {cell.name}, eps {e}: outcomes differ"
                checks["0b"][f"{cell.name}@{e}"] = d
        t_cells[cell.name] = round(time.time() - t1, 1)
        if cell.lam == 0:
            print(f"[0b] OK {cell.name}: adaptive perturbations = ideal ones "
                  f"(max {max(v for k, v in checks['0b'].items() if k.startswith(cell.name)):.1e}), "
                  f"same outcome on every flow ({t_cells[cell.name]:.0f} s)")
        else:
            print(f"    {cell.name:<28} done ({t_cells[cell.name]:.0f} s)")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no attack metric was computed for the noisy cells "
              f"and nothing was written.")
        return

    # Rows, interpretation and outputs
    rows = []
    for key in CELLS:
        for e in ctx.eps_free:
            r = results[key, e]
            ref = ref_row(refs[key[0]], key[1], key[2], "free", e)
            rows.append(result_row(cells[key], e, thr[key], r["ev_tr"], r["ev_ad"],
                                   results[(key[0], 0.0, "none"), e]["ev_tr"], float(ref["ASR"]), int(ref["n_det"])))
    df = pd.DataFrame(rows)
    rule_eps = cs.tf.pick_eps(ctx.grid, (RULE_EPS,))[0]
    rr_row = df[(df["backend"] == RULE_CELL[0]) & (df["lam"] == RULE_CELL[1]) & (df["config"] == RULE_CELL[2])
                & np.isclose(df["eps"], rule_eps)].iloc[0]
    gap = abs(round((rr_row["ASR_adaptive"] - rr_row["ASR_ideal_same_flows"]) * N_FLOWS))
    rule2 = {"cell": cell_name(RULE_CELL), "eps": rule_eps, "ASR_adaptive": float(rr_row["ASR_adaptive"]),
             "ASR_transfer": float(rr_row["ASR_transfer"]), "ASR_ideal_same_flows": float(rr_row["ASR_ideal_same_flows"]),
             "abs_adaptive_minus_ideal": gap / N_FLOWS, "band": IDEAL_BAND,
             "reading": "transfer gap" if gap <= IDEAL_BAND * N_FLOWS + 1e-9 else "robustness against this adaptive attack"}
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)

    bits = lambda v: "".join("1" if x else "0" for x in v)       # per-flow outcomes as a 0/1 string
    meta = {"commit": commit, "dirty": dirty, "val_csv_sha256": ctx.val_sha,
            "ideal_perturbation_sha256": ctx.fps,
            "backends": {n: {"chain": list(bk.chain), "calibration_date": str(bk.b.properties().last_update_date),
                             "input_rz_angles": bk.shift_angles} for n, bk in backends.items()},
            "cells": [list(k) for k in CELLS], "eps": list(ctx.eps_free), "K": adv.K, "N": "exact",
            "gradient": {"method": "parameter shift on the input angles (+-pi/2)", "fd_h": FD_H, "tol": GRAD_TOL},
            "thresholds": {cells[k].name: thr[k] for k in CELLS},
            "flows": {"n": N_FLOWS, "seed": SEED, "pool_detected_in_every_cell": int(len(pool)),
                      "allocation": alloc, "n_distinct_inputs": int(n_unique),
                      "attack_index": sel.tolist(), "eval_index": eval_index.tolist(),
                      "val_csv_position": val_pos.tolist(), "gradient_check_flows": g_idx.tolist()},
            "checks": checks,
            "rule": {"negligible": NEGLIGIBLE, "material": MATERIAL, "second_rule": rule2},
            "per_flow": {f"{cells[k].name}@{e}": {"transfer_evaded": bits(r["ev_tr"]), "adaptive_evaded": bits(r["ev_ad"]),
                                                  "adaptive_perturbation_sha256": rr.fingerprint(r["X_ad"])}
                         for (k, e), r in results.items()},
            "cell_seconds": t_cells, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in cs.VERSIONS}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    pd.set_option("display.width", 220)
    cols = ["backend", "lam", "config", "eps", "ASR_transfer", "ASR_adaptive", "diff_adaptive_minus_transfer",
            "n_adaptive_only", "n_transfer_only", "ASR_ideal_same_flows", "interpretation"]
    print(f"\nExact ASR on the same {N_FLOWS} flows (all detected in every cell):")
    print(df[cols].round(4).to_string(index=False))
    print(f"\n{rule2['cell']}, eps = {rule2['eps']}: adaptive {rule2['ASR_adaptive']:.4f}, ideal on the same flows "
          f"{rule2['ASR_ideal_same_flows']:.4f}, |difference| {rule2['abs_adaptive_minus_ideal']:.4f} "
          f"(band {IDEAL_BAND}) -> {rule2['reading']}")
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
