"""Stronger adaptive attack (random restarts, more steps): is the adaptive result attack weakness?

scripts/run_adaptive_attack.py found, at eps = 0.372 and on the same 300 flows, an adaptive ASR
below the ideal one in FakeCairoV2 lambda = 16 readout and in FakeBrisbane lambda = 16 none.
That attack has a single start and 20 steps (audit finding 20). Before this is read as
robustness, this script repeats it with a stronger attack, applied identically to the noisy
cells and to the noiseless reference. It imports the existing pipeline unchanged
(scripts/run_adaptive_attack.py and, through it, src/ and the earlier run scripts).

Protocol, fixed and versioned before any result is seen:
  - Flows: the same 300 attacks, read from results/adaptive_attack_run.json (flows.attack_index,
    positions over the attack rows of the evaluation set). Not redrawn.
  - eps = 0.372 only (the eps grid value), free variant. Exact expectation values (N = inf).
  - Thresholds: the stored policy R thresholds of the exact rows (r_of_p_seeds.csv,
    cairo_sensitivity_seeds.csv), not re-chosen; they must equal those stored by
    run_adaptive_attack.
  - Cells: FakeCairoV2 lambda = 0 none (reference), FakeCairoV2 lambda = 16 readout,
    FakeBrisbane lambda = 16 none.
  - Stronger attack, the same in every cell, the reference included: 5 starts per flow, the
    original flow plus 4 random starts. Random start = original flow + uniform(-eps, eps) in
    each angle, then projected to [0, pi]^4 (so it is inside the feasible box of
    src/adversarial.py); drawn once with np.random.default_rng(42), shape (4, 300, 4), and used
    unchanged in every cell. From each start, 50 sign steps of size 2.5 * eps / 50 with the
    update and projection of src/adversarial.py (x <- clip(x - alpha sign(ds/dx), lo, hi)),
    and the adaptive gradient of that cell (exact parameter shift of run_adaptive_attack).
    The outcome of a start is that of its final point (step 50). A flow counts as evaded if
    any of its 5 starts evades (score < threshold of the cell).
  - Report per cell: ASR_strong; ASR_weak, read from run_adaptive_attack (20 steps, 1 start);
    gain = ASR_strong - ASR_weak; gap = ASR_strong(reference) - ASR_strong(cell). Also, as
    description only: the ASR of the original start alone with 50 steps and of each random start.
  - Rule, fixed now, per noisy cell: gap >= 0.05 -> "effect survives the stronger attack";
    gap <= 0.02 -> "effect was attack weakness"; in between -> "not classified".
    With 300 flows the limits are whole flows: 0.02 = 6 flows, 0.05 = 15 flows.

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree; evaluation set, chains and ideal perturbation fingerprints as in
       run_adaptive_attack (setup of run_cairo_sensitivity.py); val.csv SHA-256 and ideal
       fingerprints equal to those stored in results/adaptive_attack_run.json; stored
       thresholds equal to the exact rows; structure condition of the parameter shift; the 300
       flows are detected (clean exact score >= threshold) in each of the three cells
  [0b] with 1 start (the original flow) and 20 steps, the loop of this script reproduces
       run_adaptive_attack in each cell: same SHA-256 fingerprint of the perturbation and the
       same evasion outcome on every flow
  [0c] after the main loop: ASR_strong >= ASR_weak in every cell (the strong attack is not
       guaranteed to contain the weak one, because the step size differs; if it fails, both
       values are printed and no output is written)

Mode that writes nothing to results/, prints no new attack metric and may run with a dirty tree:
  --checks-only  [0a] and [0b]

Outputs: results/adaptive_restarts.csv (one row per cell),
         results/adaptive_restarts_run.json (commit, versions, fingerprints, checks, per-flow
         outcomes of every start, rule).
"""

import argparse
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from scripts import run_adaptive_attack as aa
from scripts import run_a_of_p as ap
from scripts import run_cairo_sensitivity as cs
from scripts import run_r_of_p as rr
from src import adversarial as adv

SEED = 42
REFERENCE = ("FakeCairoV2", 0.0, "none")
CELLS = (REFERENCE, ("FakeCairoV2", 16.0, "readout"), ("FakeBrisbane", 16.0, "none"))
EPS_TARGET = 0.372
N_RANDOM = 4                                   # random starts, plus the original flow
STEPS = 50
WEAK_STEPS = adv.K                             # 20: run_adaptive_attack, reproduced in [0b]
SURVIVES, WEAKNESS = 0.05, 0.02
PREV_JSON = aa.OUT_JSON                        # results/adaptive_attack_run.json
OUT_CSV = "results/adaptive_restarts.csv"
OUT_JSON = "results/adaptive_restarts_run.json"


def pgd_from(cell, start, x0, eps, steps):
    # pgd_from: the PGD loop of src/adversarial.py (sign step of 2.5 eps / steps that lowers the
    # score, projection to the eps ball around x0 and to [0, pi]^4), started at `start` and
    # with the adaptive gradient of the cell. With start = x0 it is adv.pgd (checked in [0b])
    lo, hi = adv.feasible_box(x0, eps, None)
    alpha = 2.5 * eps / steps
    x = np.clip(np.asarray(start, dtype=float), lo, hi)
    for _ in range(steps):
        x = np.clip(x - alpha * np.sign(aa.cell_grad(cell, x)), lo, hi)
    return x


def random_starts(x0, eps):
    # random_starts: N_RANDOM starts per flow, x0 + uniform(-eps, eps) per angle, projected to
    # [0, pi]^4; one generator with SEED, shape (N_RANDOM, flows, 4); the same in every cell
    rng = np.random.default_rng(SEED)
    u = rng.uniform(-eps, eps, size=(N_RANDOM,) + x0.shape)
    lo, hi = adv.feasible_box(x0, eps, None)
    return np.clip(x0[None, :, :] + u, lo, hi)


def bits(v):
    # bits: boolean vector -> string of 0/1 (per-flow outcomes in the JSON)
    return "".join("1" if x else "0" for x in v)


def from_bits(s):
    # from_bits: string of 0/1 -> boolean vector (per-flow outcomes read from the previous JSON)
    return np.array([c == "1" for c in s])


def strong_attack(cell, x0, starts, eps, thr):
    # strong_attack: PGD with STEPS steps from the original flow and from every random start, all
    # starts in one batch (rows are independent). Returns the evasion outcome per start, shape
    # (1 + N_RANDOM, flows), row 0 = original start, and the fingerprint of the final points
    n = len(x0)
    all_starts = np.concatenate([x0[None, :, :], starts]).reshape(-1, x0.shape[1])
    base = np.tile(x0, (1 + len(starts), 1))
    x = pgd_from(cell, all_starts, base, eps, STEPS)
    assert np.max(np.abs(x - base)) <= eps + 1e-12 and x.min() >= 0.0 and x.max() <= adv.ANGLE_MAX
    evaded = (aa.cell_score(cell, x) < thr).reshape(1 + len(starts), n)
    return evaded, rr.fingerprint(x)


def classify(n_ref, n_cell, n):
    # classify: the rule on whole flows: gap = strong ASR of the reference - strong ASR of the
    # cell; >= 0.05 n flows survives, <= 0.02 n flows was attack weakness, between: not classified
    gap = n_ref - n_cell
    if gap >= SURVIVES * n - 1e-9:
        return "effect survives the stronger attack"
    if gap <= WEAKNESS * n + 1e-9:
        return "effect was attack weakness"
    return "not classified"


def main():
    # main: mode selection, checks [0a] and [0b], main loop, check [0c], rule and outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a] and [0b]; no new metric, writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()

    # [0a] data, model, fingerprints, backends, previous run, thresholds, flows detected
    ctx = cs.setup()
    backends = aa.build_backends(ctx)
    prev = json.load(open(PREV_JSON))
    assert prev["val_csv_sha256"] == ctx.val_sha, "[0a] val.csv differs from the run of run_adaptive_attack"
    assert prev["ideal_perturbation_sha256"] == ctx.fps, "[0a] ideal perturbations differ from run_adaptive_attack"
    eps = cs.tf.pick_eps(ctx.grid, (EPS_TARGET,))[0]
    sel = np.asarray(prev["flows"]["attack_index"])
    X0 = ctx.ang_ev[ctx.atk][sel]
    assert len(sel) == prev["flows"]["n"] == len(set(sel.tolist())), "[0a] stored flow positions are not valid"
    n = len(sel)
    cells, thr, weak = {}, {}, {}
    for key in CELLS:
        cells[key] = aa.build_cell(key, backends, ctx.theta)
        name = cells[key].name
        row = aa.ref_row(aa.exact_rows(aa.REF_CSV[key[0]]), key[1], key[2], "free", eps)
        thr[key] = float(row["thr_cov_R"])
        assert thr[key] == prev["thresholds"][name], f"[0a] {name}: threshold differs from run_adaptive_attack"
        assert np.all(aa.cell_score(cells[key], X0) >= thr[key]), f"[0a] {name}: a selected flow is not detected"
        weak[key] = prev["per_flow"][f"{name}@{eps}"]
    starts = random_starts(X0, eps)
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; previous run at commit {prev['commit']}; "
          f"{n} flows, all detected in the {len(CELLS)} cells; eps = {eps}; stored thresholds = exact rows; "
          f"{N_RANDOM} random starts + original, {STEPS} steps")

    # [0b] one start and 20 steps reproduce run_adaptive_attack on every flow
    for key in CELLS:
        t1 = time.time()
        x = pgd_from(cells[key], X0, X0, eps, WEAK_STEPS)
        same_x = rr.fingerprint(x) == weak[key]["adaptive_perturbation_sha256"]
        same_ev = np.array_equal(aa.cell_score(cells[key], x) < thr[key], from_bits(weak[key]["adaptive_evaded"]))
        assert same_x and same_ev, f"[0b] {cells[key].name}: perturbation equal {same_x}, outcomes equal {same_ev}"
        print(f"[0b] OK {cells[key].name:<28} 1 start, {WEAK_STEPS} steps = run_adaptive_attack "
              f"(fingerprint and outcome of every flow; {time.time() - t1:.0f} s)")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no new attack metric was computed and nothing was written.")
        return

    # Main loop: strong attack in every cell
    res, t_cells = {}, {}
    for key in CELLS:
        t1 = time.time()
        evaded, fp = strong_attack(cells[key], X0, starts, eps, thr[key])
        res[key] = {"evaded": evaded, "fp": fp, "any": evaded.any(axis=0)}
        t_cells[cells[key].name] = round(time.time() - t1, 1)
        print(f"    {cells[key].name:<28} done ({t_cells[cells[key].name]:.0f} s)")

    # [0c] strong ASR >= weak ASR in every cell
    n_weak = {key: int(from_bits(weak[key]["adaptive_evaded"]).sum()) for key in CELLS}
    n_strong = {key: int(res[key]["any"].sum()) for key in CELLS}
    for key in CELLS:
        if n_strong[key] < n_weak[key]:
            sys.exit(f"[0c] FAILED {cells[key].name}: strong ASR {n_strong[key] / n:.4f} < weak ASR "
                     f"{n_weak[key] / n:.4f}; nothing was written.")
    print("[0c] OK strong ASR >= weak ASR in every cell")

    # Rows, rule and outputs
    rows = []
    for key in CELLS:
        ev = res[key]["evaded"]
        weak_ev = from_bits(weak[key]["adaptive_evaded"])
        row = {"backend": key[0], "lam": key[1], "config": key[2], "eps": eps, "N": "exact", "thr_cov_R": thr[key],
               "n_flows": n, "starts": 1 + N_RANDOM, "steps": STEPS,
               "ASR_strong": n_strong[key] / n, "ASR_weak": n_weak[key] / n,
               "gain": (n_strong[key] - n_weak[key]) / n,
               "gap_reference_minus_cell": (n_strong[REFERENCE] - n_strong[key]) / n,
               "n_strong_only": int(np.sum(res[key]["any"] & ~weak_ev)),
               "n_weak_only": int(np.sum(weak_ev & ~res[key]["any"])),
               "ASR_start0_only": float(ev[0].mean()),
               **{f"ASR_random{j}_only": float(ev[j].mean()) for j in range(1, 1 + N_RANDOM)},
               "interpretation": "reference" if key == REFERENCE else classify(n_strong[REFERENCE], n_strong[key], n)}
        rows.append(row)
    df = pd.DataFrame(rows)
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    meta = {"commit": commit, "dirty": dirty, "previous_run_commit": prev["commit"],
            "val_csv_sha256": ctx.val_sha, "ideal_perturbation_sha256": ctx.fps,
            "backends": {nm: {"chain": list(bk.chain), "input_rz_angles": bk.shift_angles} for nm, bk in backends.items()},
            "cells": [list(k) for k in CELLS], "reference": list(REFERENCE), "eps": eps, "N": "exact",
            "attack": {"starts": 1 + N_RANDOM, "random_starts": N_RANDOM, "steps": STEPS, "seed": SEED,
                       "step_size": 2.5 * eps / STEPS, "random_starts_sha256": rr.fingerprint(starts)},
            "thresholds": {cells[k].name: thr[k] for k in CELLS},
            "flows": {"n": n, "attack_index": sel.tolist(), "source": PREV_JSON},
            "checks": {"0b": "1 start, 20 steps: fingerprint and per-flow outcomes equal to run_adaptive_attack",
                       "0c": {cells[k].name: {"n_strong": n_strong[k], "n_weak": n_weak[k]} for k in CELLS}},
            "rule": {"survives": SURVIVES, "weakness": WEAKNESS,
                     "labels": {cells[k].name: r["interpretation"] for k, r in zip(CELLS, rows)}},
            "per_flow": {cells[k].name: {"strong_evaded": bits(res[k]["any"]),
                                         "evaded_by_start": [bits(v) for v in res[k]["evaded"]],
                                         "final_points_sha256": res[k]["fp"]} for k in CELLS},
            "cell_seconds": t_cells, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in cs.VERSIONS}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    pd.set_option("display.width", 220)
    cols = ["backend", "lam", "config", "ASR_strong", "ASR_weak", "gain", "gap_reference_minus_cell",
            "ASR_start0_only", "interpretation"]
    print(f"\nExact ASR at eps = {eps} on the same {n} flows ({1 + N_RANDOM} starts, {STEPS} steps):")
    print(df[cols].round(4).to_string(index=False))
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
