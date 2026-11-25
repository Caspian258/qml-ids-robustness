"""Effective sample size of the 4-angle input (post-hoc analysis, docs/AUDIT.md finding 13).

This analysis was added after all experiments were finished and after their results were seen.
It does not change any reported rate. It measures how much the repeated 4-angle input vectors
shrink the effective number of independent flows, and recomputes the Wilson intervals of the
Table II cells with that effective n.

Why: rows with the same 4-angle vector get the same exact score and the same perturbation, so
in exact cells they always share one outcome. A rate over n rows that fall into groups of sizes
m_i has variance larger by the design factor sum(m_i^2) / n, so the effective sample size is
n_eff = n^2 / sum(m_i^2) (Kish, for outcomes fixed by the input).

Sets: the evaluation set (models/vqc_eval_split.json, 5,000 rows) and the test subsample
(models/vqc_input.json, 10,000 rows). Inputs are loaded with the existing loaders, which check
the SHA-256, size and prevalence of each subset.

Populations, each grouped by identical 4-angle vector (exact float equality):
  - detected_vqc: attacks detected by the ideal VQC (L = 1, seed 42, lambda = 0, exact values)
    at its coverage threshold (models/vqc/vqc_L1_seed42.json). This is the ASR denominator.
  - normal: all normal flows (FPR denominator).
  - all_attacks: all attack flows (TPR denominator).
  - detected_logreg, detected_rf (evaluation set only): attacks detected by the logistic
    regression and the random forest (seed 42, same 2,000 training rows, own coverage threshold
    chosen on the validation subsample), rebuilt exactly as in scripts/classical_control.py.
    Needed because each Table II cell uses the model's own detected attacks.
For each population: n, number of distinct vectors, largest group, sum(m_i^2), n_eff and the
design factor n / n_eff. Check: n equals the stored detected counts.

Mixed-label error floor (AUDIT pass 1, check 4): over all rows of the set, groups whose rows
carry both labels. Every model on these 4 inputs gives all rows of a group the same score, so at
any threshold at least the minority-label rows of each such group are misclassified. Reported:
number of mixed groups, rows in them, and the floor = sum over groups of the minority count.

Table II cells (evaluation set), read from results/wilson_intervals.csv (no rate is recomputed):
attack B at eps = 1 for VQC, logistic regression and RF (classical_control, population own,
exhaustive search), the RF union lower bound (rf_feasible_breakdown, ASRcum_B_union), and the
free attack at eps = 0.372 and 1.0, lambda = 0, exact values (r_of_p_seeds, config none). The
Wilson interval is recomputed with k_eff = rate * n_eff and n_eff of the matching population.
The design factor applies exactly to exact cells; it is used here as an approximation, since
outcomes are fixed per vector only before the attack, and perturbed copies of one vector also
share one outcome in exact cells.

Distinct-vector sensitivity (same Table II cells): each group of identical 4-vectors in the
cell's population counts once. The per-row outcomes are rebuilt with the same attack code as the
original scripts (classical_control.exhaustive_min, adversarial.attack with PGD, and the union of
rf_feasible_breakdown.py over the eps grid) and the script stops unless the row-level rate equals
the stored rate exactly (same number of evaded rows). A group is evaded if a strict majority of
its rows is evaded; in exact cells the outcome should be the same for every row of a group, and
the number of groups with mixed outcomes is reported. Wilson with n = number of groups. Also
reported: whether the largest attack group, the Generic vector (0.333, 0, 0, 0), is evaded.

Outputs: results/effective_sample_size.csv (one row per set and population, then one row per
Table II cell). The printed log is saved by the caller with tee.
Run from the repository root: python -u -m scripts.effective_sample_size
"""

import argparse
import json

import numpy as np
import pandas as pd

from scripts import classical_control as cc
from scripts import eps_diagnostic as diag
from scripts import rf_feasible_breakdown as rfb
from scripts import run_a_of_p as ap
from scripts import run_test_final as tf
from scripts.check_vqc_noise import MODEL_JSON
from scripts.run_vqc_val import INPUT_JSON, evaluate, git_state, load_subset
from scripts.wilson_intervals import wilson
from src import adversarial as adv
from src.classical_baseline import build_models
from src.quantum_classifier import VQC

SEED = 42
OUT_CSV = "results/effective_sample_size.csv"
WILSON_CSV = "results/wilson_intervals.csv"
CC_JSON = "results/classical_control.json"
R_CSV = "results/r_of_p_seeds.csv"
TEST_CSV = "results/test_final_seeds.csv"
GENERIC_VEC = (0.333, 0.0, 0.0, 0.0)  # largest group of identical attack vectors (all Generic), 3 decimals


def group_stats(X):
    # group_stats: group the rows of X by identical vector and return the size statistics
    n = len(X)
    if n == 0:
        return dict(n=0, n_groups=0, max_group=0, sum_m2=0, n_eff=np.nan, design_factor=np.nan)
    _, counts = np.unique(X, axis=0, return_counts=True)
    s2 = int(np.sum(counts.astype(np.int64) ** 2))
    n_eff = n * n / s2
    return dict(n=n, n_groups=int(len(counts)), max_group=int(counts.max()), sum_m2=s2,
                n_eff=n_eff, design_factor=n / n_eff)


def mixed_label_floor(X, y):
    # mixed_label_floor: groups of identical vectors that hold both labels; the floor is the sum of
    # the minority-label counts, a lower bound on errors at any threshold for any 4-input model
    _, inv = np.unique(X, axis=0, return_inverse=True)
    inv = inv.ravel()
    pos = np.bincount(inv, weights=(y == 1).astype(float)).astype(int)
    tot = np.bincount(inv)
    neg = tot - pos
    mixed = (pos > 0) & (neg > 0)
    return dict(mixed_groups=int(mixed.sum()), rows_in_mixed=int(tot[mixed].sum()),
                error_floor=int(np.minimum(pos, neg)[mixed].sum()), n_rows=int(len(y)))


def load_sets(spec):
    # load_sets: angles and labels of the evaluation set and the test subsample (checked loaders)
    X_ev, y_ev, _ = ap.load_eval_set()
    X_te, y_te, _ = tf.load_test(spec)
    return {"eval": (X_ev, y_ev), "test": (X_te, y_te)}


def classical_scores(spec):
    # classical_scores: logistic regression and RF of classical_control.py (seed 42, same 2,000 rows),
    # with the coverage threshold chosen on the validation subsample
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    models = build_models(SEED)
    out = {}
    for name in ("logreg", "rf"):
        clf = models[name].fit(X_tr, y_tr)
        thr = evaluate(y_va, clf.predict_proba(X_va)[:, 1])["thr_cov"]
        out[name] = (lambda Z, c=clf: c.predict_proba(Z)[:, 1], thr)
    return out


def table2_cells(pop):
    # table2_cells: Table II rows of wilson_intervals.csv with Wilson recomputed at n_eff
    w = pd.read_csv(WILSON_CSV, dtype={"commit": str, "N": str})
    w = w[(w["set"] == "eval") & (w["N_kind"] == "exact")]
    picks = []
    for model in ("vqc", "logreg", "rf"):
        picks.append((f"B eps=1 {model}", f"detected_{model}",
                      w[(w["source"] == "classical_control") & (w["model"] == model) & (w["variant"] == "B")
                        & (w["population"] == "own") & (w["method"] == "exhaustive") & np.isclose(w["eps"], 1.0)]))
    picks.append(("B eps=1 rf union (lower bound)", "detected_rf",
                  w[(w["source"] == "rf_feasible_breakdown") & (w["metric"] == "ASRcum_B_union")
                    & np.isclose(w["eps"], 1.0)]))
    for eps in (0.372, 1.0):
        picks.append((f"free eps={eps:g} vqc lambda=0", "detected_vqc",
                      w[(w["source"] == "r_of_p_seeds") & (w["variant"] == "free") & (w["lam"] == 0)
                        & (w["config"] == "none") & np.isclose(w["eps"], eps)]))
    rows = []
    for cell, pop_name, d in picks:
        assert len(d) == 1, f"{cell}: expected one row in {WILSON_CSV}, found {len(d)}"
        r = d.iloc[0]
        p = pop[("eval", pop_name)]
        assert int(round(r["n"])) == p["n"], f"{cell}: n = {r['n']} in {WILSON_CSV}, population has {p['n']}"
        lo, hi = wilson(r["rate"] * p["n_eff"], p["n_eff"])
        rows.append(dict(kind="table2_cell", set="eval", population=pop_name, cell=cell,
                         source=r["source"], rate=r["rate"], n=p["n"], n_eff=p["n_eff"],
                         design_factor=p["design_factor"], wilson_lo=r["wilson_lo"], wilson_hi=r["wilson_hi"],
                         wilson_lo_eff=float(lo), wilson_hi_eff=float(hi)))
    return rows


def rf_union_cum(X0, score, thr, grid):
    # rf_union_cum: per-row evasion of the RF union lower bound of rf_feasible_breakdown.py
    # (G = 21 and G = 41 grids, sbytes-only and tcprtt-only scans), accumulated over eps <= max(grid)
    js, jt = adv.COLUMNS.index("sbytes"), adv.COLUMNS.index("tcprtt")
    cum = np.zeros(len(X0), dtype=bool)
    for eps in grid:
        lo, hi = adv.feasible_box(X0, eps, adv.get_constraint("B"))
        ev_s = (rfb.scan_1d(X0, score, lo, hi, js)[1] < thr).any(axis=1)
        ev_t = (rfb.scan_1d(X0, score, lo, hi, jt)[1] < thr).any(axis=1)
        b21 = cc.exhaustive_min(X0, score, eps, "B", g=21) < thr
        b41 = cc.exhaustive_min(X0, score, eps, "B", g=rfb.G2) < thr
        cum |= b21 | b41 | ev_s | ev_t
    return cum


def row_outcomes(X, y, vqc_score, vqc_grad, vqc_thr, cls):
    # row_outcomes: per-row evasion vector of every Table II cell on its own detected population
    grid = [e for e in json.load(open(diag.OUT_JSON))["grid"] if e > 0]
    pops = {"vqc": (vqc_score, vqc_thr), **cls}
    X0 = {m: X[(y == 1) & (f(X) >= t)] for m, (f, t) in pops.items()}
    out = {}
    for m, (f, t) in pops.items():
        out[f"B eps=1 {m}"] = (X0[m], cc.exhaustive_min(X0[m], f, 1.0, "B") < t)
        print(f"  rebuilt: B eps=1 {m}")
    f, t = pops["rf"]
    out["B eps=1 rf union (lower bound)"] = (X0["rf"], rf_union_cum(X0["rf"], f, t, grid))
    print("  rebuilt: B eps=1 rf union")
    for eps in (0.372, 1.0):
        Xp = adv.attack(X0["vqc"], vqc_grad, eps, "free", "pgd")
        out[f"free eps={eps:g} vqc lambda=0"] = (X0["vqc"], vqc_score(Xp) < vqc_thr)
        print(f"  rebuilt: free eps={eps:g} vqc")
    return out


def distinct_rate(X0, evaded, generic):
    # distinct_rate: rate over groups of identical vectors (strict majority rule), mixed-outcome
    # groups, Wilson with n = number of groups, and the outcome of the Generic group if present
    _, inv = np.unique(X0, axis=0, return_inverse=True)
    inv = inv.ravel()
    frac = np.bincount(inv, weights=evaded.astype(float)) / np.bincount(inv)
    g_ev = frac > 0.5
    n_g, k_g = len(frac), int(g_ev.sum())
    lo, hi = wilson(k_g, n_g)
    in_g = np.all(np.isclose(X0, generic, rtol=0, atol=1e-12), axis=1)
    gen = "absent" if not in_g.any() else ("evaded" if evaded[in_g].mean() > 0.5 else "not evaded")
    return dict(n_groups=n_g, k_groups=k_g, rate_groups=k_g / n_g, mixed_outcome_groups=int(((frac > 0) & (frac < 1)).sum()),
                wilson_lo_groups=float(lo), wilson_hi_groups=float(hi), generic_group=gen,
                generic_rows=int(in_g.sum()))


def find_generic(X, y):
    # find_generic: exact vector of the largest group of identical attack rows; checks that it is
    # the Generic vector (0.333, 0, 0, 0) quoted in the paper
    u, c = np.unique(X[y == 1], axis=0, return_counts=True)
    v = u[np.argmax(c)]
    assert np.allclose(np.round(v, 3), GENERIC_VEC), f"largest attack group is {v}, not {GENERIC_VEC}"
    return v


def main():
    # main: group each population, compute the floor and the Table II intervals, print and save
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true", help="debugging; prints only, writes nothing")
    args = parser.parse_args()
    commit, dirty = git_state()
    if dirty and not args.allow_dirty:
        raise SystemExit("[0a] git tree has changes: commit the script before running it")
    print(f"[0a] commit {commit}, tree {'dirty (nothing will be written)' if dirty else 'clean'}")

    spec = json.load(open(INPUT_JSON))
    sets = load_sets(spec)
    info = json.load(open(MODEL_JSON))
    vqc_score, vqc_grad = adv.make_score_grad(VQC(n_qubits=4, reps=info["L"]), np.array(info["theta"]))
    cls = classical_scores(spec)
    cc = json.load(open(CC_JSON))["n_detected"]["eval"]
    r = pd.read_csv(R_CSV)
    t = pd.read_csv(TEST_CSV)
    expected = {("eval", "detected_vqc"): int(r[(r["seed"] < 0) & (r["lam"] == 0)]["n_det"].iloc[0]),
                ("test", "detected_vqc"): int(t[(t["seed"] < 0) & (t["lam"] == 0)]["n_det"].iloc[0]),
                ("eval", "detected_logreg"): cc["logreg"], ("eval", "detected_rf"): cc["rf"]}

    rows, pop = [], {}
    for set_name, (X, y) in sets.items():
        masks = {"detected_vqc": (y == 1) & (vqc_score(X) >= info["thr_cov"]),
                 "normal": y == 0, "all_attacks": y == 1}
        if set_name == "eval":
            for name, (score, thr) in cls.items():
                masks[f"detected_{name}"] = (y == 1) & (score(X) >= thr)
        for name, m in masks.items():
            st = group_stats(X[m])
            if (set_name, name) in expected:
                assert st["n"] == expected[(set_name, name)], \
                    f"[check] {set_name} {name}: n = {st['n']}, stored {expected[(set_name, name)]}"
            pop[(set_name, name)] = st
            rows.append(dict(kind="population", set=set_name, population=name, **st))
        fl = mixed_label_floor(X, y)
        rows.append(dict(kind="mixed_label_floor", set=set_name, population="all_rows", n=fl["n_rows"],
                         mixed_groups=fl["mixed_groups"], rows_in_mixed=fl["rows_in_mixed"],
                         error_floor=fl["error_floor"]))
    print("[check] OK: n of every detected population equals the stored count")

    pd.set_option("display.width", 200)
    df = pd.DataFrame(rows)
    for c in ("n_groups", "max_group", "sum_m2", "mixed_groups", "rows_in_mixed", "error_floor"):
        df[c] = df[c].astype("Int64")                   # integer display despite missing cells
    print("\n== Groups of identical 4-angle vectors")
    cols = ["set", "population", "n", "n_groups", "max_group", "sum_m2", "n_eff", "design_factor"]
    print(df[df["kind"] == "population"][cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n== Mixed-label error floor (all rows of the set)")
    print(df[df["kind"] == "mixed_label_floor"][["set", "n", "mixed_groups", "rows_in_mixed", "error_floor"]]
          .to_string(index=False))

    cells = pd.DataFrame(table2_cells(pop))
    print("\n== Table II cells: Wilson 95% with n rows and with n_eff (rates read from wilson_intervals.csv)")
    print(cells[["cell", "rate", "n", "n_eff", "design_factor", "wilson_lo", "wilson_hi",
                 "wilson_lo_eff", "wilson_hi_eff"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Distinct-vector sensitivity: rebuild per-row outcomes, check them against the stored rates
    print("\n== Distinct-vector sensitivity: rebuilding per-row outcomes of the Table II cells")
    X_ev, y_ev = sets["eval"]
    generic = find_generic(X_ev, y_ev)
    outcomes = row_outcomes(X_ev, y_ev, vqc_score, vqc_grad, info["thr_cov"], cls)
    extra = []
    for _, c in cells.iterrows():
        X0, ev = outcomes[c["cell"]]
        k_stored = int(round(c["rate"] * c["n"]))
        assert len(ev) == c["n"] and int(ev.sum()) == k_stored, \
            f"[check] {c['cell']}: rebuilt {int(ev.sum())}/{len(ev)} evaded, stored {k_stored}/{c['n']}"
        extra.append(distinct_rate(X0, ev, generic))
    print("[check] OK: every rebuilt cell has exactly the stored number of evaded rows")
    cells = pd.concat([cells, pd.DataFrame(extra)], axis=1)
    print("\n== Table II cells over distinct 4-vectors (each group counts once; Wilson with n = groups)")
    print(cells[["cell", "rate", "n_groups", "k_groups", "rate_groups", "wilson_lo_groups", "wilson_hi_groups",
                 "mixed_outcome_groups", "generic_group", "generic_rows"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    out = pd.concat([df, cells], ignore_index=True)
    for c in ("n", "n_groups", "max_group", "sum_m2", "mixed_groups", "rows_in_mixed", "error_floor",
              "k_groups", "mixed_outcome_groups", "generic_rows"):
        out[c] = out[c].astype("Int64")                 # counts stay integers next to empty cells
    out["commit"] = commit
    if dirty:
        print("\nTree is dirty: nothing written.")
        return
    out.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
