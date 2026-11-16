"""Classical control at matched false-positive rates (docs/AUDIT.md, finding 15).

scripts/classical_control.py attacks each model at its own coverage threshold (validation
TPR >= 0.95), where the validation FPR is 0.67 (VQC), 0.30 (logistic) and 0.15 (RF). At that
operating point the statement "the feasible attack B does not evade the VQC or the logistic
regression, but evades the RF" compares detectors with very different false-positive rates, and
a low ASR can come from a low threshold rather than from the model. This script repeats the
attack B comparison with the three models at the same validation FPR. It imports the existing
pipeline unchanged (scripts/classical_control.py and src/); no existing file is modified.

Protocol, fixed and versioned before any result is seen:
  - Models: the same as classical_control.py. VQC L = 1, seed 42 (models/vqc/vqc_L1_seed42.json),
    ideal expectation values, no shots. Logistic regression and random forest top4, seed 42,
    trained on the same 2,000 rows and the same 4 angles (models/vqc_input.json).
  - FPR targets f in {0.15, 0.30, 0.67} (the three models' own coverage FPRs, rounded).
  - Threshold: for each model and f, chosen on the 5,000-row validation subsample only, as the
    lowest threshold with validation FPR <= f (rule: "attack" if score >= threshold, as in
    src/metrics.py). Every distinct validation score is a candidate (roc_curve without dropping
    points), so this is the threshold with the highest validation TPR subject to FPR <= f.
    The evaluation set is never used to choose anything. Scores with few distinct values (the RF
    score is a multiple of 1/200; tied angles in the other models) can make the realized FPR fall
    below f; the realized validation and evaluation FPR are reported on every row next to the ASR.
  - Evaluation set (models/vqc_eval_split.json, the same as classical_control.py): TPR, FPR and
    number of detected attacks at each threshold, with 95% Wilson intervals for TPR and FPR.
  - Attack: B (sbytes and tcprtt, increase only; tcprtt only where > 0), the same 21 x 21
    exhaustive search as classical_control.py (cc.exhaustive_min, G = 21), at eps = 0.0844 and
    eps = 1.0 (values of results/eps_grid.json). A flow is evaded if the minimum score over the
    grid is below the threshold. ASR with a 95% Wilson interval.
  - Populations, for each f: "own" = the evaluation attacks the model detects unperturbed at its
    threshold for f; "common" = the evaluation attacks detected unperturbed by all three models
    at their thresholds for the same f.
  - Rule, fixed now. Rule quantity: ASR on the evaluation set, population own, attack B,
    eps = 1.0.
      * if at every f the VQC and the logistic have ASR <= 0.01 and the RF has ASR >= 0.20:
        "claim holds at matched FPR";
      * else, if the VQC has ASR >= 0.05 at any f: "claim depends on the operating point";
      * otherwise: "partly".
    A cell with no detected attacks (n = 0) has no ASR: it cannot satisfy the first condition
    and does not trigger the second. eps = 0.0844 and the common population are reported as
    description only and do not enter the rule.

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree (outside models/ and results/); commit and fingerprints recorded
       (SHA-256 of the input files and of the scores of each model on validation and evaluation)
  [0b] at each model's own coverage threshold the script reproduces classical_control.py:
       logistic and RF reproduce AUC and thr_cov of vqc_baselines_same_rows_val_seeds.csv; the
       three thresholds and numbers of detected evaluation attacks equal results/classical_control.json;
       the ASR of B (exhaustive) on the evaluation set, population own, eps = 1.0, equals
       results/classical_control.csv exactly (same n, |ASR difference| <= 1e-12)
  [0c] every matched threshold gives validation FPR <= f

Mode that writes nothing to results/, prints no new attack metric and may run with a dirty tree:
  --checks-only  [0a], [0b] and [0c]

Outputs: results/classical_control_matched_fpr.csv (one row per f, model, population, eps),
         results/classical_control_matched_fpr_run.json (commit, versions, fingerprints,
         thresholds, checks, rule and verdict).
"""

import argparse
import hashlib
import json
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from scripts import classical_control as cc
from scripts import eps_diagnostic as diag
from scripts import run_a_of_p as ap
from scripts.check_vqc_noise import MODEL_JSON
from scripts.run_vqc_val import INPUT_JSON, evaluate, git_state, load_subset, sha256
from scripts.wilson_intervals import wilson
from src import adversarial as adv
from src.classical_baseline import build_models
from src.metrics import rates_at
from src.quantum_classifier import VQC

SEED = cc.SEED                                   # 42, as everywhere in the project
MODELS = ("vqc", "logreg", "rf")
FPR_TARGETS = (0.15, 0.30, 0.67)                 # the three models' own coverage FPRs
EPS_VALUES = (0.0844, 1.0)                       # must be values of results/eps_grid.json
EPS_RULE = 1.0
HOLDS_MAX, HOLDS_RF_MIN, DEPENDS_VQC_MIN = 0.01, 0.20, 0.05
OUT_CSV = "results/classical_control_matched_fpr.csv"
OUT_JSON = "results/classical_control_matched_fpr_run.json"


def score_fingerprint(scores):
    # score_fingerprint: SHA-256 of a score vector rounded to 10 decimals (+ 0.0 turns -0.0 into
    # 0.0), so that a rerun on the same inputs and versions can be compared bit for bit
    s = np.round(np.asarray(scores, dtype=np.float64), 10) + 0.0
    return hashlib.sha256(s.tobytes()).hexdigest()


def threshold_at_fpr(y, s, f):
    # threshold_at_fpr: lowest threshold t with FPR(score >= t) <= f on (y, s), which must be the
    # validation data. roc_curve with drop_intermediate=False lists every distinct score from
    # highest to lowest; the comparison uses false-positive counts to avoid rounding in fp / n.
    # If no finite threshold qualifies, returns +inf (the detector flags nothing).
    fpr, _, thr = roc_curve(y, s, drop_intermediate=False)
    n_neg = int(np.sum(np.asarray(y) == 0))
    fp = np.round(fpr * n_neg)
    j = np.where(fp <= f * n_neg + 1e-9)[0][-1]
    return float(thr[j])


def rate_row(prefix, k, n):
    # rate_row: dict with the count, the size, the rate k / n and its 95% Wilson interval, with
    # column names starting with prefix; the rate and interval are NaN when n = 0
    if n == 0:
        return {f"{prefix}_k": 0, f"{prefix}_n": 0, f"{prefix}": np.nan,
                f"{prefix}_lo": np.nan, f"{prefix}_hi": np.nan}
    lo, hi = wilson(k, n)
    return {f"{prefix}_k": int(k), f"{prefix}_n": int(n), f"{prefix}": k / n,
            f"{prefix}_lo": float(lo), f"{prefix}_hi": float(hi)}


def load_models(X_tr, y_tr, X_va, y_va):
    # load_models: trains the logistic and the RF exactly as classical_control.py (seed 42, same
    # rows and angles), checks that they reproduce the stored AUC and thr_cov ([0b], first part),
    # loads the ideal VQC, and returns (score functions, coverage thresholds)
    models = build_models(SEED)
    ref = pd.read_csv(cc.BASE_CSV).query("seed == @SEED").set_index("model")
    score, thr_cov = {}, {}
    for name in ("logreg", "rf"):
        clf = models[name].fit(X_tr, y_tr)
        row = evaluate(y_va, clf.predict_proba(X_va)[:, 1])
        for k in ("AUC", "thr_cov"):
            assert abs(row[k] - ref.loc[name, k]) <= cc.TOL_REPRO, f"[0b] {name}: {k} does not reproduce"
        score[name] = lambda Z, c=clf: c.predict_proba(Z)[:, 1]
        thr_cov[name] = float(row["thr_cov"])
    info = json.load(open(MODEL_JSON))
    vqc = VQC(n_qubits=4, reps=info["L"])
    score["vqc"], _ = adv.make_score_grad(vqc, np.array(info["theta"]))
    thr_cov["vqc"] = float(info["thr_cov"])
    return score, thr_cov


def check_coverage_reproduction(X_ev, y_ev, score_fns, s_ev, thr_cov, eps):
    # check_coverage_reproduction: [0b], second part. At each model's own coverage threshold,
    # recomputes the detected evaluation attacks and the exhaustive B ASR at eps, and compares
    # them with results/classical_control.json and results/classical_control.csv.
    # Returns a dict per model with n and ASR (the values already published by that script).
    prev = json.load(open(cc.OUT_JSON))
    ref = (pd.read_csv(cc.OUT_CSV)
             .query("set == 'eval' and population == 'own' and variant == 'B' "
                    "and method == 'exhaustive'")
             .assign(e=lambda d: d["eps"].round(10)).set_index(["model", "e"]))
    out = {}
    for m in MODELS:
        assert abs(thr_cov[m] - prev["thr_cov"][m]) <= cc.TOL_REPRO, f"[0b] {m}: thr_cov differs from {cc.OUT_JSON}"
        det = (y_ev == 1) & (s_ev[m] >= thr_cov[m])
        assert int(det.sum()) == prev["n_detected"]["eval"][m], f"[0b] {m}: detected differs from {cc.OUT_JSON}"
        evaded = cc.exhaustive_min(X_ev[det], score_fns[m], eps, "B") < thr_cov[m]
        r = ref.loc[(m, round(eps, 10))]
        assert int(r["n"]) == int(det.sum()), f"[0b] {m}: n differs from {cc.OUT_CSV}"
        assert abs(evaded.mean() - r["ASR"]) <= 1e-12, f"[0b] {m}: ASR differs from {cc.OUT_CSV}"
        out[m] = {"n": int(det.sum()), "ASR": float(evaded.mean())}
    return out


def verdict_from(df):
    # verdict_from: applies the fixed rule to the rule quantity (evaluation set, own, eps = 1.0)
    # and returns (verdict, table of the ASR per f and model used by the rule)
    t = (df.query("population == 'own' and eps == @EPS_RULE")
           .pivot_table(index="f", columns="model", values="ASR", dropna=False))
    t = t.reindex(index=list(FPR_TARGETS), columns=list(MODELS))
    holds = all(t.loc[f, "vqc"] <= HOLDS_MAX and t.loc[f, "logreg"] <= HOLDS_MAX
                and t.loc[f, "rf"] >= HOLDS_RF_MIN for f in FPR_TARGETS)   # NaN compares False
    depends = any(t.loc[f, "vqc"] >= DEPENDS_VQC_MIN for f in FPR_TARGETS)
    verdict = ("claim holds at matched FPR" if holds else
               "claim depends on the operating point" if depends else "partly")
    return verdict, t


def main():
    # main: loads data and models, runs [0a]-[0c], then for each f, model and population runs the
    # exhaustive B search at both eps, prints the tables and the verdict, and writes CSV and JSON
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true",
                        help="only [0a]-[0c]; writes nothing and prints no new ASR")
    args = parser.parse_args()
    t_start = time.time()
    commit, dirty = git_state()
    if dirty and not args.checks_only:
        raise SystemExit("[0a] git tree has changes: commit the script before running it")
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}")

    spec = json.load(open(INPUT_JSON))
    assert tuple(spec["scaler"]["columns"]) == adv.COLUMNS, "column order differs"
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    X_ev, y_ev, val_sha = ap.load_eval_set()         # val_sha: SHA-256 of the source val.csv
    grid = json.load(open(diag.OUT_JSON))["grid"]
    eps_values = []
    for e in EPS_VALUES:                             # take the exact grid values
        match = [g for g in grid if abs(g - e) <= 1e-12]
        assert len(match) == 1, f"eps {e} is not in {diag.OUT_JSON}"
        eps_values.append(match[0])

    score_fns, thr_cov = load_models(X_tr, y_tr, X_va, y_va)
    s_va = {m: score_fns[m](X_va) for m in MODELS}
    s_ev = {m: score_fns[m](X_ev) for m in MODELS}
    files = [str(INPUT_JSON), MODEL_JSON, ap.EVAL_JSON, diag.OUT_JSON, cc.BASE_CSV, cc.OUT_CSV, cc.OUT_JSON]
    fingerprints = {"val_csv_sha256": val_sha,
                    "files_sha256": {p: sha256(p) for p in files},
                    "scores_val": {m: score_fingerprint(s_va[m]) for m in MODELS},
                    "scores_eval": {m: score_fingerprint(s_ev[m]) for m in MODELS}}
    print(f"[0a] fingerprints recorded ({len(files)} files, scores of {len(MODELS)} models)")

    repro = check_coverage_reproduction(X_ev, y_ev, score_fns, s_ev, thr_cov, EPS_RULE)
    print("[0b] OK: coverage thresholds, detected counts and ASR of B (eval, own, eps 1.0) "
          f"reproduce {cc.OUT_CSV}: " + ", ".join(f"{m} n={r['n']}" for m, r in repro.items()))

    thr, val_rates = {}, {}
    for f in FPR_TARGETS:
        for m in MODELS:
            t = threshold_at_fpr(y_va, s_va[m], f)
            tpr, fpr = rates_at(y_va, s_va[m], t)
            assert fpr <= f + 1e-12, f"[0c] {m}, f={f}: validation FPR {fpr:.4f} > f"
            thr[(f, m)], val_rates[(f, m)] = t, (float(tpr), float(fpr))
    print("[0c] OK: every matched threshold has validation FPR <= f")
    for f in FPR_TARGETS:
        print(f"     f = {f:.2f}: " + "; ".join(
            f"{m} thr {thr[(f, m)]:.4f} val FPR {val_rates[(f, m)][1]:.4f} TPR {val_rates[(f, m)][0]:.4f}"
            for m in MODELS))
    if args.checks_only:
        print("Checks OK (--checks-only); no new ASR printed, nothing written.")
        return

    rows, n_common = [], {}
    is_att, is_norm = y_ev == 1, y_ev == 0
    for f in FPR_TARGETS:
        flag = {m: s_ev[m] >= thr[(f, m)] for m in MODELS}
        common = is_att & flag["vqc"] & flag["logreg"] & flag["rf"]
        n_common[f] = int(common.sum())
        for m in MODELS:
            det = is_att & flag[m]
            in_common = common[det]                  # common population inside the own one of m
            base = {"f": f, "model": m, "thr": thr[(f, m)],
                    "val_TPR": val_rates[(f, m)][0], "val_FPR": val_rates[(f, m)][1],
                    **rate_row("eval_TPR", int(det.sum()), int(is_att.sum())),
                    **rate_row("eval_FPR", int((is_norm & flag[m]).sum()), int(is_norm.sum())),
                    "n_detected": int(det.sum())}
            for eps in eps_values:
                if det.any():
                    evaded = cc.exhaustive_min(X_ev[det], score_fns[m], eps, "B") < thr[(f, m)]
                else:
                    evaded = np.zeros(0, dtype=bool)
                for pop, mask in (("own", np.ones(len(evaded), dtype=bool)), ("common", in_common)):
                    rows.append({**base, "population": pop, "eps": eps,
                                 **rate_row("ASR", int(evaded[mask].sum()), int(mask.sum()))})
    df = pd.DataFrame(rows)

    pd.set_option("display.width", 220)
    cols = ["model", "thr", "val_FPR", "eval_FPR", "eval_TPR", "n_detected", "ASR_n", "ASR", "ASR_lo", "ASR_hi"]
    for pop in ("own", "common"):
        for eps in eps_values:
            print(f"\nAttack B (exhaustive {cc.G} x {cc.G}), evaluation set, population {pop}, eps {eps}")
            for f in FPR_TARGETS:
                sub = df.query("population == @pop and eps == @eps and f == @f")[cols]
                print(f"  f = {f:.2f}" + (f" (common n = {n_common[f]})" if pop == "common" else ""))
                print(sub.round(4).to_string(index=False))

    verdict, t = verdict_from(df)
    print(f"\nRule (evaluation set, own, B, eps {EPS_RULE}): ASR by f and model")
    print(t.round(4).to_string())
    print(f"Verdict: {verdict}")

    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    run = {"commit": commit, "seed": SEED, "G": cc.G, "fpr_targets": list(FPR_TARGETS),
           "eps": eps_values, "eps_rule": EPS_RULE,
           "versions": {p: version(p) for p in ("numpy", "scikit-learn", "pandas")},
           "fingerprints": fingerprints, "thr_cov": thr_cov,
           "thresholds": {f"{f}": {m: thr[(f, m)] for m in MODELS} for f in FPR_TARGETS},
           "val_rates": {f"{f}": {m: dict(zip(("TPR", "FPR"), val_rates[(f, m)])) for m in MODELS}
                         for f in FPR_TARGETS},
           "n_common": {f"{f}": n for f, n in n_common.items()},
           "checks": {"0a": "clean", "0b": repro, "0c": "ok"},
           "rule": {"holds": f"VQC and logreg ASR <= {HOLDS_MAX} and RF ASR >= {HOLDS_RF_MIN} at every f",
                    "depends": f"VQC ASR >= {DEPENDS_VQC_MIN} at any f",
                    "table": {f"{f}": {m: (None if np.isnan(t.loc[f, m]) else float(t.loc[f, m]))
                                       for m in MODELS} for f in FPR_TARGETS}},
           "verdict": verdict, "runtime_s": round(time.time() - t_start, 1)}
    json.dump(run, open(OUT_JSON, "w"), indent=2)
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON} (commit {commit})")


if __name__ == "__main__":
    main()
