"""Post-hoc margin check of attack B on the logistic regression and the VQC (counts only).

POST-HOC: decided after seeing the results of scripts/classical_control_matched_fpr.py
(commit 54f2cbc). It does not change the rule or the verdict fixed in that script; everything
here is descriptive. It imports the existing pipeline unchanged
(scripts/classical_control_matched_fpr.py, scripts/classical_control.py and src/).

Question: is the ASR of attack B on the logistic explained by the distance of the detected
attacks to the threshold, compared with how far box B can move the score? And are the evaded
flows many different flows or a few repeated ones?

Setting, the same as classical_control_matched_fpr.py: evaluation set, logistic top4 and ideal
VQC L = 1, seed 42, same 2,000 training rows and angles. Two thresholds per model, both chosen
on the validation subsample: the f = 0.15 threshold (lowest threshold with validation FPR <= 0.15)
and the model's own coverage threshold (validation TPR >= 0.95), for comparison. Population: the
evaluation attacks the model detects unperturbed at that threshold. eps in {0.0844, 1.0}.

Quantities, per model, threshold and eps (counts only, nothing else is printed):
  - n_detected: detected attacks.
  - margin: logistic, logit(score) - logit(threshold); VQC, score - threshold (score units).
  - max decrease under box B: logistic, logit(x0) - logit(vertex), exact, because the logit is
    linear in the angles and its minimum over the box is the closed-form vertex of
    classical_control.py; VQC, score(x0) - minimum of the 21 x 21 exhaustive search of
    classical_control.py (a lower bound of the true maximum decrease at that grid resolution).
  - n_margin_lt_decrease: detected attacks with margin < max decrease.
  - n_evaded: of those, how many are evaded by attack B (exhaustive search, score < threshold).
  - among evaded flows: number of distinct (dbytes, dmean, tcprtt) values of the original
    flow (angles, exact equality) and size of the largest such group.

Checks (the script stops if any fails):
  [0a] clean git tree (outside models/ and results/); commit and fingerprints printed (SHA-256
       of the input files and of the scores of both models on the evaluation set)
  [0b] models and coverage thresholds reproduce classical_control.py (load_models of
       classical_control_matched_fpr.py); the logistic trained here gives the same scores; the
       f = 0.15 thresholds equal results/classical_control_matched_fpr_run.json
  [0c] logistic: minimum of the exhaustive search = score of the vertex (atol 1e-12), and
       the evaded set equals the set with margin < max decrease, flow by flow
  [0d] the evaded counts reproduce the published ones: f = 0.15 from
       results/classical_control_matched_fpr.csv (own, ASR_k); coverage from
       results/classical_control.csv (eval, own, B, exhaustive, ASR * n)

Writes nothing. Run with: python -m scripts.logreg_margin_check | tee results/logreg_margin_check_log.txt
"""

import json

import numpy as np
import pandas as pd

from scripts import classical_control as cc
from scripts import classical_control_matched_fpr as mf
from scripts import eps_diagnostic as diag
from scripts import run_a_of_p as ap
from scripts.check_vqc_noise import MODEL_JSON
from scripts.run_vqc_val import INPUT_JSON, git_state, load_subset, sha256
from src import adversarial as adv
from src.classical_baseline import build_models

F = 0.15
MODELS = ("logreg", "vqc")
GROUP_COLS = ("dbytes", "dmean", "tcprtt")


def logit(p):
    # logit: log(p / (1 - p)), the inverse of the sigmoid of the logistic regression
    return np.log(p) - np.log1p(-p)


def group_counts(X):
    # group_counts: number of distinct rows of X restricted to GROUP_COLS (exact equality of the
    # angles) and size of the largest group; (0, 0) if X is empty
    if len(X) == 0:
        return 0, 0
    idx = [adv.COLUMNS.index(c) for c in GROUP_COLS]
    _, counts = np.unique(X[:, idx], axis=0, return_counts=True)
    return int(len(counts)), int(counts.max())


def margin_and_decrease(m, X0, thr, eps, score, pipe, w):
    # margin_and_decrease: per detected flow, (margin to the threshold, maximum decrease under box
    # B, evaded by the exhaustive B search). Logistic in logit units with the exact vertex; VQC in
    # score units with the exhaustive minimum. Runs [0c] for the logistic.
    s_min = cc.exhaustive_min(X0, score, eps, "B")
    evaded = s_min < thr
    if m == "logreg":
        Xv = cc.vertex(X0, w, eps, "B")
        assert np.allclose(s_min, score(Xv), rtol=0, atol=1e-12), f"[0c] eps={eps}: exhaustive != vertex"
        z0 = pipe.decision_function(X0)
        margin = z0 - logit(thr)
        decrease = z0 - pipe.decision_function(Xv)
        assert np.array_equal(evaded, margin < decrease), f"[0c] eps={eps}: evaded != margin < decrease"
    else:
        s0 = score(X0)
        margin, decrease = s0 - thr, s0 - s_min
    return margin, decrease, evaded


def main():
    # main: loads data and models, runs [0a]-[0b], computes margins, decreases and evasion for both
    # models, thresholds and eps, runs [0c]-[0d] and prints the counts
    commit, dirty = git_state()
    if dirty:
        raise SystemExit("[0a] git tree has changes: commit the script before running it")
    print(f"[0a] commit {commit}, tree clean")

    spec = json.load(open(INPUT_JSON))
    assert tuple(spec["scaler"]["columns"]) == adv.COLUMNS, "column order differs"
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    X_ev, y_ev, val_sha = ap.load_eval_set()
    grid = json.load(open(diag.OUT_JSON))["grid"]
    eps_values = [next(g for g in grid if abs(g - e) <= 1e-12) for e in mf.EPS_VALUES]

    score, thr_cov = mf.load_models(X_tr, y_tr, X_va, y_va)       # includes [0b] for the logistic
    pipe = build_models(cc.SEED)["logreg"].fit(X_tr, y_tr)       # same model, to get the logit
    assert np.array_equal(pipe.predict_proba(X_ev)[:, 1], score["logreg"](X_ev)), "[0b] logistic differs"
    _, _, w = cc.logreg_score_grad(pipe)

    run = json.load(open(mf.OUT_JSON))
    thr = {}
    for m in MODELS:
        t = mf.threshold_at_fpr(y_va, score[m](X_va), F)
        assert t == run["thresholds"][str(F)][m], f"[0b] {m}: f = {F} threshold differs from {mf.OUT_JSON}"
        thr[(m, "f0.15")], thr[(m, "coverage")] = t, thr_cov[m]
    files = [str(INPUT_JSON), MODEL_JSON, ap.EVAL_JSON, diag.OUT_JSON, cc.OUT_CSV, mf.OUT_CSV, mf.OUT_JSON]
    print(f"[0a] val.csv SHA-256 {val_sha}")
    for p in files:
        print(f"[0a] {p} SHA-256 {sha256(p)}")
    for m in MODELS:
        print(f"[0a] eval scores {m} fingerprint {mf.score_fingerprint(score[m](X_ev))}")
    print(f"[0b] OK: models, coverage thresholds and f = {F} thresholds reproduce")

    ref_mf = (pd.read_csv(mf.OUT_CSV).query("population == 'own' and f == @F")
                .assign(e=lambda d: d["eps"].round(10)).set_index(["model", "e"])["ASR_k"])
    ref_cc = (pd.read_csv(cc.OUT_CSV)
                .query("set == 'eval' and population == 'own' and variant == 'B' and method == 'exhaustive'")
                .assign(e=lambda d: d["eps"].round(10), k=lambda d: d["ASR"] * d["n"])
                .set_index(["model", "e"])["k"])

    rows = []
    for m in MODELS:
        for op in ("f0.15", "coverage"):
            t = thr[(m, op)]
            X0 = X_ev[(y_ev == 1) & (score[m](X_ev) >= t)]
            for eps in eps_values:
                margin, decrease, evaded = margin_and_decrease(m, X0, t, eps, score[m], pipe, w)
                ref = ref_mf.loc[(m, round(eps, 10))] if op == "f0.15" else ref_cc.loc[(m, round(eps, 10))]
                assert abs(int(evaded.sum()) - ref) <= 1e-6, f"[0d] {m}, {op}, eps={eps}: evaded count differs"
                lt = margin < decrease
                n_groups, max_group = group_counts(X0[evaded])
                rows.append({"model": m, "threshold": op, "eps": eps, "n_detected": len(X0),
                             "n_margin_lt_decrease": int(lt.sum()), "n_evaded": int((lt & evaded).sum()),
                             "n_distinct_dbytes_dmean_tcprtt": n_groups, "largest_group": max_group})
    print("[0c] OK: logistic, exhaustive minimum = vertex and evaded = margin < max decrease")
    print("[0d] OK: evaded counts reproduce classical_control_matched_fpr.csv and classical_control.csv")

    pd.set_option("display.width", 200)
    print("\nCounts (evaluation set, detected attacks, attack B). Logistic margins in logit units, "
          "VQC margins in score units; VQC max decrease from the 21 x 21 search.")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
