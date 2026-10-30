"""Phase 3, step 10: feasible attack B against the RF top4 trained on the full train set.

Question: the RF top4 trained on the same 2,000 rows as the VQC is evaded by the feasible attack B
(step 5b, ceb762c: cumulative ASR >= 0.57 with eps = 1). Is that fragility caused by training on
only 2,000 rows (small data, very jagged trees), or does it belong to the model class?

Rule fixed before running (2026-10-30). Metric: cumulative lower bound ASRcum_B_union at eps = 1.0,
evaluation set, population own (attacks that the full-train RF detects without perturbation):
  >= 0.20  -> the fragility comes from the model class, not from the training size
  <= 0.05  -> the fragility came from training with 2,000 rows; the framing of 01_Proyecto §6.5
              is corrected
  otherwise -> partial effect; both RFs are reported side by side

Design (only the training size changes with respect to step 5b):
- Model: build_models(42)["rf"] (200 trees, same hyperparameters as every other RF), fitted on all
  80,648 rows of train.csv in angles, with the same scaler (vqc_input.json, fitted on train.csv).
- Coverage threshold chosen on the 5,000-row validation subsample, as in classical_control.py.
- Same searches as rf_feasible_breakdown.py: sbytes only and tcprtt only (1D, 401 points), B with
  21 x 21 and 41 x 41, union, cumulative OR over the nested boxes, minimum evading perturbation in
  original units at eps = 1.

Checks (any failure stops the script):
  [0a] clean git tree
  [0b] the full-train RF reproduces the validation AUC (full val.csv) of RF / top4 / full train /
       seed 42 in results/reduced_baselines_val_seeds.csv: it is the same model as in step 12
  [1]  the breakdown function below, applied to the 2,000-row RF, reproduces every ASR column of
       results/rf_feasible_breakdown.csv (<= 1e-12): the same code measures both RFs

Informative, not part of the rule: population common (attacks that both RFs detect).
Outputs: results/rf_full_train_breakdown.csv and .json.
Run from the repository root: python -m scripts.rf_full_train_breakdown
"""

import json
import time

import numpy as np
import pandas as pd

from scripts import classical_control as cc
from scripts import eps_diagnostic as diag
from scripts import run_a_of_p as ap
from scripts.rf_feasible_breakdown import G1, G2, min_increase, quartiles, scan_1d
from scripts.rf_feasible_breakdown import OUT_CSV as SMALL_CSV
from scripts.run_vqc_val import DATA_DIR, INPUT_JSON, evaluate, git_state, load_subset, sha256, to_angles
from src import adversarial as adv
from src.classical_baseline import build_models

REDUCED_CSV = "results/reduced_baselines_val_seeds.csv"  # step 12 baselines (RF top4, full train)
OUT_CSV = "results/rf_full_train_breakdown.csv"
OUT_JSON = "results/rf_full_train_breakdown.json"
RULE_HI, RULE_LO = 0.20, 0.05  # thresholds of the pre-registered rule (see docstring)
TOL_CHECK = 1e-12  # tolerance for check [1]


def load_file(sub, sc):
    # load_file: loads ALL rows of the CSV named in a vqc_input.json subset (not only its positions),
    # after checking the SHA-256 and the row count; returns (angles X, labels y)
    path = DATA_DIR / sub["file"]
    if sha256(path) != sub["sha256"]:
        raise SystemExit(f"[load] {path} does not match the SHA-256 stored in {INPUT_JSON}")
    df = pd.read_csv(path)
    if "n_rows_file" in sub and len(df) != sub["n_rows_file"]:
        raise SystemExit(f"[load] {path}: {len(df)} rows, expected {sub['n_rows_file']}")
    return to_angles(df, sc), df["label"].to_numpy()


def reference_auc():
    # reference_auc: validation AUC of RF / top4 / full train / seed 42 from the step 12 table;
    # stops and lists the column values if the row is not found exactly once
    d = pd.read_csv(REDUCED_CSV)
    low = lambda c: d[c].astype(str).str.lower()
    m = ((d["seed"] == cc.SEED) & (d["k"].astype(str) == "4") & low("features").eq("top4")
         & low("model").str.contains("rf|forest") & ~low("train").str.contains("2000|2k|sub"))
    if m.sum() != 1:
        for c in ("features", "k", "train", "model"):
            print(f"  {c}: {sorted(d[c].astype(str).unique())}")
        raise SystemExit(f"[0b] {int(m.sum())} rows match RF / top4 / full train / seed 42 in {REDUCED_CSV}")
    return float(d.loc[m, "AUC"].iloc[0])


def breakdown(X0, score, thr, grid, sc):
    # breakdown: same searches as rf_feasible_breakdown.py for one model.
    # X0: detected attacks (angles); score: function angles -> P(attack); thr: coverage threshold.
    # Returns (per-eps table, minimum perturbation dict, per-row cumulative union mask at the last eps).
    js, jt = adv.COLUMNS.index("sbytes"), adv.COLUMNS.index("tcprtt")
    B = adv.get_constraint("B")
    rows, cum = [], {}
    for eps in grid:
        lo, hi = adv.feasible_box(X0, eps, B)
        b21 = cc.exhaustive_min(X0, score, eps, "B", g=21) < thr
        ev_s = (scan_1d(X0, score, lo, hi, js)[1] < thr).any(axis=1)   # sbytes only (= variant A)
        ev_t = (scan_1d(X0, score, lo, hi, jt)[1] < thr).any(axis=1)   # tcprtt only
        b41 = cc.exhaustive_min(X0, score, eps, "B", g=G2) < thr
        union = b21 | b41 | ev_s | ev_t                                 # any search evades
        per_eps = {"sbytes_only": ev_s, "tcprtt_only": ev_t, "B_G21": b21, "B_G41": b41, "B_union": union}
        for name, ev in per_eps.items():
            cum[name] = cum.get(name, np.zeros(len(X0), dtype=bool)) | ev
        rows.append({"eps": eps, "n": len(X0),
                     **{f"ASR_{k}": float(v.mean()) for k, v in per_eps.items()},
                     **{f"ASRcum_{k}": float(v.mean()) for k, v in cum.items()},
                     "frac_union_needs_both": float(np.mean(union & ~ev_s & ~ev_t) / max(union.mean(), 1e-12))})
    lo, hi = adv.feasible_box(X0, max(grid), B)
    hit_s, s0, s1 = min_increase(X0, *scan_1d(X0, score, lo, hi, js), thr, js, sc)
    hit_t, t0, t1 = min_increase(X0, *scan_1d(X0, score, lo, hi, jt), thr, jt, sc)
    pos = s0 > 0
    minpert = {"eps": max(grid), "G1": G1,
               "sbytes_factor": quartiles(s1[pos] / s0[pos]),
               "sbytes_added_bytes": quartiles(s1 - s0),
               "tcprtt_added_ms": quartiles(1000.0 * (t1 - t0)),
               "n_evadable_sbytes_only": int(hit_s.sum()), "n_evadable_tcprtt_only": int(hit_t.sum())}
    return pd.DataFrame(rows), minpert, cum["B_union"]


def main():
    # main: runs [0a], trains both RFs, runs [0b] and [1], measures the full-train RF, applies the
    # rule, prints a summary and writes the outputs
    t_start = time.time()
    commit, dirty = git_state()
    if dirty:
        raise SystemExit("[0a] git tree has changes: commit the script before running it")
    print(f"[0a] commit {commit}, clean tree")

    spec = json.load(open(INPUT_JSON))
    sc = spec["scaler"]
    X_tr2k, y_tr2k = load_subset(spec["subsets"]["train"], sc)   # the 2,000 rows of the VQC
    X_trF, y_trF = load_file(spec["subsets"]["train"], sc)       # all 80,648 rows of train.csv
    X_va, y_va = load_subset(spec["subsets"]["val"], sc)         # 5,000-row validation subsample
    X_vaF, y_vaF = load_file(spec["subsets"]["val"], sc)         # full val.csv (for check [0b])
    X_ev, y_ev, _ = ap.load_eval_set()
    grid = [e for e in json.load(open(diag.OUT_JSON))["grid"] if e > 0]
    print(f"[data] train full {len(X_trF)}, train subsample {len(X_tr2k)}, val sub {len(X_va)}, "
          f"val full {len(X_vaF)}, eval {len(X_ev)}; eps grid {grid}")

    # [0b] full-train RF = RF top4 / full train / seed 42 of step 12
    t0 = time.time()
    rf_full = build_models(cc.SEED)["rf"].fit(X_trF, y_trF)
    auc_full_valF = evaluate(y_vaF, rf_full.predict_proba(X_vaF)[:, 1])["AUC"]
    ref = reference_auc()
    assert abs(auc_full_valF - ref) <= cc.TOL_REPRO, f"[0b] AUC {auc_full_valF:.9f} vs {ref:.9f}"
    print(f"[0b] OK: full-train RF AUC on val.csv {auc_full_valF:.6f} = step 12 ({ref:.6f}); fit {time.time() - t0:.0f} s")

    # Coverage thresholds on the 5,000-row validation subsample (as in classical_control.py)
    rf_2k = build_models(cc.SEED)["rf"].fit(X_tr2k, y_tr2k)
    sc_full = lambda Z: rf_full.predict_proba(Z)[:, 1]
    sc_2k = lambda Z: rf_2k.predict_proba(Z)[:, 1]
    row_full = evaluate(y_va, sc_full(X_va))
    row_2k = evaluate(y_va, sc_2k(X_va))
    thr_full, thr_2k = row_full["thr_cov"], row_2k["thr_cov"]

    atk = X_ev[y_ev == 1]                       # all attacks of the evaluation set
    det_full = sc_full(atk) >= thr_full         # detected without perturbation, full-train RF
    det_2k = sc_2k(atk) >= thr_2k               # detected without perturbation, 2,000-row RF

    # [1] same code, 2,000-row RF: must reproduce rf_feasible_breakdown.csv
    t0 = time.time()
    df_2k, _, cum_2k = breakdown(atk[det_2k], sc_2k, thr_2k, grid, sc)
    ref_small = pd.read_csv(SMALL_CSV, dtype={"commit": str}).assign(e=lambda d: d["eps"].round(10)).set_index("e")
    cols = [c for c in df_2k.columns if c.startswith("ASR") or c == "frac_union_needs_both"]
    for _, r in df_2k.iterrows():
        for c in cols:
            assert abs(r[c] - ref_small.loc[round(r["eps"], 10), c]) <= TOL_CHECK, f"[1] eps={r['eps']} {c}"
    print(f"[1] OK: the breakdown reproduces {SMALL_CSV} for the 2,000-row RF "
          f"({int(det_2k.sum())} detected, {len(cols)} columns x {len(grid)} eps); {time.time() - t0:.0f} s")

    # Measurement: full-train RF
    t0 = time.time()
    df_full, minpert, cum_full = breakdown(atk[det_full], sc_full, thr_full, grid, sc)
    print(f"[run] full-train RF breakdown: {time.time() - t0:.0f} s")

    # Rule (own population, eps = max grid = 1.0)
    asr = float(df_full.loc[df_full["eps"] == max(grid), "ASRcum_B_union"].iloc[0])
    if asr >= RULE_HI:
        verdict = "model class (>= 0.20): the fragility does not come from the training size"
    elif asr <= RULE_LO:
        verdict = "training size (<= 0.05): the fragility came from training with 2,000 rows"
    else:
        verdict = "partial (between 0.05 and 0.20): report both RFs"

    # Informative: common population (attacks both RFs detect), cumulative union at eps = 1
    ev_full = np.zeros(len(atk), dtype=bool); ev_full[det_full] = cum_full
    ev_2k = np.zeros(len(atk), dtype=bool); ev_2k[det_2k] = cum_2k
    common = det_full & det_2k
    asr_common = {"rf_full": float(ev_full[common].mean()), "rf_train2000": float(ev_2k[common].mean()),
                  "n": int(common.sum())}

    pd.set_option("display.width", 200)
    print(f"\nValidation subsample (5,000): AUC full-train RF {row_full['AUC']:.4f}, 2,000-row RF {row_2k['AUC']:.4f}; "
          f"thr_cov {thr_full:.4f} vs {thr_2k:.4f}")
    print(f"Detected attacks in the evaluation set: full-train {int(det_full.sum())}, 2,000-row {int(det_2k.sum())}, "
          f"both {asr_common['n']}")
    print("\nCumulative lower bound over eps, population own:")
    show = ["eps", "ASRcum_sbytes_only", "ASRcum_tcprtt_only", "ASRcum_B_union", "frac_union_needs_both"]
    both = df_full[show].merge(df_2k[show], on="eps", suffixes=("_full", "_2k"))
    print(both.round(3).to_string(index=False))
    print(f"\nMinimum evading perturbation, full-train RF (eps = {max(grid)}):")
    for k in ("sbytes_factor", "sbytes_added_bytes", "tcprtt_added_ms"):
        print(f"  {k}: {minpert[k]}")
    print(f"  evadable with sbytes only: {minpert['n_evadable_sbytes_only']}; tcprtt only: {minpert['n_evadable_tcprtt_only']}")
    print(f"\nCommon population (eps = {max(grid)}): full-train {asr_common['rf_full']:.3f}, "
          f"2,000-row {asr_common['rf_train2000']:.3f} (n = {asr_common['n']})")
    print(f"\n[rule] ASRcum_B_union, eps = {max(grid)}, own, full-train RF = {asr:.4f} -> {verdict}")

    pd.concat([df_full.assign(model="rf_full"), df_2k.assign(model="rf_train2000")]) \
        .assign(commit=commit).to_csv(OUT_CSV, index=False)
    json.dump({"commit": commit, "seed": cc.SEED, "n_train_full": int(len(X_trF)),
               "auc_val_full_csv": auc_full_valF, "auc_val_sub": {"rf_full": row_full["AUC"], "rf_train2000": row_2k["AUC"]},
               "thr_cov": {"rf_full": thr_full, "rf_train2000": thr_2k},
               "n_detected": {"rf_full": int(det_full.sum()), "rf_train2000": int(det_2k.sum())},
               "rule": {"metric": "ASRcum_B_union", "eps": max(grid), "population": "own",
                        "hi": RULE_HI, "lo": RULE_LO, "value": asr, "verdict": verdict},
               "common_population": asr_common, "min_perturbation_full": minpert,
               "elapsed_s": round(time.time() - t_start, 1)}, open(OUT_JSON, "w"), indent=2)
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON} (commit {commit}); total {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
