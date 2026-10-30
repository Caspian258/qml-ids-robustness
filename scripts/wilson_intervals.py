"""Wilson 95% intervals for the main tables (evaluation set and test).

Reads only the result CSVs that are already versioned; it recomputes no model,
no circuit and no attack. It adds the uncertainty from the finite sample of
flows (Wilson), next to the existing spread between shot seeds.

Rules fixed before running (decided 2026-10-30):
- Cells with shots: rate = mean over the 5 shot seeds; Wilson computed with that
  mean rate and the mean n; the seed s.d. is kept as a separate column. This is
  an approximation (a mean of 5 seeds is not a pure binomial proportion).
- Exact cells (N = infinity): Wilson on the exact rate; this is the flow-sampling
  uncertainty alone.
- The excess (ASR - floor) gets no interval: it is a difference of paired
  proportions and the CSVs do not store per-flow discordant counts. For attack B
  the upper Wilson bound of its ASR is reported as a conservative bound.
- Flows are treated as independent; near-duplicate flows make the true interval
  somewhat wider (limitation to declare).
- n is checked, not assumed: rate * n must be an integer in every row.

Inputs (results/): r_of_p_seeds.csv, a_of_p_seeds.csv, test_final_seeds.csv,
test_final_classical.csv, classical_control.csv, rf_feasible_breakdown.csv,
r_of_p_run.json, test_final_run.json.
Output: results/wilson_intervals.csv (one row per table cell and metric).
Run from the repository root: python -m scripts.wilson_intervals
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # repository root (scripts/ is one level down)
RES = ROOT / "results"  # folder with the versioned result files
OUT = RES / "wilson_intervals.csv"  # output table
Z = 1.959963984540054  # standard normal quantile for a two-sided 95% interval
TOL = 1e-6  # tolerance for "rate * n is an integer"
EVAL_ROWS = 5000  # size of the evaluation set (models/vqc_eval_split.json, decision 2 of Phase 2)
MAIN_EPS = (0.0, 0.372, 1.0)  # epsilon values of the main figure and the test protocol


def git_state():
    # Returns (short commit hash, True if tracked files have uncommitted changes).
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    return commit, bool(status)


def wilson(k, n, z=Z):
    # Wilson score interval for k successes out of n trials; k may be a mean (non-integer).
    # Returns (lower, upper), both clipped to [0, 1].
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return np.clip(centre - half, 0.0, 1.0), np.clip(centre + half, 0.0, 1.0)


def check_integer(k, label):
    # Stops the script if any count k = rate * n is not an integer (wrong n or wrong column).
    bad = np.abs(k - np.round(k)) > TOL
    if bad.any():
        sys.exit(f"[stop] {label}: rate * n is not an integer in {int(bad.sum())} rows; n is wrong")


def read(name):
    # Reads one result CSV; 'commit' and 'N' are read as text so hashes like 0221196 keep their zero.
    return pd.read_csv(RES / name, dtype={"commit": str, "N": str})


def summarize(df, keys, rate_col, n, metric, source, set_name, seeds_expected):
    # Collapses the per-seed rows of one table into one row per cell and adds the Wilson interval.
    # keys: columns that define a cell; rate_col: the proportion column; n: column name or constant.
    d = df.copy()
    if "N" not in d.columns:
        d["N"] = "exact"  # classical models are deterministic: no shots
    d["N_kind"] = np.where(d["N"].astype(str) == "exact", "exact", "shots")
    d["_n"] = d[n].astype(float) if isinstance(n, str) else float(n)
    check_integer(d[rate_col] * d["_n"], f"{source}:{rate_col}")
    rows = []
    for key, g in d.groupby(keys + ["N_kind"], dropna=False, sort=True):
        kind = key[-1]
        want = 1 if kind == "exact" else seeds_expected
        if len(g) != want:
            sys.exit(f"[stop] {source}:{rate_col} cell {key} has {len(g)} rows, expected {want}")
        rate = g[rate_col].mean()
        nn = g["_n"].mean()
        lo, hi = wilson(rate * nn, nn)
        meta = dict(set=set_name, source=source, metric=metric, n_rows=len(g), rate=rate,
                    sd_seeds=g[rate_col].std(ddof=1) if len(g) > 1 else np.nan,
                    n=nn, k=rate * nn, wilson_lo=float(lo), wilson_hi=float(hi),
                    half_width=float(hi - lo) / 2)
        # Cell keys are applied last so a table's own 'set' column (eval/val in classical_control.csv)
        # is kept instead of being overwritten by the set_name label.
        row = {**meta, **dict(zip(keys + ["N_kind"], key))}
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(r):
    # Formats one cell as "rate ± sd [lo, hi]" for the printed summary.
    sd = "" if np.isnan(r["sd_seeds"]) else f" ± {r['sd_seeds']:.3f}"
    return f"{r['rate']:.3f}{sd} [{r['wilson_lo']:.3f}, {r['wilson_hi']:.3f}]"


def print_main(table, set_name):
    # Prints the ASR cells of the main tables (shots, epsilon in MAIN_EPS) as a compact pivot.
    t = table[(table["set"] == set_name) & (table["metric"] == "ASR") & (table["N_kind"] == "shots")]
    t = t[np.isclose(t["eps"].astype(float).values[:, None], MAIN_EPS).any(axis=1)].copy()
    t["cell"] = t["variant"].astype(str) + " eps=" + t["eps"].map(lambda e: f"{e:g}")
    t["value"] = t.apply(fmt, axis=1)
    t["qem"] = t["config"].astype(str) + "/" + t["extrap"].astype(str)
    piv = t.pivot_table(index=["lam", "qem"], columns="cell", values="value", aggfunc="first")
    print(f"\n== {set_name}: ASR (mean ± s.d. over shot seeds [Wilson 95%])")
    print(piv.to_string())


def main():
    # Builds every table, checks counts, writes results/wilson_intervals.csv and prints a summary.
    commit, dirty = git_state()
    if dirty:
        sys.exit("[stop] tracked files have uncommitted changes; commit the script first")

    r_run = json.loads((RES / "r_of_p_run.json").read_text())
    t_run = json.loads((RES / "test_final_run.json").read_text())
    n_atk_eval = int(r_run["n_attacks"])  # 2438 attacks in the evaluation set
    n_norm_eval = EVAL_ROWS - n_atk_eval  # 2562 normal flows in the evaluation set
    n_atk_test = int(t_run["n_attacks"])  # 3605 attacks in the test subsample
    n_norm_test = int(t_run["n_test"]) - n_atk_test  # 6395 normal flows in the test subsample
    n_seeds = len(r_run["seeds"])  # 5 shot seeds
    print(f"[n] eval: {n_atk_eval} attacks, {n_norm_eval} normal; "
          f"test: {n_atk_test} attacks, {n_norm_test} normal; seeds: {n_seeds}")

    parts = []

    # Evaluation set, R(p): floor (variant none, eps 0), free attack and attack B; n = detected attacks.
    rp = read("r_of_p_seeds.csv")
    if not (rp["n_atk"] == n_atk_eval).all():
        sys.exit("[stop] r_of_p_seeds.csv: n_atk differs from r_of_p_run.json")
    parts.append(summarize(rp, ["lam", "config", "extrap", "variant", "eps"], "ASR", "n_det",
                           "ASR", "r_of_p_seeds", "eval", n_seeds))

    # Evaluation set, A(p): FPR and TPR at the coverage threshold, policy R.
    ap = read("a_of_p_seeds.csv")
    parts.append(summarize(ap, ["lam", "config", "extrap"], "FPR_cov_R", n_norm_eval,
                           "FPR_cov_R", "a_of_p_seeds", "eval", n_seeds))
    parts.append(summarize(ap, ["lam", "config", "extrap"], "TPR_cov_R", n_atk_eval,
                           "TPR_cov_R", "a_of_p_seeds", "eval", n_seeds))

    # Test subsample: ASR per cell, and clean FPR (repeated in every variant row, so deduplicated).
    tf = read("test_final_seeds.csv")
    if not (tf["n_atk"] == n_atk_test).all():
        sys.exit("[stop] test_final_seeds.csv: n_atk differs from test_final_run.json")
    parts.append(summarize(tf, ["lam", "config", "extrap", "variant", "eps"], "ASR", "n_det",
                           "ASR", "test_final_seeds", "test", n_seeds))
    clean = tf.drop_duplicates(["lam", "N", "seed", "config", "extrap"])
    parts.append(summarize(clean, ["lam", "config", "extrap"], "clean_FPR_cov_R", n_norm_test,
                           "FPR_cov_R", "test_final_seeds", "test", n_seeds))

    # Classical control on the evaluation and validation sets (deterministic models, one row per cell).
    cc = read("classical_control.csv")
    parts.append(summarize(cc, ["set", "population", "model", "variant", "method", "eps"], "ASR", "n",
                           "ASR", "classical_control", "classical", 1))

    # Classical control on test: attack B with eps = 1, PGD and exhaustive search.
    tc = read("test_final_classical.csv")
    for col in ("ASR_B_pgd", "ASR_B_exhaustive"):
        sub = tc.dropna(subset=[col])
        parts.append(summarize(sub, ["model", "eps"], col, "n_detected",
                               col, "test_final_classical", "test", 1))

    # Post-hoc RF breakdown: cumulative lower bounds on the evaluation set.
    rf = read("rf_feasible_breakdown.csv")
    for col in ("ASRcum_sbytes_only", "ASRcum_tcprtt_only", "ASRcum_B_union"):
        parts.append(summarize(rf, ["eps"], col, "n", col, "rf_feasible_breakdown", "eval", 1))

    table = pd.concat(parts, ignore_index=True)
    table["commit"] = commit
    first = ["set", "source", "metric", "lam", "config", "extrap", "variant", "eps", "model",
             "population", "method", "N_kind", "n_rows", "rate", "sd_seeds", "n", "k",
             "wilson_lo", "wilson_hi", "half_width", "commit"]
    table = table[[c for c in first if c in table.columns]]
    table.to_csv(OUT, index=False)
    print(f"[out] {OUT.relative_to(ROOT)}: {len(table)} rows")

    print_main(table, "eval")
    print_main(table, "test")

    # Conservative bound for the replication criterion on attack B: largest upper Wilson bound.
    for set_name in ("eval", "test"):
        b = table[(table["set"] == set_name) & (table["metric"] == "ASR")
                  & (table["variant"] == "B") & (table["N_kind"] == "shots")]
        if len(b):
            top = b.loc[b["wilson_hi"].idxmax()]
            print(f"\n[B] {set_name}: largest upper Wilson bound of ASR(B) = {top['wilson_hi']:.4f} "
                  f"(lam={top['lam']:g}, {top['config']}/{top['extrap']}, eps={top['eps']:g}, "
                  f"rate {top['rate']:.4f})")

    # FPR at the coverage threshold: the evaluation range that the R(p) discussion quotes.
    f = table[(table["metric"] == "FPR_cov_R") & (table["N_kind"] == "shots")
              & np.isclose(table["lam"].astype(float), 24)]
    print("\n== FPR at coverage threshold, lambda = 24 (shots)")
    for _, r in f.iterrows():
        print(f"  {r['set']:5s} {r['config']}/{r['extrap']}: {fmt(r)}")

    # Classical control, evaluation set, own population, attack B: the rows behind the paper sentence.
    c = table[(table["source"] == "classical_control") & (table["set"] == "eval")
              & (table["population"] == "own") & (table["variant"] == "B")
              & np.isclose(table["eps"].astype(float), 1.0)]
    print("\n== Classical control, eval, own, B, eps = 1")
    for _, r in c.iterrows():
        print(f"  {r['model']:7s} {r['method']:11s} n={int(r['n'])}: {fmt(r)}")


if __name__ == "__main__":
    main()
