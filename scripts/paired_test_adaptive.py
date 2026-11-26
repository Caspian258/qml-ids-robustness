"""Post hoc paired test of the cell D = 0.063 (strong adaptive attack, FakeBrisbane lambda = 16).

scripts/run_adaptive_restarts_brisbane_readout.py found, with the strong adaptive attack
(5 starts x 50 steps, eps = 0.372, exact values) on the same 300 flows,
    D = ASR_strong(FakeBrisbane, lambda = 16, readout) - ASR_strong(FakeBrisbane, lambda = 16, none)
      = 190 / 300 - 171 / 300 = 0.063.
The 300 flows are paired (the same flows in both cells) and contain only 258 distinct input
vectors, so a flow-level analysis treats repeated inputs as independent. This script quantifies
the uncertainty of D both ways. It is post hoc: no attack, no simulation, no threshold. It only
reads the stored per-flow outcomes of results/adaptive_restarts_run.json (no QEM) and
results/adaptive_brisbane_readout_run.json (readout), and the evaluation data, through setup()
of scripts/run_cairo_sensitivity.py, to group the flows by input vector.

Protocol, fixed and versioned before any result is seen:
  - Outcomes: the strong attack per-flow outcomes ("strong_evaded") of both JSONs.
  - Paired 2 x 2 table over flows: b = evaded only with readout, c = evaded only without QEM;
    exact two-sided McNemar test (binomial test of min(b, c) out of b + c with p = 1/2).
    Expected check value: b = 20, c = 1, p ~ 2.1e-5.
  - 95 % CI of D by paired bootstrap over flows: 20,000 replicates, np.random.default_rng(0),
    each replicate draws 300 flow indices with replacement and keeps both outcomes of each flow.
  - 95 % CI of D by cluster bootstrap: the 258 distinct input vectors are resampled with
    replacement (20,000 replicates, np.random.default_rng(0)) and each one brings all its flows;
    D of a replicate = (readout evasions - no-QEM evasions) / (number of flows drawn).
  - Both CIs are percentile intervals (2.5 % and 97.5 % quantiles, numpy default "linear").
  - Exact McNemar over distinct vectors: a vector counts as evaded in a cell if the majority of
    its flows is evaded there (a tie counts as not evaded). The number of vectors whose flows
    have mixed outcomes (in either cell) is reported.
  - Decision rule, fixed before running, on the cluster bootstrap CI [lo, hi]:
        lo > 0.05                 -> "clearly above the tolerance"
        0 < lo <= 0.05 <= hi      -> "a real difference, of a size compatible with the tolerance"
        0 < lo and hi < 0.05      -> "a real difference, smaller than the tolerance"
        lo <= 0                   -> "not distinguishable from zero with these data"
    The four cases cover every possible CI.
    The tolerance 0.05 is CRIT4_DELTA of run_cairo_sensitivity.py.

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree (full run); the attack_index of both JSONs are equal; eps and the
       evaluation-set SHA-256 and ideal fingerprints of both JSONs equal those of setup();
       the per-flow outcomes give 171 / 300 (no QEM, strong) and 190 / 300 (readout, strong);
       258 distinct input vectors among the 300 flows
  [0b] full run only: b = 20, c = 1 and the exact McNemar p-value within 1 % of 2.1e-5

Mode that writes nothing, computes no new metric and may run with a dirty tree:
  --checks-only  [0a]

Outputs: results/paired_test_adaptive.csv (one row per analysis),
         results/paired_test_adaptive_run.json (commit, inputs, checks, results, rule),
         results/paired_test_adaptive_log.txt (console output, written with tee).
"""

import argparse
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from scripts import run_a_of_p as ap
from scripts import run_adaptive_restarts as rs
from scripts import run_adaptive_restarts_brisbane_readout as br
from scripts import run_cairo_sensitivity as cs

NO_QEM_JSON = rs.OUT_JSON                      # results/adaptive_restarts_run.json
READOUT_JSON = br.OUT_JSON                     # results/adaptive_brisbane_readout_run.json
NO_QEM_NAME = "FakeBrisbane/lam16/none"        # key of the no-QEM cell in NO_QEM_JSON
EXPECTED = {"n_none": 171, "n_readout": 190, "n_flows": 300, "n_distinct": 258}
EXPECTED_BC, EXPECTED_P, P_RTOL = (20, 1), 2.1e-5, 0.01
N_BOOT, BOOT_SEED, LEVEL = 20_000, 0, 0.95
TOL = cs.CRIT4_DELTA                           # 0.05
OUT_CSV = "results/paired_test_adaptive.csv"
OUT_JSON = "results/paired_test_adaptive_run.json"


def mcnemar_exact(ro, no):
    # mcnemar_exact: paired 2 x 2 table of two boolean outcome vectors; b = only `ro` true,
    # c = only `no` true; exact two-sided p-value of the binomial test of b against b + c, p = 1/2
    b, c = int(np.sum(ro & ~no)), int(np.sum(no & ~ro))
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)
    return {"both": int(np.sum(ro & no)), "b_readout_only": b, "c_none_only": c,
            "neither": int(np.sum(~ro & ~no)), "p_exact": p}


def percentile_ci(reps):
    # percentile_ci: (lower, upper) percentile interval of the bootstrap replicates at LEVEL
    a = (1 - LEVEL) / 2
    lo, hi = np.quantile(reps, [a, 1 - a])
    return float(lo), float(hi)


def paired_bootstrap(diff):
    # paired_bootstrap: replicates of D = mean(diff) drawing flows with replacement, where
    # diff = readout outcome - no-QEM outcome per flow (-1, 0 or 1); one default_rng(BOOT_SEED)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    return diff[idx].mean(axis=1)


def cluster_bootstrap(diff, group):
    # cluster_bootstrap: replicates of D drawing the distinct input vectors (clusters) with
    # replacement; each drawn vector brings all its flows, so D = sum of diff / number of flows
    # drawn; one default_rng(BOOT_SEED)
    n_groups = group.max() + 1
    g_sum = np.bincount(group, weights=diff, minlength=n_groups)
    g_size = np.bincount(group, minlength=n_groups).astype(float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n_groups, size=(N_BOOT, n_groups))
    return g_sum[idx].sum(axis=1) / g_size[idx].sum(axis=1)


def majority(ev, group):
    # majority: per distinct vector, True if more than half of its flows are evaded (tie = False)
    n_groups = group.max() + 1
    k = np.bincount(group, weights=ev.astype(float), minlength=n_groups)
    size = np.bincount(group, minlength=n_groups)
    return 2 * k > size


def mixed(ev, group):
    # mixed: per distinct vector, True if its flows do not all have the same outcome
    n_groups = group.max() + 1
    k = np.bincount(group, weights=ev.astype(float), minlength=n_groups)
    size = np.bincount(group, minlength=n_groups)
    return (k > 0) & (k < size)


def decide(lo, hi):
    # decide: the decision rule of the docstring on the cluster bootstrap CI [lo, hi]
    if lo > TOL:
        return "clearly above the tolerance"
    if lo <= 0:
        return "not distinguishable from zero with these data"
    if hi >= TOL:
        return "a real difference, of a size compatible with the tolerance"
    return "a real difference, smaller than the tolerance"


def main():
    # main: mode selection, check [0a], analyses, check [0b], rule and outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true", help="[0a] only; no new metric, writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()

    # [0a] both stored runs: same flows, same data, expected counts; grouping by input vector
    none_run, ro_run = json.load(open(NO_QEM_JSON)), json.load(open(READOUT_JSON))
    ctx = cs.setup()
    for label, run in (("adaptive_restarts", none_run), ("adaptive_brisbane_readout", ro_run)):
        assert run["val_csv_sha256"] == ctx.val_sha, f"[0a] val.csv differs from the run of {label}"
        assert run["ideal_perturbation_sha256"] == ctx.fps, f"[0a] ideal perturbations differ from {label}"
    assert none_run["eps"] == ro_run["eps"], "[0a] eps differs between the two runs"
    sel = np.asarray(none_run["flows"]["attack_index"])
    assert sel.tolist() == ro_run["flows"]["attack_index"], "[0a] attack_index differs between the two JSONs"
    no = rs.from_bits(none_run["per_flow"][NO_QEM_NAME]["strong_evaded"])
    ro = rs.from_bits(ro_run["per_flow"]["strong_evaded"])
    n = len(sel)
    assert n == len(no) == len(ro) == EXPECTED["n_flows"], f"[0a] {n} flows, outcomes {len(no)}, {len(ro)}"
    assert int(no.sum()) == EXPECTED["n_none"], f"[0a] no-QEM strong evasions {no.sum()} != {EXPECTED['n_none']}"
    assert int(ro.sum()) == EXPECTED["n_readout"], f"[0a] readout strong evasions {ro.sum()} != {EXPECTED['n_readout']}"
    X0 = ctx.ang_ev[ctx.atk][sel]
    _, group = np.unique(X0, axis=0, return_inverse=True)
    group = group.ravel()
    n_distinct = int(group.max() + 1)
    assert n_distinct == EXPECTED["n_distinct"], f"[0a] {n_distinct} distinct input vectors"
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; runs {none_run['commit']} (no QEM) and "
          f"{ro_run['commit']} (readout); same attack_index ({n} flows); strong evasions {no.sum()}/{n} (no QEM), "
          f"{ro.sum()}/{n} (readout); {n_distinct} distinct input vectors; eps = {none_run['eps']} "
          f"({time.time() - t0:.0f} s)")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no new metric was computed and nothing was written.")
        return

    # Flow-level analyses: McNemar, paired bootstrap
    diff = ro.astype(float) - no.astype(float)
    D = float(diff.mean())
    flow = mcnemar_exact(ro, no)
    assert (flow["b_readout_only"], flow["c_none_only"]) == EXPECTED_BC, \
        f"[0b] b = {flow['b_readout_only']}, c = {flow['c_none_only']}; expected {EXPECTED_BC}"
    assert abs(flow["p_exact"] - EXPECTED_P) <= P_RTOL * EXPECTED_P, f"[0b] p = {flow['p_exact']:.3e}"
    print(f"[0b] OK b = {flow['b_readout_only']}, c = {flow['c_none_only']}, exact McNemar p = {flow['p_exact']:.3e}")
    ci_flow = percentile_ci(paired_bootstrap(diff))

    # Vector-level analyses: cluster bootstrap, McNemar on majority outcomes
    ci_cluster = percentile_ci(cluster_bootstrap(diff, group))
    vec = mcnemar_exact(majority(ro, group), majority(no, group))
    sizes = np.bincount(group)
    mix_ro, mix_no = mixed(ro, group), mixed(no, group)
    n_mixed = {"readout": int(mix_ro.sum()), "none": int(mix_no.sum()), "either": int((mix_ro | mix_no).sum())}
    verdict = decide(*ci_cluster)

    # Outputs
    rows = [{"analysis": "flows: exact McNemar", "unit": "flow", "n_units": n, **flow, "D": D,
             "ci_lo": np.nan, "ci_hi": np.nan},
            {"analysis": "flows: paired bootstrap", "unit": "flow", "n_units": n, "D": D,
             "ci_lo": ci_flow[0], "ci_hi": ci_flow[1]},
            {"analysis": "vectors: cluster bootstrap", "unit": "distinct vector", "n_units": n_distinct, "D": D,
             "ci_lo": ci_cluster[0], "ci_hi": ci_cluster[1]},
            {"analysis": "vectors: exact McNemar (majority)", "unit": "distinct vector", "n_units": n_distinct, **vec,
             "D": (vec["b_readout_only"] - vec["c_none_only"]) / n_distinct, "ci_lo": np.nan, "ci_hi": np.nan}]
    df = pd.DataFrame(rows).assign(verdict=verdict, commit=commit)
    df.to_csv(OUT_CSV, index=False)
    meta = {"commit": commit, "dirty": dirty, "post_hoc": True,
            "inputs": {"no_qem": {"file": NO_QEM_JSON, "commit": none_run["commit"], "cell": NO_QEM_NAME},
                       "readout": {"file": READOUT_JSON, "commit": ro_run["commit"], "cell": "FakeBrisbane/lam16/readout"}},
            "val_csv_sha256": ctx.val_sha, "eps": none_run["eps"], "attack": none_run["attack"],
            "flows": {"n": n, "n_distinct_vectors": n_distinct, "attack_index": sel.tolist(),
                      "vector_of_flow": group.tolist(), "vector_sizes": {int(k): int(v) for k, v in
                                                                       zip(*np.unique(sizes, return_counts=True))}},
            "bootstrap": {"replicates": N_BOOT, "seed": BOOT_SEED, "level": LEVEL, "interval": "percentile (numpy linear)"},
            "results": {"D": D, "n_readout": int(ro.sum()), "n_none": int(no.sum()), "mcnemar_flows": flow,
                        "ci_paired_flows": list(ci_flow), "ci_cluster_vectors": list(ci_cluster),
                        "mcnemar_vectors_majority": vec, "n_vectors_mixed_outcomes": n_mixed},
            "checks": {"0a": "same attack_index; 171/300 and 190/300; 258 distinct vectors; data = setup()",
                       "0b": {"b": flow["b_readout_only"], "c": flow["c_none_only"], "p": flow["p_exact"]}},
            "rule": {"tolerance": TOL, "on": "cluster bootstrap CI", "verdict": verdict},
            "elapsed_s": round(time.time() - t0, 1), "versions": {p: version(p) for p in cs.VERSIONS + ("scipy",)}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    pd.set_option("display.width", 220)
    cols = ["analysis", "n_units", "both", "b_readout_only", "c_none_only", "neither", "p_exact", "D", "ci_lo", "ci_hi"]
    print(f"\nFakeBrisbane lambda = 16, eps = {none_run['eps']}, strong attack (5 x 50), readout vs no QEM:")
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"\nVectors with mixed outcomes among their flows: readout {n_mixed['readout']}, no QEM {n_mixed['none']}, "
          f"either {n_mixed['either']} (of {n_distinct}; {int(np.sum(sizes > 1))} vectors have more than one flow)")
    print(f"\nRule (cluster bootstrap CI [{ci_cluster[0]:.4f}, {ci_cluster[1]:.4f}], tolerance {TOL}) -> {verdict}")
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
