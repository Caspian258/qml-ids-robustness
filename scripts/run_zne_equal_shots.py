"""ZNE with the same total number of shots: A(p) and R(p) on FakeBrisbane, 1,365 shots per fold.

In A(p) and R(p) (scripts/run_a_of_p.py, scripts/run_r_of_p.py) every fold factor c = 1, 3, 5
receives 4,096 shots, so the ZNE configurations use 3 x 4,096 = 12,288 shots per flow against
4,096 for the configurations without ZNE. The paper lists this as a limitation. This script
repeats the ZNE configurations with 1,365 shots per fold factor (4,095 in total), so that ZNE and
no-ZNE use the same budget. It imports the existing pipeline unchanged (run_a_of_p.py,
run_r_of_p.py, run_cairo_sensitivity.py, run_adaptive_attack.py and src/) and modifies none of it.

Protocol, fixed and versioned before any result is seen:
  - FakeBrisbane, the same chain, transpilation, noise model scaled by lambda, analytic readout,
    fold factors c = 1, 3, 5 and calibration preps as A(p) and R(p); lambda in the 8 values of
    run_a_of_p.py; seeds 42-46.
  - ZNE configurations: zne / richardson, zne / linear, both / richardson, both / linear (z_by_config
    of run_a_of_p.py). Each fold factor gets 1,365 shots for the validation subsample, the
    evaluation set and the attacked flows. The readout calibration keeps 4,096 shots (the same
    calibration samples as A(p) and R(p)).
  - Generators: the same as A(p) and R(p), only the number of shots changes:
        validation / evaluation [seed, lam_code, SET_CODE[set], c]
        calibration             [seed, lam_code, SET_CODE["cal"], k]                 (4,096 shots)
        attacked flows          [seed, lam_code, ADV_CODE, c, VAR_CODE[v], eps_idx[eps]]
  - Configurations without ZNE (none, readout): the stored 4,096-shot rows of
    results/a_of_p_seeds.csv and results/r_of_p_seeds.csv, not recomputed.
  - Metrics, same definitions as A(p) and R(p): clean metrics of evaluate() of run_a_of_p.py (AUC,
    coverage FPR, ...), policy R threshold chosen on the validation subsample with the same
    configuration and shots; adv_metrics of run_r_of_p.py for the floor (eps = 0, new samples),
    the free attack at eps = 0.372 and 1.0 and B at eps = 1.0 (the stored ideal perturbations,
    checked against the fingerprints of results/r_of_p_run.json). Other eps values are not run.
  - Exact distributions are recomputed in memory for each lambda and not stored.
  - Decision rule, fixed now, on means over the 5 seeds (ZNE at 1,365 shots per fold vs the stored
    4,096-shot rows without ZNE):
      (a) AUC(both / richardson) < AUC(readout) at lambda = 16 and at lambda = 24
      (b) floor(both / richardson) > floor(readout) at lambda = 0
      (c) AUC(zne / richardson) < AUC(none) at lambda = 16
    All three keep their direction -> "the limitation becomes a result"; if any is reversed ->
    "reversed: <claims>" and the paper must say so with the number. The same three comparisons
    on the stored 4,096-per-fold rows are printed as reference.

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree (full run); setup() of run_cairo_sensitivity.py (evaluation set SHA-256,
       ideal perturbations = R(p) fingerprints); FakeBrisbane chain = results/r_of_p_run.json;
       the stored rows needed by the rule (none and readout, every lambda and seed, A(p) and the
       floor of R(p)) exist and are unique
  [0b] lambda = 0: the exact validation AUC equals Phase 1 (AUC_TOL of run_a_of_p.py)
  [0c] with 4,096 shots per fold, the ZNE rows of a_of_p_seeds.csv (AUC, F1@0.5, F1, TPR and FPR at
       the coverage threshold) and of r_of_p_seeds.csv (thr_cov_R, n_det, ASR, TPR_adv, AUC_adv of
       the four keys) are reproduced for every seed (<= 1e-12). --checks-only: lambda = 0 and 16;
       full run: every lambda, before its 1,365-shot rows are computed

Mode that writes nothing, computes no new metric and may run with a dirty tree:
  --checks-only  [0a], [0b] and [0c] at lambda = 0 and 16

Outputs: results/zne_equal_shots.csv (one row per lambda, seed, ZNE configuration and attack key),
         results/zne_equal_shots_run.json (commit, checks, rule, means, times, versions),
         results/zne_equal_shots_log.txt (console output, written with tee).
"""

import argparse
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts import run_a_of_p as ap
from scripts import run_adaptive_attack as aa
from scripts import run_cairo_sensitivity as cs
from scripts import run_r_of_p as rr

SHOTS_FOLD = 1365                              # per fold factor: 3 x 1,365 = 4,095
SHOTS_CAL = ap.SHOTS                           # 4,096, readout calibration as in A(p) and R(p)
ZNE_CONFIGS = (("zne", "richardson"), ("zne", "linear"), ("both", "richardson"), ("both", "linear"))
A_COLS = ("AUC", "F1_at_0.5", "F1_cov_R", "TPR_cov_R", "FPR_cov_R")
R_COLS = ("thr_cov_R", "n_det", "ASR", "TPR_adv", "AUC_adv")
CHECK_LAMS = (0.0, 16.0)                       # [0c] in --checks-only
REPRO_TOL = 1e-12
OUT_CSV = "results/zne_equal_shots.csv"
OUT_JSON = "results/zne_equal_shots_run.json"


def sample_shots(p, rng, shots):
    # sample_shots: relative frequencies of `shots` shots per row, Multinomial(shots, p); the same
    # operations as ap.sample, with the number of shots as an argument (ap.sample uses ap.SHOTS)
    p = np.clip(p, 0, None)
    p = p / p.sum(axis=1, keepdims=True)
    return rng.multinomial(shots, p) / shots


def distributions(bk, folded, ctx, lam):
    # distributions: exact distributions after the analytic readout of one lambda, for the
    # validation and evaluation sets and every attack key, for each fold factor, and the two
    # calibration distributions (same calls as run_r_of_p.py)
    model = ap.build_noise_model(bk.b, lam, bk.chain)
    A = ap.forward_mats(bk.b, bk.chain, lam)
    P = {(s, c): ap.apply_tensored(ap.exact_probs(folded[c], bk.params, ctx.values[s], bk.chain, model), A)
         for s in ("val", "eval") for c in ap.FACTORS}
    P_cal = [ap.apply_tensored(ap.exact_probs(pc, None, None, bk.chain, model), A)[0] for pc in bk.preps]
    P_adv = {("none", 0.0): {c: P["eval", c][ctx.atk] for c in ap.FACTORS}}
    for k, X in ctx.pert.items():
        P_adv[k] = {c: ap.apply_tensored(ap.exact_probs(folded[c], bk.params, rr.with_theta(X, ctx.theta),
                                                        bk.chain, model), A) for c in ap.FACTORS}
    return P, P_cal, P_adv


def seed_rows(lam, seed, P, P_cal, P_adv, ctx, shots):
    # seed_rows: A(p) and R(p) rows of the ZNE configurations for one lambda and seed with `shots`
    # shots per fold factor; calibration with SHOTS_CAL shots; generators of run_r_of_p.py
    lam_code = int(round(lam * 10))
    rng = lambda *code: np.random.default_rng([seed, lam_code, *code])
    probs = {(s, c): sample_shots(P[s, c], rng(ap.SET_CODE[s], c), shots) for s in ("val", "eval") for c in ap.FACTORS}
    cal = [sample_shots(P_cal[k][None, :], rng(ap.SET_CODE["cal"], k), SHOTS_CAL)[0] for k in (0, 1)]
    probs_adv = {(v, e): {c: sample_shots(P_adv[v, e][c], rng(rr.ADV_CODE, c, rr.VAR_CODE[v], ctx.eps_idx[e]), shots)
                          for c in ap.FACTORS} for v, e in ctx.keys}
    mats = ap.readout_matrices(cal[0], cal[1], ap.N)
    z = {s: ap.z_by_config({c: probs[s, c] for c in ap.FACTORS}, mats) for s in ("val", "eval")}
    z_adv = {k: ap.z_by_config(probs_adv[k], mats) for k in ctx.keys}
    rows_a, rows_r = [], []
    for cfg, extrap in ZNE_CONFIGS:
        base = {"lam": lam, "N": shots, "seed": seed, "config": cfg, "extrap": extrap}
        rows_a.append({**base, **ap.evaluate(ctx.y_val, z["val"][cfg, extrap], ctx.y_ev, z["eval"][cfg, extrap],
                                             ctx.z_ideal_ev, ctx.thr_f)})
        thr = ap.choose_thresholds(ctx.y_val, ap.score(z["val"][cfg, extrap]))["thr_cov"]
        s_ev = ap.score(z["eval"][cfg, extrap])
        for v, e in ctx.keys:
            rows_r.append({**base, "variant": v, "eps": e, "thr_cov_R": thr,
                           **rr.adv_metrics(s_ev[ctx.atk], ap.score(z_adv[v, e][cfg, extrap]), s_ev[~ctx.atk],
                                            thr, ctx.fam_atk)})
    return rows_a, rows_r


def stored(path, keys):
    # stored: shot rows (seed >= 0) of a results CSV indexed by `keys`, eps rounded to 6 decimals
    df = pd.read_csv(path, float_precision="round_trip")
    df = df[df["seed"] >= 0]
    if "eps" in df:
        df = df.assign(eps=df["eps"].round(6))
    return df.set_index(list(keys))


def check_repro(rows_a, rows_r, ref_a, ref_r):
    # check_repro: [0c] the 4,096-shot ZNE rows equal the stored rows of A(p) and R(p); returns the
    # largest absolute difference
    worst = 0.0
    for r in rows_a:
        ref = ref_a.loc[(r["lam"], r["seed"], r["config"], r["extrap"])]
        for col in A_COLS:
            d = abs(float(r[col]) - float(ref[col]))
            assert d <= REPRO_TOL, f"[0c] A(p) {col} lam {r['lam']} seed {r['seed']} {r['config']}/{r['extrap']}: {d:.2e}"
            worst = max(worst, d)
    for r in rows_r:
        ref = ref_r.loc[(r["lam"], r["seed"], r["config"], r["extrap"], r["variant"], round(r["eps"], 6))]
        for col in R_COLS:
            d = abs(float(r[col]) - float(ref[col]))
            assert d <= REPRO_TOL, (f"[0c] R(p) {col} lam {r['lam']} seed {r['seed']} {r['config']}/{r['extrap']} "
                                    f"{r['variant']}@{r['eps']}: {d:.2e}")
            worst = max(worst, d)
    return worst


def apply_rule(new_a, new_r, ref_a, ref_r):
    # apply_rule: the three claims on means over seeds; ZNE values from `new_*`, no-ZNE values from
    # the stored rows. Returns the claim values, the verdict and the same claims on the stored rows
    def auc(df, lam, cfg, extrap):
        # auc: mean AUC over seeds of one lambda and configuration
        return float(df[(df["lam"] == lam) & (df["config"] == cfg) & (df["extrap"] == extrap)]["AUC"].mean())

    def floor(df, lam, cfg, extrap):
        # floor: mean floor ASR (variant none, eps = 0) over seeds of one lambda and configuration
        return float(df[(df["lam"] == lam) & (df["config"] == cfg) & (df["extrap"] == extrap)
                        & (df["variant"] == "none")]["ASR"].mean())

    def claims(za, zr):
        # claims: (zne value, reference value, direction kept) of the three claims
        out = {}
        for lam in (16.0, 24.0):
            z, r = auc(za, lam, "both", "richardson"), auc(ref_a, lam, "readout", "-")
            out[f"a_lam{lam:g}"] = {"zne": z, "ref": r, "kept": z < r, "claim": "AUC both/richardson < AUC readout"}
        z, r = floor(zr, 0.0, "both", "richardson"), floor(ref_r, 0.0, "readout", "-")
        out["b_lam0"] = {"zne": z, "ref": r, "kept": z > r, "claim": "floor both/richardson > floor readout"}
        z, r = auc(za, 16.0, "zne", "richardson"), auc(ref_a, 16.0, "none", "-")
        out["c_lam16"] = {"zne": z, "ref": r, "kept": z < r, "claim": "AUC zne/richardson < AUC none"}
        return out

    new = claims(new_a, new_r)
    old = claims(ref_a, ref_r)
    reversed_ = [k for k, v in new.items() if not v["kept"]]
    verdict = "the limitation becomes a result" if not reversed_ else "reversed: " + ", ".join(reversed_)
    return new, old, verdict


def main():
    # main: mode selection, checks [0a]-[0c], lambda sweep with 1,365 shots per fold, rule, outputs
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true",
                        help=f"[0a]-[0c] at lambda in {CHECK_LAMS}; no new metric, writes nothing")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] git tree has changes outside results/: version the script before running it.")
    t0 = time.time()
    times = {}

    # [0a] data, perturbations, backend, stored rows
    ctx = cs.setup()
    bk = aa.build_backends(ctx)["FakeBrisbane"]
    folded = {c: ap.fold_global(bk.tqc, c) for c in ap.FACTORS}
    ref_a = stored(ap.OUT_CSV, ("lam", "seed", "config", "extrap"))
    ref_r = stored(rr.OUT_CSV, ("lam", "seed", "config", "extrap", "variant", "eps"))
    assert ref_a.index.is_unique and ref_r.index.is_unique, "[0a] stored rows are not unique"
    for lam in ap.LAMBDAS:
        for seed in ap.SEEDS:
            for cfg, extrap in (("none", "-"), ("readout", "-")) + ZNE_CONFIGS:
                assert (lam, seed, cfg, extrap) in ref_a.index, f"[0a] A(p) row missing: {lam}, {seed}, {cfg}/{extrap}"
                for v, e in ctx.keys:
                    assert (lam, seed, cfg, extrap, v, round(e, 6)) in ref_r.index, \
                        f"[0a] R(p) row missing: {lam}, {seed}, {cfg}/{extrap}, {v}@{e}"
    times["0a"] = round(time.time() - t0, 1)
    print(f"[0a] commit {commit}, tree {'dirty' if dirty else 'clean'}; FakeBrisbane chain {bk.chain} = R(p); "
          f"evaluation set and ideal perturbations = R(p) (SHA-256); keys {[f'{v}@{e}' for v, e in ctx.keys]}; "
          f"stored rows present for {len(ap.LAMBDAS)} lambdas x {len(ap.SEEDS)} seeds ({times['0a']:.0f} s)")

    rows_a, rows_r, checks = [], [], {}
    for lam in (CHECK_LAMS if args.checks_only else ap.LAMBDAS):
        t1 = time.time()
        P, P_cal, P_adv = distributions(bk, folded, ctx, lam)
        t_dist = time.time() - t1
        if lam == 0.0:                                         # [0b] Phase 1 validation AUC
            auc0 = roc_auc_score(ctx.y_val, ap.score(ap.parity(P["val", 1], ap.N)))
            assert abs(auc0 - ctx.info["AUC"]) < ap.AUC_TOL, f"[0b] lam = 0: AUC {auc0} vs Phase 1 {ctx.info['AUC']}"
            print(f"[0b] OK lam = 0: exact validation AUC {auc0:.6f} = Phase 1")
        # [0c] 4,096 shots per fold reproduce the stored ZNE rows
        rep_a, rep_r = [], []
        for seed in ap.SEEDS:
            a, r = seed_rows(lam, seed, P, P_cal, P_adv, ctx, ap.SHOTS)
            rep_a += a
            rep_r += r
        checks[f"0c_lam{lam:g}"] = check_repro(rep_a, rep_r, ref_a, ref_r)
        msg = (f"[0c] OK lam = {lam:<4g} 4,096 shots per fold reproduce the stored ZNE rows of A(p) and R(p) "
               f"(4 configurations x 5 seeds, {len(ctx.keys)} keys; max {checks[f'0c_lam{lam:g}']:.1e})")
        if not args.checks_only:                               # equal-shot rows, only in the full run
            for seed in ap.SEEDS:
                a, r = seed_rows(lam, seed, P, P_cal, P_adv, ctx, SHOTS_FOLD)
                rows_a += a
                rows_r += r
        times[f"lam{lam:g}"] = {"distributions": round(t_dist, 1), "total": round(time.time() - t1, 1)}
        print(f"{msg} ({times[f'lam{lam:g}']['total']:.0f} s, of which {t_dist:.0f} s exact distributions)")
    if args.checks_only:
        print(f"Checks finished ({time.time() - t0:.0f} s); no 1,365-shot metric was computed and nothing was written.")
        return

    # Rule and outputs
    new_a, new_r = pd.DataFrame(rows_a), pd.DataFrame(rows_r)
    new, old, verdict = apply_rule(new_a, new_r, ref_a.reset_index(), ref_r.reset_index())
    out = new_r.merge(new_a, on=["lam", "N", "seed", "config", "extrap"], suffixes=("", "_clean"))
    out.assign(commit=commit).to_csv(OUT_CSV, index=False)
    sh_a = ref_a.reset_index()
    sh_a = sh_a[sh_a["config"].isin(["none", "readout"]) & (sh_a["extrap"] == "-")]
    sh_r = ref_r.reset_index()
    sh_r = sh_r[sh_r["config"].isin(["none", "readout"]) & (sh_r["extrap"] == "-")]
    means = {"AUC": pd.concat([new_a.assign(src="1365/fold"), sh_a.assign(src="4096 stored")])
                      .groupby(["lam", "config", "extrap", "src"])["AUC"].agg(["mean", "std"]).reset_index(),
             "FPR_cov_R": pd.concat([new_a.assign(src="1365/fold"), sh_a.assign(src="4096 stored")])
                            .groupby(["lam", "config", "extrap", "src"])["FPR_cov_R"].agg(["mean", "std"]).reset_index()}
    adv = pd.concat([new_r.assign(src="1365/fold"), sh_r.assign(src="4096 stored")])
    adv = adv.assign(key=adv["variant"] + "@" + adv["eps"].round(4).astype(str))
    means["ASR"] = adv.groupby(["lam", "config", "extrap", "src", "key"])["ASR"].mean().unstack("key").reset_index()
    meta = {"commit": commit, "dirty": dirty, "backend": "FakeBrisbane", "chain": list(bk.chain),
            "val_csv_sha256": ctx.val_sha, "ideal_perturbation_sha256": ctx.fps,
            "lambdas": list(ap.LAMBDAS), "seeds": list(ap.SEEDS), "factors": list(ap.FACTORS),
            "shots_per_fold": SHOTS_FOLD, "shots_total_zne": SHOTS_FOLD * len(ap.FACTORS), "shots_calibration": SHOTS_CAL,
            "zne_configs": [list(c) for c in ZNE_CONFIGS], "keys": [f"{v}@{e}" for v, e in ctx.keys],
            "reference_rows": {"A": ap.OUT_CSV, "R": rr.OUT_CSV, "configs": ["none/-", "readout/-"], "shots": ap.SHOTS},
            "checks": {"0a": "setup fingerprints; chain = R(p); stored rows present", "0b": "lam = 0 AUC = Phase 1",
                       "0c_max_diff": checks},
            "rule": {"claims_1365_per_fold": new, "claims_stored_4096_per_fold": old, "verdict": verdict},
            "means": {k: v.to_dict(orient="records") for k, v in means.items()},
            "phase_seconds": times, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in cs.VERSIONS}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    pd.set_option("display.width", 250)
    for k, df in means.items():
        print(f"\n{k}, mean over {len(ap.SEEDS)} seeds (ZNE at {SHOTS_FOLD} shots per fold; none / readout stored at {ap.SHOTS}):")
        if k == "ASR":
            print(df.round(4).to_string(index=False))
        else:
            print(df.pivot_table(index="lam", columns=["config", "extrap", "src"], values="mean").round(4).to_string())
    print("\nRule (means over seeds):")
    for key in new:
        n, o = new[key], old[key]
        print(f"  ({key}) {n['claim']}: {n['zne']:.4f} vs {n['ref']:.4f} -> {'kept' if n['kept'] else 'REVERSED'}"
              f"   [stored 4,096 per fold: {o['zne']:.4f} vs {o['ref']:.4f}, {'kept' if o['kept'] else 'REVERSED'}]")
    print(f"Verdict: {verdict}")
    print(f"\nOutputs: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
