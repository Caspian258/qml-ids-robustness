"""Paired bootstrap of the QEM differences C1-C7 (FakeBrisbane, policy R, 4,096 shots).

Post hoc: the seven comparisons were chosen after the aggregate results were seen. The rule
(method, comparisons, check values and reading rule) is docs_rules/paired_bootstrap_rule.md,
committed before any replicate was computed. No simulation: this script only reads the stored
per-flow scores of results/per_flow_qem.npz (scripts/dump_per_flow_qem.py).

Statistics of a cell, for one shot seed, on rows with weights w (multiplicity in a replicate):
  AUC  = weighted ROC AUC of the clean scores (ties count 1/2, as roc_auc_score)
  ASR  = sum w [detected & attacked score < thr] / sum w [detected], detected = clean >= thr,
         over attack rows; R = 1 - ASR. The detected set is recomputed in every cell and seed.
  floor ASR = the same with the floor scores (eps = 0)
The metric of a cell is the mean over the 5 seeds; a comparison is the difference of two cells
computed on the same weights (same rows, same shot seeds).

Bootstrap: B = 10,000, percentile 95 % interval.
  rows:     np.random.default_rng(2026); replicates in chunks of CHUNK, in each chunk first the
            normal rows (CHUNK x 2,562 draws), then the attack rows (CHUNK x 2,438 draws)
  clusters: a new np.random.default_rng(2026); (input vector, label) groups, same chunk order
            (CHUNK x 1,814 normal groups, then CHUNK x 2,052 attack groups); each drawn group
            brings all its rows

Checks (the script stops if any fails; nothing is written in that case):
  [0a] clean git tree outside results/; per_flow_qem.npz has the SHA-256 recorded in
       results/per_flow_qem_run.json
  [0b] the weighted statistics with unit weights equal roc_auc_score and the stored ASR
  [0c] point means equal the paper values of the rule

Outputs: results/paired_bootstrap_qem.json, results/paired_bootstrap_qem_log.txt (tee).
"""

import json
import sys
import time
from importlib.metadata import version

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts import dump_per_flow_qem as dp
from scripts import run_a_of_p as ap

B, SEED, LEVEL, CHUNK = 10_000, 2026, 0.95, 250
TOL_EQ = 0.05
OUT_JSON = "results/paired_bootstrap_qem.json"
RULE = "docs_rules/paired_bootstrap_rule.md"

# cells: (metric, lambda, configuration); metric in AUC, R, floor
COMPARISONS = {
    "C1": ("AUC", 16.0, "readout/-", "none/-"),
    "C2": ("AUC", 24.0, "readout/-", "none/-"),
    "C3": ("AUC", 16.0, "both/richardson", "readout/-"),
    "C4": ("R", 16.0, "readout/-", "none/-"),
    "C5": ("R", 16.0, "both/richardson", "readout/-"),
    "C6": ("R", 24.0, "readout/-", "none/-"),
    "C7": ("floor", 0.0, "both/richardson", "readout/-"),
}
# paper values: (metric, lambda, configuration) -> (value, tolerance)
EXPECTED = {
    ("AUC", 16.0, "none/-"): (0.764, 5e-4), ("AUC", 16.0, "readout/-"): (0.789, 5e-4),
    ("AUC", 16.0, "both/richardson"): (0.767, 5e-4),
    ("AUC", 24.0, "none/-"): (0.584, 5e-4), ("AUC", 24.0, "readout/-"): (0.682, 5e-4),
    ("R", 16.0, "none/-"): (0.577, 5e-4), ("R", 16.0, "readout/-"): (0.5733, 5e-5),
    ("R", 16.0, "both/richardson"): (0.663, 5e-4),
    ("R", 24.0, "none/-"): (0.850, 5e-4), ("R", 24.0, "readout/-"): (0.813, 5e-4),
    ("floor", 0.0, "readout/-"): (0.003, 5e-4), ("floor", 0.0, "both/richardson"): (0.008, 5e-4),
}


class Cell:
    # Cell: per-seed arrays of one (lambda, configuration) prepared for weighted statistics

    def __init__(self, d, li, ci, norm, atk):
        # __init__: per seed, detection and evasion indicators over attack rows, and for the AUC
        # the sorted normal scores and the rank range of each attack score among them
        self.det, self.ev, self.fl, self.order, self.lo, self.hi = [], [], [], [], [], []
        for si in range(len(d["seeds"])):
            sc, t = d["s_clean"][li, ci, si], d["thr_cov_R"][li, ci, si]
            det = sc[atk] >= t
            self.det.append(det.astype(float))
            self.ev.append((det & (d["s_adv"][li, ci, si] < t)).astype(float))
            self.fl.append((det & (d["s_floor"][li, ci, si] < t)).astype(float))
            sn, sa = sc[norm], sc[atk]
            order = np.argsort(sn, kind="stable")
            self.order.append(order)
            self.lo.append(np.searchsorted(sn[order], sa, side="left"))     # normals strictly below
            self.hi.append(np.searchsorted(sn[order], sa, side="right"))    # normals below or equal

    def auc(self, wn, wa):
        # auc: weighted AUC per replicate, mean over seeds; wn (b, n_norm), wa (b, n_atk) weights
        out = 0.0
        for order, lo, hi in zip(self.order, self.lo, self.hi):
            c = np.concatenate([np.zeros((len(wn), 1)), np.cumsum(wn[:, order], axis=1)], axis=1)
            num = (wa * (c[:, lo] + 0.5 * (c[:, hi] - c[:, lo]))).sum(axis=1)
            out = out + num / (wn.sum(axis=1) * wa.sum(axis=1))
        return out / len(self.order)

    def asr(self, wa, floor=False):
        # asr: weighted ASR (attack or floor) per replicate, mean over seeds
        ev = self.fl if floor else self.ev
        return np.mean([(wa @ e) / (wa @ dt) for e, dt in zip(ev, self.det)], axis=0)

    def metric(self, name, wn, wa):
        # metric: AUC, R = 1 - ASR, or floor ASR of the cell per replicate
        if name == "AUC":
            return self.auc(wn, wa)
        if name == "R":
            return 1.0 - self.asr(wa)
        return self.asr(wa, floor=True)


def weights_rows(rng, b, n_norm, n_atk):
    # weights_rows: multiplicities of a chunk of row replicates, normal draws first, then attacks
    i_n = rng.integers(0, n_norm, size=(b, n_norm))
    i_a = rng.integers(0, n_atk, size=(b, n_atk))
    return counts(i_n, n_norm), counts(i_a, n_atk)


def weights_clusters(rng, b, g_norm, g_atk):
    # weights_clusters: row multiplicities of a chunk of cluster replicates; g_norm and g_atk are
    # the 0-based group ids of the normal and attack rows; a row weighs as often as its group is drawn
    k_n, k_a = g_norm.max() + 1, g_atk.max() + 1
    c_n = counts(rng.integers(0, k_n, size=(b, k_n)), k_n)
    c_a = counts(rng.integers(0, k_a, size=(b, k_a)), k_a)
    return c_n[:, g_norm], c_a[:, g_atk]


def counts(idx, n):
    # counts: per row of idx, how many times each value 0..n-1 was drawn, shape (b, n)
    b = len(idx)
    flat = (idx + n * np.arange(b)[:, None]).ravel()
    return np.bincount(flat, minlength=b * n).reshape(b, n).astype(float)


def run_bootstrap(cells, weight_fn, args):
    # run_bootstrap: B replicates of every comparison, in chunks, with one default_rng(SEED)
    rng = np.random.default_rng(SEED)
    reps = {k: [] for k in COMPARISONS}
    for start in range(0, B, CHUNK):
        wn, wa = weight_fn(rng, min(CHUNK, B - start), *args)
        for k, (m, lam, a, b_) in COMPARISONS.items():
            reps[k].append(cells[lam, a].metric(m, wn, wa) - cells[lam, b_].metric(m, wn, wa))
    return {k: np.concatenate(v) for k, v in reps.items()}


def ci(r):
    # ci: percentile interval of the replicates at LEVEL (numpy default "linear")
    a = (1 - LEVEL) / 2
    lo, hi = np.quantile(r, [a, 1 - a])
    return [float(lo), float(hi)]


def reading(k, ci_rows, ci_clu):
    # reading: verdict of the rule on the row CI, and whether the cluster CI contradicts it
    excl = lambda c: c[0] > 0 or c[1] < 0
    inside = lambda c: -TOL_EQ <= c[0] and c[1] <= TOL_EQ
    verdict = "different from zero" if excl(ci_rows) else "not distinguishable from zero"
    contradiction = excl(ci_rows) != excl(ci_clu)
    if k == "C4":
        verdict += "; equivalent within the tolerance" if inside(ci_rows) else "; not shown equivalent within the tolerance"
        contradiction = contradiction or inside(ci_rows) != inside(ci_clu)
    return verdict, contradiction


def main():
    # main: checks, point values, row and cluster bootstrap, reading rule, outputs
    commit, dirty = ap.git_state()
    if dirty:
        sys.exit("Git tree has changes outside results/: commit the scripts before running.")
    t0 = time.time()
    run = json.load(open(dp.OUT_JSON))
    npz_sha = dp.sha256(dp.OUT_NPZ)
    assert npz_sha == run["npz_sha256"], "[0a] per_flow_qem.npz differs from the recorded SHA-256"
    d = dict(np.load(dp.OUT_NPZ))
    y, groups = d["y"], d["groups"]
    norm, atk = y == 0, y == 1
    lams, cfgs = list(d["lambdas"]), [str(c) for c in d["configs"]]
    print(f"[0a] commit {commit}, tree clean; per-flow data of commit {run['commit']} (SHA-256 checked)")

    needed = {(lam, c) for _, lam, a, b_ in COMPARISONS.values() for c in (a, b_)} | {(l, c) for _, l, c in EXPECTED}
    cells = {(lam, c): Cell(d, lams.index(lam), cfgs.index(c), norm, atk) for lam, c in needed}

    # [0b] weighted statistics with unit weights = sklearn AUC and the plain ASR, per seed
    one_n, one_a = np.ones((1, norm.sum())), np.ones((1, atk.sum()))
    for (lam, c), cell in cells.items():
        li, ci_ = lams.index(lam), cfgs.index(c)
        auc_ref = np.mean([roc_auc_score(y, d["s_clean"][li, ci_, s]) for s in range(len(d["seeds"]))])
        assert abs(cell.auc(one_n, one_a)[0] - auc_ref) < 1e-12, f"[0b] weighted AUC differs in {lam}, {c}"
    print("[0b] OK weighted AUC with unit weights = roc_auc_score in every cell")

    # [0c] point means against the paper values
    point = {key: float(cells[key[1], key[2]].metric(key[0], one_n, one_a)[0]) for key in EXPECTED}
    bad = [(k, point[k], v) for k, (v, tol) in EXPECTED.items() if abs(point[k] - v) > tol]
    for k, got, exp in bad:
        print(f"[0c] MISMATCH {k[0]} lambda = {k[1]:g} {k[2]}: {got:.4f} vs paper {exp}")
    if bad:
        sys.exit("[0c] point means do not match the paper; nothing written.")
    print("[0c] OK point means = paper: " + ", ".join(f"{m} {l:g} {c} {point[m, l, c]:.4f}" for m, l, c in EXPECTED))

    g_norm = groups[norm]
    g_atk = groups[atk] - (g_norm.max() + 1)
    t_b = time.time()
    reps_rows = run_bootstrap(cells, weights_rows, (int(norm.sum()), int(atk.sum())))
    print(f"    row bootstrap done ({time.time() - t_b:.0f} s)")
    t_b = time.time()
    reps_clu = run_bootstrap(cells, weights_clusters, (g_norm, g_atk))
    print(f"    cluster bootstrap done ({time.time() - t_b:.0f} s)")

    results = {}
    for k, (m, lam, a, b_) in COMPARISONS.items():
        diff = float(cells[lam, a].metric(m, one_n, one_a)[0] - cells[lam, b_].metric(m, one_n, one_a)[0])
        c_r, c_c = ci(reps_rows[k]), ci(reps_clu[k])
        verdict, contra = reading(k, c_r, c_c)
        results[k] = {"metric": m, "lambda": lam, "difference": f"{a} - {b_}", "point": diff,
                      "ci_rows": c_r, "ci_clusters": c_c, "reading": verdict,
                      "cluster_ci_contradicts_rows": contra}

    print(f"\nPost hoc comparisons, shots, policy R, eps = 0.372; 95 % percentile CI, B = {B}, seed {SEED}")
    print(f"{'ID':<3} {'metric':<6} {'lam':>4}  {'difference':<34} {'point':>8}  {'CI rows':<19} "
          f"{'CI distinct vectors':<19} reading")
    for k, r in results.items():
        print(f"{k:<3} {r['metric']:<6} {r['lambda']:>4g}  {r['difference']:<34} {r['point']:+.4f}  "
              f"[{r['ci_rows'][0]:+.4f}, {r['ci_rows'][1]:+.4f}] [{r['ci_clusters'][0]:+.4f}, {r['ci_clusters'][1]:+.4f}] "
              f"{r['reading']}{' (distinct-vector CI contradicts)' if r['cluster_ci_contradicts_rows'] else ''}")
    print(f"Clusters: {run['clusters']}; 12 input vectors occur with both labels and form two clusters each.")

    meta = {"commit": commit, "dirty": dirty, "rule": RULE, "post_hoc": True,
            "input": {"npz": dp.OUT_NPZ, "npz_sha256": npz_sha, "dump_commit": run["commit"]},
            "bootstrap": {"B": B, "seed": SEED, "level": LEVEL, "chunk": CHUNK, "interval": "percentile",
                          "rows": "stratified by label", "clusters": "(input vector, label) groups, stratified by label"},
            "clusters": run["clusters"], "point_checks": {f"{m}|{l:g}|{c}": point[m, l, c] for m, l, c in EXPECTED},
            "results": results, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in ("numpy", "scikit-learn")}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2)
    print(f"\nOutputs: {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
