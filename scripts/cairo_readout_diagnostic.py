"""Post-hoc readout diagnostic for the FakeCairoV2 sensitivity analysis.

POST-HOC: decided after seeing the results of scripts/run_cairo_sensitivity.py (commit 681f3a8).
It is not part of the pre-registered protocol and does not change its replication criteria.
Exact curve (N = inf, no shots), FakeCairoV2 and FakeBrisbane, lambda in {8, 16, 24}:
  (i)  readout matrices estimated by the calibration (|0000> and |1111>, full model: gates,
       relaxation and readout x lambda), per qubit: estimated P(1|0) and P(0|1) vs model x lambda
  (ii) model WITHOUT readout error (gates and relaxation only) and WITHOUT mitigation (c = 1):
       exact ASR of the free attack with eps 0.372 and 1.0, clean AUC and coverage FPR with the
       R policy (thresholds re-chosen on the validation subsample with that same model). Same
       perturbations as R(p) (SHA-256 fingerprints checked by run_cairo_sensitivity.setup).

Reading rules, fixed before computing (as they were run):
- Rule 1: if in (i) any estimated probability is >= 0.5, readout mitigation is not valid in that
  cell; the affected cells are marked as such in the paper.
- Rule 2: if (ii) with eps 0.372 is within 0.02 of the exact ASR with readout mitigation, the
  effect comes from gates and relaxation and ZNE does not correct it. The reference is the
  readout-mitigated exact ASR of EACH backend, read from its versioned CSV
  (Cairo, results/cairo_sensitivity_seeds.csv: 0.473 / 0.468 at lambda 16 / 24;
   Brisbane, results/r_of_p_seeds.csv: 0.618 / 0.628 at lambda 16 / 24).
- Rule 3: if (ii) with eps 0.372 is within 0.02 of 0.589 (exact ASR at lambda = 0), the effect
  comes from the readout-mitigation interaction.
- If neither: mixed effect; the numbers are reported.
  Rules 2 and 3 can hold at the same time; then both are reported.
Noise model note: qiskit-aer adds no gate or relaxation error to measure (models.py,
_basic_device_target_gate_errors skips Measure), so "readout off" removes all measurement noise.

Output: results/cairo_readout_diagnostic.csv (column "table": "i_calibration" or "ii_no_readout").
Refuses to run with a dirty git tree (changes outside results/).
"""

import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

from scripts import run_a_of_p as ap
from scripts import run_cairo_sensitivity as cs
from scripts import run_r_of_p as rr
from src.noise_models import scaled_backend

LAMS = (8.0, 16.0, 24.0)
TOL = 0.02                                                   # rules 2 and 3
INVALID = 0.5                                                # rule 1
ASR_LAM0 = 0.589                                             # rule 3 reference, as run
EPS_MAIN = 0.372
BRISBANE_CHAIN = (112, 126, 125, 124)
REF_CSV = {"Cairo": cs.OUT_CSV, "Brisbane": rr.OUT_CSV}
OUT_CSV = "results/cairo_readout_diagnostic.csv"


def brisbane_context(ctx_c):
    # brisbane_context: same data, perturbations and model as the Cairo context, with the
    # FakeBrisbane chain, transpiled circuit (own parameter objects), fold c = 1 and calibration preps
    b = FakeBrisbane()
    chain = ap.select_chain(b)
    assert chain == BRISBANE_CHAIN, f"Brisbane chain {chain} differs from {BRISBANE_CHAIN}"
    qc, x, th = ap.build_circuit(ap.N, ctx_c.info["L"])
    tqc = ap.transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    return SimpleNamespace(**{**vars(ctx_c), "b": b, "chain": chain, "tqc": tqc, "params": list(x) + list(th),
                              "folded": {1: ap.fold_global(tqc, 1)}, "preps": ap.calibration_preps(b, chain)})


def readout_mitigated_asr(path, lam, eps):
    # readout_mitigated_asr: exact ASR of the free attack with readout mitigation, from a versioned CSV
    d = pd.read_csv(path)
    r = d[(d["lam"] == lam) & (d["seed"] == -1) & (d["config"] == "readout") & (d["extrap"] == "-")
          & (d["variant"] == "free") & np.isclose(d["eps"], eps)]
    assert len(r) == 1, f"{path}: expected one row for lam = {lam}, eps = {eps}, got {len(r)}"
    return float(r["ASR"].iloc[0])


def calibration_rows(name, ctx, lam):
    # calibration_rows: (i) estimated P(1|0), P(0|1) per chain qubit from the exact calibration
    # distributions under the full model, next to the model values x lam; flags values >= 0.5
    rp = ap.readout_probabilities(ctx.b, ctx.chain)
    model = ap.build_noise_model(ctx.b, lam, ctx.chain)
    A = ap.forward_mats(ctx.b, ctx.chain, lam)
    cal = [ap.apply_tensored(ap.exact_probs(pc, None, None, ctx.chain, model), A)[0] for pc in ctx.preps]
    rows = []
    for q, M in zip(ctx.chain, ap.readout_matrices(cal[0], cal[1], ap.N)):
        p10, p01 = float(M[1, 0]), float(M[0, 1])            # M[read, prepared]
        rows.append({"table": "i_calibration", "backend": name, "lam": lam, "qubit": q,
                     "P10_est": p10, "P10_model": lam * rp[q][0], "P01_est": p01, "P01_model": lam * rp[q][1],
                     "rule1_invalid": max(p10, p01) >= INVALID})
    return rows


def no_readout_row(name, ctx, lam):
    # no_readout_row: (ii) gates + relaxation only, no analytic readout and no mitigation, c = 1;
    # R policy threshold on validation, clean AUC / coverage FPR and exact free-attack ASR; rules 2-3
    model = NoiseModel.from_backend(scaled_backend(ctx.b, lam), readout_error=False)
    z = {s: ap.parity(ap.exact_probs(ctx.folded[1], ctx.params, ctx.values[s], ctx.chain, model), ap.N)
         for s in ("val", "eval")}
    thr = ap.choose_thresholds(ctx.y_val, ap.score(z["val"]))["thr_cov"]
    clean = ap.evaluate(ctx.y_val, z["val"], ctx.y_ev, z["eval"], ctx.z_ideal_ev, ctx.thr_f)
    s_ev = ap.score(z["eval"])
    row = {"table": "ii_no_readout", "backend": name, "lam": lam, "thr_cov_R": thr,
           "AUC": clean["AUC"], "FPR_cov_R": clean["FPR_cov_R"], "TPR_cov_R": clean["TPR_cov_R"]}
    for e in ctx.eps_free:
        X = rr.with_theta(ctx.pert["free", e], ctx.theta)
        za = ap.parity(ap.exact_probs(ctx.folded[1], ctx.params, X, ctx.chain, model), ap.N)
        row[f"ASR_free@{e}"] = rr.adv_metrics(s_ev[ctx.atk], ap.score(za), s_ev[~ctx.atk], thr, ctx.fam_atk)["ASR"]
    a = row[f"ASR_free@{EPS_MAIN}"]
    ref = readout_mitigated_asr(REF_CSV[name], lam, EPS_MAIN)
    r2, r3 = abs(a - ref) <= TOL, abs(a - ASR_LAM0) <= TOL
    row.update({"ASR_readout_mitigated@0.372": ref, "diff_vs_readout_mitigated": a - ref,
                "diff_vs_lam0": a - ASR_LAM0, "rule2_gates_relaxation": r2, "rule3_readout_mitigation": r3,
                "rule": ("both 2 and 3" if r2 and r3 else "2: gates + relaxation" if r2
                         else "3: readout-mitigation" if r3 else "mixed")})
    return row


def main():
    # main: clean-tree check, contexts, tables (i) and (ii) for both backends, CSV and printout
    commit, dirty = ap.git_state()
    if dirty:
        sys.exit("git tree has changes outside results/: version the script before running it.")
    t0 = time.time()
    ctx_c = cs.setup()                                       # Cairo; checks perturbation SHA-256 vs R(p)
    contexts = (("Cairo", ctx_c), ("Brisbane", brisbane_context(ctx_c)))
    print(f"commit {commit}, tree clean; POST-HOC diagnostic (decided after commit 681f3a8); "
          f"perturbations = R(p) (SHA-256); chains: " + ", ".join(f"{n} {c.chain}" for n, c in contexts))

    t1, t2 = [], []
    for name, ctx in contexts:
        for lam in LAMS:
            t_lam = time.time()
            t1 += calibration_rows(name, ctx, lam)
            t2.append(no_readout_row(name, ctx, lam))
            print(f"    {name} lam = {lam:<4} done ({time.time() - t_lam:.0f} s)")

    pd.DataFrame(t1 + t2).assign(commit=commit).to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 220)
    print("\n(i) Calibration readout estimates vs model x lambda (exact)")
    print(pd.DataFrame(t1).drop(columns="table").round(4).to_string(index=False))
    print(f"    rule 1 (any estimate >= {INVALID}): "
          f"{'YES in ' + str(sum(r['rule1_invalid'] for r in t1)) + ' qubit-cells' if any(r['rule1_invalid'] for r in t1) else 'no cell'}")
    print("\n(ii) No readout error, no mitigation (c = 1, R policy, exact)")
    print(pd.DataFrame(t2).drop(columns=["table", "thr_cov_R"]).round(3).to_string(index=False))
    print(f"\nOutput: {OUT_CSV}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
