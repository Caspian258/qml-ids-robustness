"""Experimento R(p) de la Fase 3: robustez del VQC (L = 1, semilla 42) frente a perturbaciones
transferidas desde el modelo ideal, en FakeBrisbane escalado por lam, con y sin QEM. Protocolo en
01_Proyecto.md §6.5 y §8 (decisiones 1-5 de la Fase 3). Se versiona antes de ejecutarse y se niega
a correr con el árbol sucio.

Pipeline ruidoso: el de scripts/run_a_of_p.py, importado y usado sin cambios (cadena, modelo
escalado, distribución exacta antes de medir, lectura analítica, multinomial con las mismas semillas,
calibración, plegado c = 1, 3, 5, seis configuraciones de QEM, política R). La parte limpia
reproduce exactamente results/a_of_p_seeds.csv, así que A(p) y R(p) comparten las mismas muestras.

Ataque (decisiones 1, 2 y 5): PGD L_inf en ángulos sobre el VQC ideal (src/adversarial.py), K = 20,
sobre todos los flujos de ataque del conjunto de evaluación, variantes "free" (sin restricciones,
cota) y "B" ({sbytes, tcprtt}, solo aumentar, tcprtt solo si > 0), rejilla de results/eps_grid.json.
La perturbación no depende de lam ni de la QEM: se calcula una vez y se evalúa en cada lam.

Métrica (decisión 3), por (lam, configuración, semilla, variante, eps), con la política R:
  ASR     = P(score perturbado < thr_cov | score limpio >= thr_cov), sobre flujos de ataque; R = 1 - ASR
  piso    = ASR con eps = 0: los mismos flujos sin perturbar con muestras de shots nuevas (variante "none")
  TPR_adv = fracción de ataques detectados tras perturbar; AUC_adv = ataques perturbados + normales intactos
  ASR por familia: Exploits, Fuzzers, Generic, Reconnaissance, DoS
Detección limpia y perturbada con muestras de shots independientes (generadores distintos).

Comprobaciones previas (si falla alguna, se detiene):
  [0a] árbol limpio; SHA-256 de val.csv; conjuntos disjuntos (load_eval_set de run_a_of_p)
  [0b] Aer frente a multinomial (precheck de run_a_of_p)
  [0c] lam = 0 reproduce el AUC de validación de la Fase 1
  [0d] en cada lam, la parte limpia da AUC, F1, TPR y FPR de cobertura idénticos a a_of_p_seeds.csv
  [0e] lam = 0, sin muestrear: el score perturbado de Aer coincide con el simulador NumPy (<= 1e-9)
"""

import hashlib
import json
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts import run_a_of_p as ap
from src import adversarial as adv
from src.quantum_classifier import VQC

GRID_JSON = "results/eps_grid.json"
A_OF_P_CSV = "results/a_of_p_seeds.csv"
VARIANTS = ("free", "B")                                 # decisión 5: libre como cota, B realizable
FAMILIES = ("Exploits", "Fuzzers", "Generic", "Reconnaissance", "DoS")
ADV_CODE = 3                                             # parte de la semilla: muestras perturbadas
VAR_CODE = {"none": 0, "free": 1, "B": 2}
OUT_CSV = "results/r_of_p_seeds.csv"
OUT_JSON = "results/r_of_p_run.json"
REPRO_TOL, IDEAL_TOL = 1e-12, 1e-9
REPRO_COLS = ("AUC", "F1_cov_R", "TPR_cov_R", "FPR_cov_R")


def eval_families():
    # eval_families: attack_cat de cada fila del conjunto de evaluación (mismas posiciones que load_eval_set)
    ev = json.load(open(ap.EVAL_JSON))["eval"]
    return pd.read_csv(ap.VAL_CSV).iloc[ev["positions"]]["attack_cat"].astype(str).str.strip().to_numpy()


def fingerprint(X):
    # fingerprint: SHA-256 de una perturbación redondeada a 12 decimales (huella reproducible)
    return hashlib.sha256(np.round(X, 12).tobytes()).hexdigest()


def with_theta(X, theta):
    # with_theta: valores de los parámetros del circuito, ángulos de entrada + pesos repetidos por fila
    return np.hstack([X, np.tile(theta, (len(X), 1))])


def adv_metrics(s_clean_atk, s_adv, s_norm, thr, fam_atk):
    # adv_metrics: ASR condicionada a lo detectado sin perturbar, TPR y AUC bajo ataque, ASR por familia
    det = s_clean_atk >= thr
    ev = s_adv < thr
    out = {"n_atk": len(det), "n_det": int(det.sum()), "TPR_clean": float(det.mean()),
           "ASR": float(ev[det].mean()) if det.any() else np.nan,
           "TPR_adv": float(np.mean(s_adv >= thr)),
           "AUC_adv": roc_auc_score(np.r_[np.zeros(len(s_norm)), np.ones(len(s_adv))], np.r_[s_norm, s_adv])}
    for f in FAMILIES:
        m = det & (fam_atk == f)
        out[f"n_det_{f}"] = int(m.sum())
        out[f"ASR_{f}"] = float(ev[m].mean()) if m.any() else np.nan
    return out


def check_clean(ref, lam, seed, cfg, extrap, got):
    # check_clean: [0d] la métrica limpia coincide con la fila de results/a_of_p_seeds.csv
    r = ref[(ref["lam"] == lam) & (ref["seed"] == seed) & (ref["config"] == cfg) & (ref["extrap"] == extrap)]
    assert len(r) == 1, f"[0d] fila no encontrada en {A_OF_P_CSV}: {lam}, {seed}, {cfg}, {extrap}"
    for col in REPRO_COLS:
        assert abs(r[col].iloc[0] - got[col]) <= REPRO_TOL, \
            f"[0d] {col} distinto de A(p) en lam={lam}, seed={seed}, {cfg}/{extrap}: {got[col]} vs {r[col].iloc[0]}"


def main():
    # main: comprobaciones previas, perturbaciones ideales, barrido de lam, métricas y salidas
    commit, dirty = ap.git_state()
    if dirty:
        sys.exit("Árbol de git con cambios fuera de results/: versiona el script antes de ejecutarlo.")
    t0 = time.time()

    info = json.load(open(ap.MODEL_JSON))
    theta = np.array(info["theta"])
    thr_f = {"thr_cov": info["thr_cov"], "thr_bud": info["thr_bud"]}
    ang_val, y_val = ap.load_val_subsample()
    ang_ev, y_ev, val_sha = ap.load_eval_set()
    fam = eval_families()
    assert len(fam) == len(y_ev) and set(FAMILIES) <= set(fam[y_ev == 1]), "attack_cat no cuadra con el conjunto"
    atk = y_ev == 1
    fam_atk = fam[atk]
    ref = pd.read_csv(A_OF_P_CSV)
    grid = json.load(open(GRID_JSON))["grid"]

    qc, x, th = ap.build_circuit(ap.N, info["L"])
    params = list(x) + list(th)
    values = {"val": with_theta(ang_val, theta), "eval": with_theta(ang_ev, theta)}

    # Perturbaciones ideales (no dependen de lam): una por variante y eps > 0, solo flujos de ataque
    vqc = VQC(n_qubits=ap.N, reps=info["L"])
    s_np, grad_s = adv.make_score_grad(vqc, theta)
    X_atk = ang_ev[atk]
    pert = {(v, e): adv.attack(X_atk, grad_s, e, v, "pgd") for v in VARIANTS for e in grid if e > 0}
    keys = [("none", 0.0)] + list(pert)                  # ("none", 0) = piso: sin perturbar, shots nuevos
    eps_idx = {e: i for i, e in enumerate(grid)}
    asr_ideal = {k: float(np.mean(s_np(pert[k])[s_np(X_atk) >= thr_f["thr_cov"]] < thr_f["thr_cov"])) for k in pert}
    print(f"[0a] {atk.sum()} ataques en evaluación; rejilla {grid}; ASR ideal (thr de la Fase 1): "
          + ", ".join(f"{v}@{e}: {asr_ideal[v, e]:.3f}" for v, e in pert if e in (grid[1], grid[-1])))

    b = ap.FakeBrisbane()
    chain = ap.select_chain(b)
    tqc = ap.transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    folded = {c: ap.fold_global(tqc, c) for c in ap.FACTORS}
    preps = ap.calibration_preps(b, chain)
    pre = ap.precheck(b, chain, tqc, params, values["val"])

    rows, z_ideal_ev = [], None
    for lam in ap.LAMBDAS:
        t_lam = time.time()
        model = ap.build_noise_model(b, lam, chain)
        A = ap.forward_mats(b, chain, lam)
        P = {(s, c): ap.apply_tensored(ap.exact_probs(folded[c], params, values[s], chain, model), A)
             for s in ("val", "eval") for c in ap.FACTORS}
        P_cal = [ap.apply_tensored(ap.exact_probs(pc, None, None, chain, model), A)[0] for pc in preps]
        P_adv = {("none", 0.0): {c: P["eval", c][atk] for c in ap.FACTORS}}
        for k in pert:
            P_adv[k] = {c: ap.apply_tensored(ap.exact_probs(folded[c], params, with_theta(pert[k], theta),
                                                            chain, model), A) for c in ap.FACTORS}

        if lam == 0.0:
            auc0 = roc_auc_score(y_val, ap.score(ap.parity(P["val", 1], ap.N)))
            assert abs(auc0 - info["AUC"]) < ap.AUC_TOL, f"[0c] lam = 0: AUC {auc0} frente a Fase 1 {info['AUC']}"
            z_ideal_ev = ap.parity(P["eval", 1], ap.N)
            err = max(np.max(np.abs(ap.score(ap.parity(P_adv[k][1], ap.N)) - s_np(pert[k]))) for k in pert)
            assert err <= IDEAL_TOL, f"[0e] score perturbado de Aer frente a NumPy: {err:.2e}"
            print(f"[0c] lam = 0 reproduce la Fase 1 (AUC validación {auc0:.6f}); "
                  f"[0e] Aer = NumPy en los perturbados (máx. {err:.1e})")

        lam_code = int(round(lam * 10))
        for seed in (None,) + ap.SEEDS:
            if seed is None:                             # N = inf: distribuciones sin muestrear
                probs, cal, probs_adv = P, P_cal, P_adv
            else:                                        # mismas semillas que A(p) para la parte limpia
                probs = {(s, c): ap.sample(P[s, c], np.random.default_rng([seed, lam_code, ap.SET_CODE[s], c]))
                         for s in ("val", "eval") for c in ap.FACTORS}
                cal = [ap.sample(P_cal[k][None, :], np.random.default_rng([seed, lam_code, ap.SET_CODE["cal"], k]))[0]
                       for k in (0, 1)]
                probs_adv = {(v, e): {c: ap.sample(P_adv[v, e][c], np.random.default_rng(
                    [seed, lam_code, ADV_CODE, c, VAR_CODE[v], eps_idx[e]])) for c in ap.FACTORS}
                    for v, e in keys}
            mats = ap.readout_matrices(cal[0], cal[1], ap.N)
            z = {s: ap.z_by_config({c: probs[s, c] for c in ap.FACTORS}, mats) for s in ("val", "eval")}
            z_adv = {k: ap.z_by_config(probs_adv[k], mats) for k in keys}
            for cfg_key, z_ev in z["eval"].items():
                cfg, extrap = cfg_key
                clean = ap.evaluate(y_val, z["val"][cfg_key], y_ev, z_ev, z_ideal_ev, thr_f)
                check_clean(ref, lam, -1 if seed is None else seed, cfg, extrap, clean)
                thr = ap.choose_thresholds(y_val, ap.score(z["val"][cfg_key]))["thr_cov"]   # política R
                s_ev = ap.score(z_ev)
                for v, e in keys:
                    rows.append({"lam": lam, "N": "exact" if seed is None else ap.SHOTS,
                                 "seed": -1 if seed is None else seed, "config": cfg, "extrap": extrap,
                                 "variant": v, "eps": e, "thr_cov_R": thr,
                                 **adv_metrics(s_ev[atk], ap.score(z_adv[v, e][cfg_key]), s_ev[~atk], thr, fam_atk)})
        cur = pd.DataFrame([r for r in rows if r["lam"] == lam and r["seed"] >= 0 and r["config"] == "none"])
        floor = cur[cur["variant"] == "none"]["ASR"].mean()
        print(f"    lam = {lam:<4} [0d] OK  sin QEM, media de semillas: piso {floor:.3f}; "
              f"free@{grid[-1]} {cur[(cur['variant'] == 'free') & (cur['eps'] == grid[-1])]['ASR'].mean():.3f}; "
              f"B@{grid[-1]} {cur[(cur['variant'] == 'B') & (cur['eps'] == grid[-1])]['ASR'].mean():.3f}  "
              f"({time.time() - t_lam:.0f} s)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    meta = {"commit": commit, "dirty": dirty, "val_csv_sha256": val_sha, "chain": list(chain),
            "lambdas": list(ap.LAMBDAS), "factors": list(ap.FACTORS), "shots": ap.SHOTS, "seeds": list(ap.SEEDS),
            "grid": grid, "variants": list(VARIANTS), "K": adv.K, "n_attacks": int(atk.sum()),
            "asr_ideal_thr_phase1": {f"{v}@{e}": a for (v, e), a in asr_ideal.items()},
            "perturbation_sha256": {f"{v}@{e}": fingerprint(X) for (v, e), X in pert.items()},
            "precheck": pre, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scikit-learn")}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2)

    # Resumen: ASR media de las semillas con shots, por lam y (variante, eps), en tres configuraciones
    sh = df[df["seed"] >= 0].assign(col=lambda d: d["variant"] + "@" + d["eps"].astype(str))
    for cfg, extrap in (("none", "-"), ("readout", "-"), ("both", "richardson")):
        t = sh[(sh["config"] == cfg) & (sh["extrap"] == extrap)]
        print(f"\nASR {cfg}/{extrap} (media de {len(ap.SEEDS)} semillas, {ap.SHOTS} shots)")
        print(t.pivot_table(index="lam", columns="col", values="ASR", aggfunc="mean").round(3).to_string())
    print(f"\nSalidas: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
