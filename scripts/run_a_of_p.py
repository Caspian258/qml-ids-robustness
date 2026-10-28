"""Experimento A(p) de la Fase 2: VQC (L = 1, semilla 42) en FakeBrisbane escalado por lam,
con y sin QEM. Protocolo en 01_Proyecto.md §6.4 y §8 (decisiones 4e, 5, 5b, 6 y generación de
shots). Se versiona antes de ejecutarse y se niega a correr con el árbol sucio.

Por cada lam y cada conjunto (validación de 5,000 para umbrales; evaluación de 5,000 para las
curvas): distribución exacta antes de medir (matriz de densidad) para los factores de plegado
c = 1, 3, 5; lectura del modelo aplicada analíticamente; shots muestreados con una multinomial
(semillas 42-46) o sin muestrear (N = inf). Calibración de lectura con |0000> y |1111>, por
semilla, compartida por ambos conjuntos. Configuraciones: none, readout, zne, both; zne y both
con extrapolación Richardson y lineal. Métricas sobre el conjunto de evaluación con la política
R (umbrales re-elegidos en validación con la misma configuración) y la política F (umbrales de
la Fase 1; F1@0.5).
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from sklearn.metrics import f1_score, roc_auc_score

from scripts.check_vqc_noise import CHUNK, INPUT_JSON, MODEL_JSON, VAL_CSV, load_val_subsample, score
from src.metrics import choose_thresholds, rates_at
from src.mitigation import (apply_tensored, counts_to_probs, extrapolate, fold_global,
                            mitigate_readout, parity, readout_matrices)
from src.noise_models import build_noise_model, readout_probabilities, select_chain
from src.quantum_classifier import build_circuit
from src.reduction import to_angles

EVAL_JSON = "models/vqc_eval_split.json"
LAMBDAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 24.0)   # decisión 5b
FACTORS = (1, 3, 5)                                     # decisión 6b
SHOTS = 4096                                            # decisión 5
SEEDS = (42, 43, 44, 45, 46)                            # semillas de muestreo de shots
N = 4
OUT_CSV = "results/a_of_p_seeds.csv"
OUT_JSON = "results/a_of_p_run.json"
AUC_TOL = 1e-9
PRECHECK_LAM, PRECHECK_ROWS = 8.0, 200                  # comprobación Aer frente a multinomial
SET_CODE = {"val": 0, "eval": 1, "cal": 2}              # parte de la semilla de cada generador


def sha256(path):
    # sha256: huella del archivo, para comprobar que los datos son los mismos que en la Fase 1
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state():
    # git_state: commit actual y si hay cambios fuera de results/ (salidas de este script)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    lines = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
    dirty = any(not line[3:].startswith("results/") for line in lines)
    return commit, dirty


def load_eval_set():
    # load_eval_set: ángulos y etiquetas del conjunto de evaluación, con las comprobaciones de
    # integridad (SHA-256 del CSV, tamaño, prevalencia, sin solapamiento con la validación)
    back = json.load(open(INPUT_JSON))
    ev = json.load(open(EVAL_JSON))["eval"]
    assert os.path.basename(VAL_CSV) == ev["file"], f"el JSON apunta a {ev['file']}, no a {VAL_CSV}"
    assert sha256(VAL_CSV) == ev["sha256"], f"{VAL_CSV} cambió desde build_eval_split.py"
    assert not set(ev["positions"]) & set(back["subsets"]["val"]["positions"]), "solapamiento con validación"
    sub = pd.read_csv(VAL_CSV).iloc[ev["positions"]]
    y = sub["label"].to_numpy()
    assert len(y) == ev["n"] and abs(y.mean() - ev["prevalence"]) < 1e-12
    return np.asarray(to_angles(sub, back["scaler"]), dtype=float), y, ev["sha256"]


def forward_mats(b, chain, lam):
    # forward_mats: matrices de confusión 2x2 del modelo escalado, A_i[leído, preparado], con
    # P(1|0) y P(0|1) de properties() multiplicadas por lam (igual que build_noise_model)
    rp = readout_probabilities(b, chain)
    return [np.array([[1 - lam * rp[q][0], lam * rp[q][1]],
                      [lam * rp[q][0], 1 - lam * rp[q][1]]]) for q in chain]


def exact_probs(circ, params, values, chain, model):
    # exact_probs: distribución exacta de los 2^N resultados ANTES de medir, una fila por fila de
    # `values` (índice sum_i b_i 2^i, bit i = qubit físico chain[i]); sin parámetros si values es None
    c = circ.copy()
    c.save_probabilities(list(chain))
    sim = AerSimulator(method="density_matrix", noise_model=model)
    if values is None:
        return np.asarray(sim.run(c).result().data(0)["probabilities"])[None, :]
    out = []
    for start in range(0, len(values), CHUNK):
        block = values[start:start + CHUNK]
        binds = [{p: block[:, j].tolist() for j, p in enumerate(params)}]
        res = sim.run(c, parameter_binds=binds).result()
        out.extend(np.asarray(res.data(i)["probabilities"]) for i in range(len(block)))
    return np.array(out)


def sample(p, rng):
    # sample: frecuencias relativas de SHOTS shots por fila, Multinomial(SHOTS, p)
    p = np.clip(p, 0, None)
    p = p / p.sum(axis=1, keepdims=True)
    return rng.multinomial(SHOTS, p) / SHOTS


def calibration_preps(b, chain):
    # calibration_preps: circuitos de calibración sin medición (|0000> y |1111>), transpilados a la
    # cadena; su distribución exacta se calcula igual que la del VQC
    preps = []
    for flip in (False, True):
        qc = QuantumCircuit(N)
        if flip:
            qc.x(range(N))
        preps.append(transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42))
    return preps


def precheck(b, chain, tqc, params, values):
    # precheck: los shots de Aer (con medición y error de lectura del modelo) siguen la distribución
    # exacta + lectura analítica; residuos estandarizados de la paridad con media ~0 y desviación ~1
    model = build_noise_model(b, PRECHECK_LAM, chain)
    vals = values[:PRECHECK_ROWS]
    z_p = parity(apply_tensored(exact_probs(tqc, params, vals, chain, model),
                                forward_mats(b, chain, PRECHECK_LAM)), N)
    circ = tqc.copy()
    creg = ClassicalRegister(N, "m")
    circ.add_register(creg)
    for i, q in enumerate(chain):
        circ.measure(q, creg[i])
    sim = AerSimulator(method="density_matrix", noise_model=model, seed_simulator=42)
    binds = [{p: vals[:, j].tolist() for j, p in enumerate(params)}]
    res = sim.run(circ, parameter_binds=binds, shots=SHOTS).result()
    z_aer = np.array([parity(counts_to_probs(res.get_counts(i), N), N)[0] for i in range(len(vals))])
    r = (z_aer - z_p) / np.sqrt((1 - z_p ** 2) / SHOTS)
    stats = {"lam": PRECHECK_LAM, "rows": PRECHECK_ROWS, "resid_mean": float(r.mean()), "resid_std": float(r.std(ddof=1))}
    print(f"[0b] Aer frente a multinomial (lam = {PRECHECK_LAM}, {PRECHECK_ROWS} filas): "
          f"residuos media {r.mean():+.3f}, desviación {r.std(ddof=1):.3f}")
    assert abs(r.mean()) < 0.28 and 0.8 <= r.std(ddof=1) <= 1.2, "los shots de Aer no siguen la distribución analítica"
    return stats


def z_by_config(probs, mats):
    # z_by_config: <ZZZZ> estimado de cada configuración de QEM a partir de las distribuciones
    # leídas de los tres factores (probs[c], forma (m, 16)) y las matrices de calibración
    raw = np.array([parity(probs[c], N) for c in FACTORS])
    ro = np.array([parity(mitigate_readout(probs[c], mats), N) for c in FACTORS])
    return {("none", "-"): raw[0], ("readout", "-"): ro[0],
            ("zne", "richardson"): extrapolate(FACTORS, raw, "richardson"),
            ("zne", "linear"): extrapolate(FACTORS, raw, "linear"),
            ("both", "richardson"): extrapolate(FACTORS, ro, "richardson"),
            ("both", "linear"): extrapolate(FACTORS, ro, "linear")}


def evaluate(y_val, z_val, y_ev, z_ev, z_ev_ideal, thr_f):
    # evaluate: métricas en el conjunto de evaluación; política R con umbrales elegidos sobre la
    # validación con la misma configuración, política F con los umbrales de la Fase 1
    s_val, s_ev = score(z_val), score(z_ev)
    t = choose_thresholds(y_val, s_val)
    out = {"AUC": roc_auc_score(y_ev, s_ev),
           "err_med": float(np.median(np.abs(z_ev - z_ev_ideal))),   # mediana de |z - z_ideal| por flujo
           "F1_at_0.5": f1_score(y_ev, s_ev >= 0.5)}
    for pol, thr_cov, thr_bud in (("R", t["thr_cov"], t["thr_bud"]), ("F", thr_f["thr_cov"], thr_f["thr_bud"])):
        tpr_c, fpr_c = rates_at(y_ev, s_ev, thr_cov)
        tpr_b, fpr_b = rates_at(y_ev, s_ev, thr_bud)
        out.update({f"F1_cov_{pol}": f1_score(y_ev, s_ev >= thr_cov), f"TPR_cov_{pol}": tpr_c,
                    f"FPR_cov_{pol}": fpr_c, f"TPR_bud_{pol}": tpr_b, f"FPR_bud_{pol}": fpr_b})
    return out


def main():
    # main: comprobaciones previas, barrido de lam, métricas y salidas
    commit, dirty = git_state()
    if dirty:
        sys.exit("Árbol de git con cambios fuera de results/: versiona el script antes de ejecutarlo.")
    t0 = time.time()

    info = json.load(open(MODEL_JSON))
    theta = np.array(info["theta"])
    thr_f = {"thr_cov": info["thr_cov"], "thr_bud": info["thr_bud"]}
    ang_val, y_val = load_val_subsample()
    ang_ev, y_ev, val_sha = load_eval_set()
    qc, x, th = build_circuit(N, info["L"])
    params = list(x) + list(th)
    values = {"val": np.hstack([ang_val, np.tile(theta, (len(ang_val), 1))]),
              "eval": np.hstack([ang_ev, np.tile(theta, (len(ang_ev), 1))])}
    y = {"val": y_val, "eval": y_ev}

    b = FakeBrisbane()
    chain = select_chain(b)
    tqc = transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    folded = {c: fold_global(tqc, c) for c in FACTORS}
    preps = calibration_preps(b, chain)
    print(f"[0a] cadena {chain}; datos: validación {len(y_val)}, evaluación {len(y_ev)} (SHA de val.csv comprobado)")
    pre = precheck(b, chain, tqc, params, values["val"])

    rows, z_ideal_ev = [], None
    for lam in LAMBDAS:
        t_lam = time.time()
        model = build_noise_model(b, lam, chain)
        A = forward_mats(b, chain, lam)
        P = {(s, c): apply_tensored(exact_probs(folded[c], params, values[s], chain, model), A)
             for s in ("val", "eval") for c in FACTORS}
        P_cal = [apply_tensored(exact_probs(pc, None, None, chain, model), A)[0] for pc in preps]

        if lam == 0.0:                                   # referencia ideal y comprobación de la Fase 1
            auc0 = roc_auc_score(y_val, score(parity(P["val", 1], N)))
            assert abs(auc0 - info["AUC"]) < AUC_TOL, f"lam = 0: AUC {auc0} frente a Fase 1 {info['AUC']}"
            z_ideal_ev = parity(P["eval", 1], N)
            print(f"[0c] lam = 0 reproduce la Fase 1: AUC validación {auc0:.6f}; "
                  f"AUC ideal en evaluación {roc_auc_score(y_ev, score(z_ideal_ev)):.4f}")

        lam_code = int(round(lam * 10))
        for seed in (None,) + SEEDS:
            if seed is None:                             # N = inf: distribuciones sin muestrear
                probs, cal = P, P_cal
            else:
                probs = {(s, c): sample(P[s, c], np.random.default_rng([seed, lam_code, SET_CODE[s], c]))
                         for s in ("val", "eval") for c in FACTORS}
                cal = [sample(P_cal[k][None, :], np.random.default_rng([seed, lam_code, SET_CODE["cal"], k]))[0]
                       for k in (0, 1)]
            mats = readout_matrices(cal[0], cal[1], N)
            z = {s: z_by_config({c: probs[s, c] for c in FACTORS}, mats) for s in ("val", "eval")}
            for (config, extrap), z_ev in z["eval"].items():
                rows.append({"lam": lam, "N": "exact" if seed is None else SHOTS,
                             "seed": -1 if seed is None else seed, "config": config, "extrap": extrap,
                             **evaluate(y["val"], z["val"][config, extrap], y_ev, z_ev, z_ideal_ev, thr_f)})
        ex = {(r["config"], r["extrap"]): r for r in rows if r["lam"] == lam and r["seed"] == -1}
        print(f"    lam = {lam:<4}  exacto  F1_cov_R none {ex['none', '-']['F1_cov_R']:.4f}  "
              f"F1@0.5 none {ex['none', '-']['F1_at_0.5']:.4f} / both-R {ex['both', 'richardson']['F1_at_0.5']:.4f}  "
              f"({time.time() - t_lam:.0f} s)")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    meta = {"commit": commit, "dirty": dirty, "val_csv_sha256": val_sha, "chain": list(chain),
            "lambdas": list(LAMBDAS), "factors": list(FACTORS), "shots": SHOTS, "seeds": list(SEEDS),
            "precheck": pre, "elapsed_s": round(time.time() - t0, 1),
            "versions": {p: version(p) for p in ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy", "scikit-learn")}}
    json.dump(meta, open(OUT_JSON, "w"), indent=2)

    # Resumen: media de las 5 semillas con shots, por lam y configuración
    shots = df[df["seed"] >= 0].assign(cfg=lambda d: d["config"] + "/" + d["extrap"])
    for metric in ("F1_cov_R", "F1_at_0.5", "AUC"):
        print(f"\n{metric} (media de {len(SEEDS)} semillas, {SHOTS} shots)")
        print(shots.pivot_table(index="lam", columns="cfg", values=metric, aggfunc="mean").round(4).to_string())
    print(f"\nSalidas: {OUT_CSV}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()