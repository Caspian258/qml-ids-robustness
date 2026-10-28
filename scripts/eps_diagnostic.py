"""Diagnóstico para la decisión 4 de la Fase 3: rejilla de epsilon.

Solo modelo ideal (simulador NumPy) y solo la submuestra de validación de 5,000: no usa ruido,
QEM ni el conjunto de evaluación. PGD L_inf en ángulos (decisión 2) sobre los ataques que el VQC
ideal detecta con su umbral de cobertura (el de la Fase 1, elegido en esta misma validación).

Regla (fijada antes de simular el ataque con ruido): la rejilla del experimento es epsilon = 0 más
seis valores geométricos entre eps_lo (primer epsilon de la rejilla fina con ASR ideal >= 5%) y
eps_hi (primer epsilon con ASR ideal >= 95%; si no se alcanza, el epsilon con el ASR máximo).
También imprime la traducción de cada epsilon a unidades originales por característica.
"""

import json
import subprocess

import numpy as np
import pandas as pd

from scripts.check_vqc_noise import INPUT_JSON, MODEL_JSON, load_val_subsample
from src.quantum_classifier import VQC

ANGLE_MAX = np.pi
FINE = np.geomspace(0.005, 1.0, 31)          # rejilla fina del diagnóstico
K = 20                                       # pasos de PGD (decisión 2)
ASR_LO, ASR_HI, N_GRID = 0.05, 0.95, 6       # regla de la rejilla
OUT_CSV = "results/eps_diagnostic_val.csv"
OUT_JSON = "results/eps_grid.json"


def pgd(x0, grad_s, eps, steps=K):
    # pgd: PGD L_inf que BAJA el score (evasión); paso alpha = 2.5 eps / steps; proyección a la
    # bola |x - x0|_inf <= eps y al dominio [0, pi]; grad_s(X) devuelve d s / d x por fila
    if eps == 0:
        return x0.copy()
    alpha = 2.5 * eps / steps
    lo, hi = np.maximum(x0 - eps, 0.0), np.minimum(x0 + eps, ANGLE_MAX)
    x = x0.copy()
    for _ in range(steps):
        x = np.clip(x - alpha * np.sign(grad_s(x)), lo, hi)
    return x


def fgsm(x0, grad_s, eps):
    # fgsm: un solo paso de tamaño eps en la dirección que baja el score, con la misma proyección
    return np.clip(x0 - eps * np.sign(grad_s(x0)), np.maximum(x0 - eps, 0.0), np.minimum(x0 + eps, ANGLE_MAX))


def git_commit():
    # git_commit: commit actual, para registrar desde qué versión salió la rejilla
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def main():
    # main: ataques detectados por el VQC ideal, ASR de PGD y FGSM en la rejilla fina, regla y traducción
    info = json.load(open(MODEL_JSON))
    theta, thr = np.array(info["theta"]), info["thr_cov"]
    X, y = load_val_subsample()
    vqc = VQC(n_qubits=4, reps=info["L"])
    score = lambda Z: vqc.score(Z, theta)                       # s(x) = (1 - <ZZZZ>) / 2
    grad_s = lambda Z: -0.5 * vqc.grad_expval_x(Z, theta)       # d s / d x = -(1/2) d<ZZZZ>/dx

    s0 = score(X)
    det = (y == 1) & (s0 >= thr)                                # ataques detectados sin perturbar
    X0 = X[det]
    print(f"Ataques en validación: {(y == 1).sum()}; detectados con thr_cov = {thr:.4f}: {det.sum()}")

    rows = []
    for eps in FINE:
        asr_pgd = float(np.mean(score(pgd(X0, grad_s, eps)) < thr))
        asr_fgsm = float(np.mean(score(fgsm(X0, grad_s, eps)) < thr))
        rows.append({"eps": eps, "ASR_pgd": asr_pgd, "ASR_fgsm": asr_fgsm})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    worse = df[df["ASR_pgd"] < df["ASR_fgsm"] - 0.01]
    assert worse.empty, f"PGD más débil que FGSM en eps = {worse['eps'].round(4).tolist()}: revisar el ataque"

    i_lo = int(np.argmax(df["ASR_pgd"] >= ASR_LO)) if (df["ASR_pgd"] >= ASR_LO).any() else 0
    reached = (df["ASR_pgd"] >= ASR_HI).any()
    i_hi = int(np.argmax(df["ASR_pgd"] >= ASR_HI)) if reached else int(df["ASR_pgd"].idxmax())
    eps_lo, eps_hi = float(df["eps"][i_lo]), float(df["eps"][i_hi])
    grid = [0.0] + [float(f"{e:.3g}") for e in np.geomspace(eps_lo, eps_hi, N_GRID)]

    sc = json.load(open(INPUT_JSON))["scaler"]
    span = (np.array(sc["hi"]) - np.array(sc["lo"])) / ANGLE_MAX   # d log1p / d angulo por característica

    print("\n eps     ASR PGD  ASR FGSM")
    for r in rows:
        print(f" {r['eps']:.4f}  {r['ASR_pgd']:.3f}    {r['ASR_fgsm']:.3f}")
    print(f"\neps_lo = {eps_lo:.4f} (ASR >= {ASR_LO}); eps_hi = {eps_hi:.4f} "
          f"({'ASR >= ' + str(ASR_HI) if reached else 'ASR máximo, no llega a ' + str(ASR_HI)})")
    print(f"Rejilla: {grid}")
    print("\nTraducción: factor máximo sobre (1 + x) por característica, exp(eps · (hi - lo) / pi)")
    print(" eps     " + "  ".join(f"{c:>8}" for c in sc["columns"]))
    for e in grid[1:]:
        print(f" {e:<7} " + "  ".join(f"×{np.exp(e * d):7.3f}" for d in span))

    json.dump({"commit": git_commit(), "rule": f"0 + {N_GRID} geometric values between first eps with ideal "
               f"PGD ASR >= {ASR_LO} and first with >= {ASR_HI} (or max ASR)", "eps_lo": eps_lo,
               "eps_hi": eps_hi, "reached_hi": bool(reached), "grid": grid, "n_detected": int(det.sum()),
               "thr_cov": thr, "K": K}, open(OUT_JSON, "w"), indent=2)
    print(f"\nSalidas: {OUT_CSV}, {OUT_JSON}")


if __name__ == "__main__":
    main()