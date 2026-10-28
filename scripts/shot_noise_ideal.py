"""Diagnóstico para la decisión 5 (shots): cuánto degrada el muestreo finito al VQC ideal.

Sin ruido de hardware: el circuito ideal da <ZZZZ> = z exacto, y cada shot es una paridad
+1 con probabilidad (1 + z) / 2. Por eso muestrear una binomial es idéntico a simular N shots
del circuito ideal, y no hace falta Aer.

Política R (decisión 4e): los umbrales se re-eligen sobre los scores muestreados.
Diagnóstico en la submuestra de validación de 5,000 (umbral y métrica sobre las mismas filas);
no toca el conjunto de evaluación de las curvas.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from scripts.check_vqc_noise import MODEL_JSON, load_val_subsample
from src.metrics import choose_thresholds, rates_at
from src.quantum_classifier import VQC

SHOTS = (1024, 4096, 16384)          # candidatos de N; 4096 es el provisional
SEEDS = (42, 43, 44, 45, 46)         # semillas del muestreo de shots (las de inicialización dan la misma solución)
OUT_CSV = "results/shot_noise_ideal_val.csv"
AUC_TOL = 1e-9


def score(z):
    # score: score del VQC a partir de <ZZZZ>, igual que en la Fase 1
    return (1 - z) / 2


def sample_parity(z, n_shots, rng):
    # sample_parity: estimación de <ZZZZ> con n_shots shots por fila;
    # k = número de shots con paridad +1 ~ Binomial(n_shots, (1 + z) / 2), estimador 2k/N - 1
    p_plus = np.clip((1 + z) / 2, 0.0, 1.0)
    k = rng.binomial(n_shots, p_plus)
    return 2 * k / n_shots - 1


def metrics_policy_r(y, s):
    # metrics_policy_r: umbrales re-elegidos sobre estos mismos scores (política R) y métricas,
    # con las funciones de la Fase 0 (regla "ataque si score >= umbral", la de roc_curve)
    t = choose_thresholds(y, s)                    # dict: thr_cov, thr_bud y sus tasas sobre los mismos datos
    tpr_cov, fpr_cov = rates_at(y, s, t["thr_cov"])
    tpr_bud, fpr_bud = rates_at(y, s, t["thr_bud"])
    assert tpr_cov >= 0.95 - 1e-12, f"TPR de cobertura {tpr_cov}"
    assert fpr_bud <= 0.01 + 1e-12, f"FPR de presupuesto {fpr_bud}"
    return {
        "AUC": roc_auc_score(y, s),
        "F1_cov": f1_score(y, s >= t["thr_cov"]),  # A(p) principal con la política R
        "FPR_cov": fpr_cov,
        "TPR_bud": tpr_bud,
        "F1_at_0.5": f1_score(y, s >= 0.5),        # umbral fijo (política F), por continuidad con la Fase 1
    }


def main():
    # main: scores ideales exactos, verificación contra la Fase 1, muestreo de shots y resumen
    info = json.load(open(MODEL_JSON))
    theta = np.array(info["theta"])
    X, y = load_val_subsample()

    vqc = VQC(n_qubits=4, reps=info["L"])
    z_exact = np.asarray(vqc.expval(X, theta), dtype=float)
    auc_exact = roc_auc_score(y, score(z_exact))
    assert abs(auc_exact - info["AUC"]) < AUC_TOL, f"AUC exacto {auc_exact} frente a Fase 1 {info['AUC']}"

    rows = [{"N": "exact", "seed": None, **metrics_policy_r(y, score(z_exact))}]
    for n in SHOTS:
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            z_hat = sample_parity(z_exact, n, rng)
            rows.append({"N": n, "seed": seed, **metrics_policy_r(y, score(z_hat))})

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    # Resumen: media ± desviación estándar entre semillas de muestreo
    cols = ["AUC", "F1_cov", "FPR_cov", "TPR_bud", "F1_at_0.5"]
    print(f"AUC exacto {auc_exact:.6f} = Fase 1. Score: |z| mediana {np.median(np.abs(z_exact)):.3f}")
    print("N        " + "  ".join(f"{c:>15}" for c in cols))
    for n, g in df.groupby("N", sort=False):
        cells = [f"{g[c].mean():.4f} ± {g[c].std(ddof=1) if len(g) > 1 else 0:.4f}" for c in cols]
        print(f"{str(n):<8} " + "  ".join(f"{c:>15}" for c in cells))
    print(f"Por semilla en {OUT_CSV}")


if __name__ == "__main__":
    main()