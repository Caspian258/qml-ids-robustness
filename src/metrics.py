"""Métricas del baseline clásico: puntos de operación con umbral elegido en validación."""

import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, f1_score

TPR_OBJ = 0.95   # punto de cobertura: TPR mínimo exigido (bitácora §8)
FPR_MAX = 0.01   # punto de presupuesto: FPR máximo permitido (bitácora §8)


def choose_thresholds(y, scores):
    """Elige los umbrales de los dos puntos de operación sobre (y, scores), que deben ser de validación.
    Devuelve un dict con thr_cov (umbral más alto con TPR >= 0.95), thr_bud (umbral con el TPR
    máximo sujeto a FPR <= 0.01) y las tasas fpr/tpr que esos umbrales dan sobre los mismos datos."""
    fpr, tpr, thr = roc_curve(y, scores)    # roc_curve(): umbrales de mayor a menor; "ataque" si score >= umbral
    i = np.argmax(tpr >= TPR_OBJ)           # primer índice con TPR >= 0.95 = umbral más alto que lo cumple
    j = np.where(fpr <= FPR_MAX)[0][-1]     # último índice con FPR <= 0.01 = máximo TPR posible
    # si j == 0, thr[0] es infinito: el umbral no marca nada (caso del árbol de solo TTL, TPR = 0)
    return {"thr_cov": thr[i], "fpr_cov": fpr[i], "tpr_cov": tpr[i],
            "thr_bud": thr[j], "fpr_bud": fpr[j], "tpr_bud": tpr[j]}


def rates_at(y, scores, thr):
    """Aplica un umbral fijo y devuelve (TPR, FPR). Usa la misma regla que roc_curve: score >= thr."""
    y = np.asarray(y)                       # asarray(): acepta listas, Series o arrays
    pred = np.asarray(scores) >= thr        # True = el detector marca el flujo como ataque
    tpr = pred[y == 1].mean()               # fracción de ataques detectados
    fpr = pred[y == 0].mean()               # fracción de flujos normales marcados como ataque
    return tpr, fpr


def operating_points(y, scores):
    """Compatibilidad con 02_barras_error.ipynb: (FPR a TPR>=0.95, TPR a FPR<=0.01) sobre los mismos datos."""
    t = choose_thresholds(y, scores)
    return t["fpr_cov"], t["tpr_bud"]


def summary_metrics(y, scores, thr_cov, thr_bud):
    """Fila de la tabla de resultados con umbrales ya fijados: AUC, F1@0.5 y las dos tasas de cada
    punto de operación. Los nombres de columna coinciden con los CSV de validación."""
    tpr_cov, fpr_cov = rates_at(y, scores, thr_cov)   # punto de cobertura
    tpr_bud, fpr_bud = rates_at(y, scores, thr_bud)   # punto de presupuesto
    return {"AUC": roc_auc_score(y, scores),                    # no depende de ningún umbral
            "F1@0.5": f1_score(y, np.asarray(scores) >= 0.5),   # umbral fijo 0.5
            "TPR_cov": tpr_cov,                                 # en validación ≈ 0.95; en test, lo que salga
            "FPR@TPR0.95": fpr_cov,
            "alertas_falsas_100k": fpr_cov * 100_000,           # alertas falsas por 100 000 flujos normales
            "TPR@FPR0.01": tpr_bud,
            "FPR_bud": fpr_bud}                                 # en validación <= 0.01; en test, lo que salga

def detection_by_family(families, scores, thr):          
    """Tasa de detección por familia de ataque con un umbral fijo (score >= thr).
    Excluye 'Normal': para esa clase la tasa equivaldría al FPR, que se reporta de forma global.
    Devuelve una lista de dicts con familia, n (filas de esa familia) y deteccion."""
    families = np.asarray(families)                      
    pred = np.asarray(scores) >= thr
    out = []
    for fam in sorted(set(families) - {"Normal"}):
        mask = families == fam                           
        out.append({"familia": fam, "n": int(mask.sum()), "deteccion": pred[mask].mean()})
    return out                                           