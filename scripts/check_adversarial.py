"""Verificación de src/adversarial.py (Fase 3, paso 2). Solo modelo ideal y submuestra de validación.

Comprobaciones (cualquier fallo detiene el script con AssertionError):
  1. Sin restricciones, PGD y FGSM de src/adversarial.py dan exactamente las mismas perturbaciones
     que scripts/eps_diagnostic.py y reproducen results/eps_diagnostic_val.csv (ae909f8).
  2. eps = 0 devuelve el flujo original en todas las variantes y métodos.
  3. Factibilidad exacta en la rejilla del experimento (results/eps_grid.json). Libre:
     |x' - x0|_inf <= eps. B y A: columnas fijas sin cambio, modificables en [x0, x0 + eps], tcprtt
     sin cambio donde tcprtt = 0. Todas dentro de [0, pi].
  4. El escalador tiene lo = 0 en tcprtt, así que ángulo 0 <=> tcprtt = 0.
  5. PGD >= FGSM - TOL en cada variante; anidamiento ASR_A <= ASR_B + TOL y ASR_B <= ASR_libre + TOL.
Informa el ASR ideal por variante y método en la rejilla, y traduce B a unidades originales.
Guarda results/adv_constraints_ideal_val.csv solo si el árbol de git está limpio.
"""

import json
import subprocess

import numpy as np
import pandas as pd

from scripts.check_vqc_noise import INPUT_JSON, MODEL_JSON, load_val_subsample
from scripts import eps_diagnostic as diag
from src import adversarial as adv
from src.quantum_classifier import VQC

TOL = 0.01                                   # misma tolerancia que PGD vs. FGSM en eps_diagnostic.py
VARIANTS = ("free", "B", "A")
METHODS = ("pgd", "fgsm")
OUT_CSV = "results/adv_constraints_ideal_val.csv"


def git_dirty():
    # git_dirty: True si hay cambios o archivos sin versionar; entonces no se guarda el CSV
    out = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout
    return bool(out.strip())


def check_feasible(X0, Xp, eps, name):
    # check_feasible: comprueba de forma exacta que Xp está en el conjunto factible de la variante
    d = Xp - X0
    assert np.all(Xp >= 0.0) and np.all(Xp <= adv.ANGLE_MAX), f"{name}, eps={eps}: fuera de [0, pi]"
    c = adv.get_constraint(name)
    if c is None:
        assert np.all(np.abs(d) <= eps + 1e-12), f"libre, eps={eps}: fuera de la bola L_inf"
        return
    cols = list(adv.COLUMNS)
    for j, col in enumerate(cols):
        if col not in c["cols"]:
            assert np.all(d[:, j] == 0.0), f"{name}, eps={eps}: se movió {col}, que es fija"
            continue
        assert np.all(d[:, j] >= 0.0), f"{name}, eps={eps}: {col} bajó (solo puede aumentar)"
        assert np.all(d[:, j] <= eps + 1e-12), f"{name}, eps={eps}: {col} se pasó de eps"
        if col in c["needs_positive"]:
            z = X0[:, j] == 0.0
            assert np.all(d[z, j] == 0.0), f"{name}, eps={eps}: {col} se movió en filas con valor 0"


def main():
    # main: carga el VQC ideal y los ataques detectados (igual que eps_diagnostic.py), corre las
    # comprobaciones 1-5, imprime la tabla de ASR y la traducción de B, y guarda el CSV si procede
    info = json.load(open(MODEL_JSON))
    theta, thr = np.array(info["theta"]), info["thr_cov"]
    X, y = load_val_subsample()
    vqc = VQC(n_qubits=4, reps=info["L"])
    score, grad_s = adv.make_score_grad(vqc, theta)
    X0 = X[(y == 1) & (score(X) >= thr)]                       # ataques detectados sin perturbar
    grid = json.load(open(diag.OUT_JSON))["grid"]
    sc = json.load(open(INPUT_JSON))["scaler"]
    assert tuple(sc["columns"]) == adv.COLUMNS, "orden de columnas distinto al del escalador"
    print(f"Ataques detectados (thr_cov = {thr:.4f}): {len(X0)}; rejilla: {grid}")

    # 1. Reproducción del diagnóstico: perturbaciones idénticas y mismo CSV
    for eps in grid:
        assert np.array_equal(adv.pgd(X0, grad_s, eps), diag.pgd(X0, grad_s, eps)), f"PGD distinto, eps={eps}"
        assert np.array_equal(adv.fgsm(X0, grad_s, eps), diag.fgsm(X0, grad_s, eps)), f"FGSM distinto, eps={eps}"
    ref = pd.read_csv(diag.OUT_CSV)
    assert np.allclose(ref["eps"], diag.FINE, rtol=0, atol=1e-12), "la rejilla fina no coincide con el CSV"
    for e, a_pgd, a_fgsm in zip(ref["eps"], ref["ASR_pgd"], ref["ASR_fgsm"]):
        assert abs(np.mean(score(adv.attack(X0, grad_s, e, "free", "pgd")) < thr) - a_pgd) < 1e-12
        assert abs(np.mean(score(adv.attack(X0, grad_s, e, "free", "fgsm")) < thr) - a_fgsm) < 1e-12
    print("1. OK: sin restricciones reproduce eps_diagnostic.py (perturbaciones idénticas, 31 eps del CSV)")

    # 2. eps = 0
    for v in VARIANTS:
        for m in METHODS:
            assert np.array_equal(adv.attack(X0, grad_s, 0.0, v, m), X0), f"eps = 0 cambia el flujo ({v}, {m})"
    print("2. OK: eps = 0 devuelve el flujo original")

    # 3. Factibilidad y tabla de ASR
    rows, pert = [], {}
    for eps in grid:
        for v in VARIANTS:
            for m in METHODS:
                Xp = adv.attack(X0, grad_s, eps, v, m)
                check_feasible(X0, Xp, eps, v)
                rows.append({"eps": eps, "variant": v, "method": m, "ASR": float(np.mean(score(Xp) < thr))})
                if m == "pgd":
                    pert[(eps, v)] = Xp
    df = pd.DataFrame(rows)
    print("3. OK: todas las perturbaciones cumplen sus restricciones de forma exacta")

    # 4. tcprtt: ángulo 0 <=> valor original 0
    j_t = adv.COLUMNS.index("tcprtt")
    assert sc["lo"][j_t] == 0.0, "lo de tcprtt distinto de 0: la máscara por fila no vale en ángulos"
    print(f"4. OK: lo(tcprtt) = 0; detectados con tcprtt > 0: {np.mean(X0[:, j_t] > 0):.3f}")

    # 5. PGD >= FGSM y anidamiento
    t = df.pivot_table(index="eps", columns=["variant", "method"], values="ASR")
    for v in VARIANTS:
        bad = t.index[t[(v, "pgd")] < t[(v, "fgsm")] - TOL]
        assert bad.empty, f"{v}: PGD más débil que FGSM en eps = {list(bad)}"
    bad_b = t.index[t[("B", "pgd")] > t[("free", "pgd")] + TOL]
    bad_a = t.index[t[("A", "pgd")] > t[("B", "pgd")] + TOL]
    assert bad_b.empty and bad_a.empty, f"anidamiento roto: B en {list(bad_b)}, A en {list(bad_a)}"
    print("5. OK: PGD >= FGSM en cada variante; ASR libre >= B >= A (tolerancia 0.01)")

    # Dirección del gradiente en el flujo original: fracción de detectados en que aumentar la columna
    # baja el score (ds/dx < 0). Si es baja, "solo aumentar" deja poco margen al atacante.
    g0 = grad_s(X0)
    print("\nFracción de detectados con ds/dx < 0 (aumentar baja el score): "
          + ", ".join(f"{c} {np.mean(g0[:, j] < 0):.3f}" for j, c in enumerate(adv.COLUMNS)))
    pos = X0[:, j_t] > 0
    print(f"tcprtt, solo filas con tcprtt > 0: ds/dx < 0 en {np.mean(g0[pos, j_t] < 0):.3f}")
    print(f"sbytes ya en pi (no puede subir en ángulo): {np.mean(X0[:, 0] >= adv.ANGLE_MAX):.3f}")

    print("\nASR ideal (validación)")
    print(" eps     libre PGD  B PGD   A PGD   libre FGSM  B FGSM  A FGSM")
    for e in grid:
        r = t.loc[e]
        print(f" {e:<7} {r[('free','pgd')]:.3f}      {r[('B','pgd')]:.3f}   {r[('A','pgd')]:.3f}   "
              f"{r[('free','fgsm')]:.3f}       {r[('B','fgsm')]:.3f}   {r[('A','fgsm')]:.3f}")

    # Traducción de B a unidades originales, solo filas que el PGD realmente movió
    o0 = adv.to_original(X0, sc)
    print("\nB en unidades originales (PGD; mediana / máximo sobre filas movidas)")
    print(" eps     movidas sbytes  factor sbytes      movidas tcprtt  +ms tcprtt")
    for e in grid[1:]:
        o = adv.to_original(pert[(e, "B")], sc)
        ms = pert[(e, "B")][:, 0] > X0[:, 0]
        mt = pert[(e, "B")][:, j_t] > X0[:, j_t]
        fs = o[ms, 0] / o0[ms, 0]
        dt = 1000 * (o[mt, j_t] - o0[mt, j_t])
        fs_txt = f"×{np.median(fs):.2f} / ×{fs.max():.2f}" if ms.any() else "-"
        dt_txt = f"{np.median(dt):.0f} / {dt.max():.0f}" if mt.any() else "-"
        print(f" {e:<7} {ms.mean():.3f}          {fs_txt:<18} {mt.mean():.3f}           {dt_txt}")

    if git_dirty():
        print(f"\nÁrbol de git con cambios: no se guarda {OUT_CSV}. Versiona y vuelve a correr.")
    else:
        df.assign(commit=diag.git_commit(), n_detected=len(X0)).to_csv(OUT_CSV, index=False)
        print(f"\nSalida: {OUT_CSV} (commit {diag.git_commit()})")


if __name__ == "__main__":
    main()
