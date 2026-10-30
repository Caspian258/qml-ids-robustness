"""Fase 3, paso 5: control clásico de las restricciones de factibilidad (01_Proyecto.md §6.5).

Pregunta: ¿el ASR ≈ 0 del ataque realizable B en el VQC se debe a las columnas que controla el
atacante (sbytes y tcprtt, solo hacia arriba) o al VQC? Se repite el ataque sobre modelos que ven
exactamente la misma entrada (4 ángulos de vqc_input.json, mismas 2,000 filas de entrenamiento):
  - logística top4, semilla 42 (la de run_vqc_val.py): diferenciable; PGD libre, B y A
  - random forest top4, semilla 42: no diferenciable; solo búsqueda exhaustiva en la caja de B
  - VQC ideal (L = 1): PGD libre, B y A, y búsqueda exhaustiva en B (¿PGD se queda corto?)
Cada modelo usa su umbral de cobertura (TPR >= 0.95) elegido en la submuestra de validación. ASR
condicionado a los ataques que el modelo detecta sin perturbar ("own") y a los que detectan los
tres ("common"). Conjuntos: submuestra de validación (comparable con adv_constraints_ideal_val.csv)
y conjunto de evaluación (comparable con lambda = 0 de R(p)). Rejilla de eps de results/eps_grid.json.

Comprobaciones (cualquier fallo detiene el script):
  [0a] árbol limpio
  [0b] logística y RF reproducen AUC y thr_cov de la semilla 42 de vqc_baselines_same_rows_val_seeds.csv
  [0c] gradiente analítico de la logística = diferencias finitas centrales (200 filas)
  [0d] logística: PGD = vértice cerrado de la caja, en todas las variantes y eps
  [0e] logística: mínimo de la búsqueda exhaustiva en B = score del vértice
  [0f] VQC, validación, own: PGD reproduce results/adv_constraints_ideal_val.csv
Regla de interpretación, fijada antes de correr (conjunto de evaluación, población own, logística,
B, PGD): ASR <= 0.01 en toda la rejilla -> el ASR ≈ 0 del VQC se atribuye a las columnas y al
modelo de amenaza; >= 0.05 en algún eps -> depende del modelo; entre ambos -> se reportan los
números sin atribución fuerte. El RF y la población common son informativos, no entran en la regla.
"""

import argparse
import json

import numpy as np
import pandas as pd

from scripts import eps_diagnostic as diag
from scripts import run_a_of_p as ap
from scripts.check_vqc_noise import MODEL_JSON
from scripts.run_vqc_val import INPUT_JSON, evaluate, git_state, load_subset
from src import adversarial as adv
from src.classical_baseline import build_models
from src.quantum_classifier import VQC

SEED = 42                                        # semilla de los baselines de run_vqc_val.py
BASE_CSV = "results/vqc_baselines_same_rows_val_seeds.csv"
IDEAL_CSV = "results/adv_constraints_ideal_val.csv"
OUT_CSV = "results/classical_control.csv"
OUT_JSON = "results/classical_control.json"
G = 21                 # puntos por columna modificable en la búsqueda exhaustiva (extremos incluidos)
CHUNK = 500_000        # filas por llamada a score() en la búsqueda exhaustiva
TOL_REPRO = 1e-9       # [0b] reproducción de AUC y umbral
TOL_FD = 1e-6          # [0c] error relativo máximo frente a diferencias finitas
VARIANTS = ("free", "B", "A")


def logreg_score_grad(pipe):
    # logreg_score_grad: s(X) y ds/dX de la logística en pipeline (StandardScaler + LogisticRegression).
    # s = sigmoid(sum_j w_j (x_j - mu_j) / sigma_j + b)  =>  ds/dx_j = s (1 - s) w_j / sigma_j.
    # Devuelve también w_j / sigma_j: la pendiente por ángulo, cuyo signo no depende de la fila.
    sc, lr = pipe.named_steps["escala"], pipe.named_steps["modelo"]
    w = lr.coef_[0] / sc.scale_
    score = lambda Z: pipe.predict_proba(Z)[:, 1]

    def grad_s(Z):
        # grad_s: gradiente por fila, forma (n, 4)
        s = score(Z)
        return (s * (1.0 - s))[:, None] * w[None, :]

    return score, grad_s, w


def finite_diff_error(score, grad_s, X, h=1e-5):
    # finite_diff_error: error relativo máximo entre grad_s y diferencias finitas centrales de score
    g = grad_s(X)
    fd = np.empty_like(g)
    for j in range(X.shape[1]):
        e = np.zeros(X.shape[1])
        e[j] = h
        fd[:, j] = (score(X + e) - score(X - e)) / (2 * h)
    return float(np.max(np.abs(g - fd)) / np.max(np.abs(g)))


def vertex(X0, w, eps, variant):
    # vertex: mínimo exacto de una función creciente de w·x sobre la caja factible (a): cada columna
    # va a lo si w_j > 0 y a hi si w_j < 0; las columnas fijas tienen lo = hi
    lo, hi = adv.feasible_box(X0, eps, adv.get_constraint(variant))
    return np.where(w[None, :] > 0, lo, hi)


def lerp(lo, hi, a):
    # lerp: lo + a (hi - lo) con extremos exactos (a = 0 -> lo, a = 1 -> hi), para que la rejilla
    # contenga los vértices de la caja sin error de redondeo
    return np.where(a == 1.0, hi, lo + a * (hi - lo))


def exhaustive_min(X0, score, eps, variant="B", g=G):
    # exhaustive_min: score mínimo por fila sobre una rejilla g x g de la caja factible (sbytes x tcprtt).
    # Las columnas fijas y las filas con tcprtt = 0 tienen lo = hi, así que la rejilla colapsa sola.
    # Es una cota inferior del ataque óptimo con la resolución de la rejilla; no usa gradientes.
    assert variant in ("B", "A"), "la búsqueda exhaustiva solo cubre cajas de 1-2 columnas"
    lo, hi = adv.feasible_box(X0, eps, adv.get_constraint(variant))
    js, jt = adv.COLUMNS.index("sbytes"), adv.COLUMNS.index("tcprtt")
    t = np.linspace(0.0, 1.0, g)
    a, b = np.repeat(t, g), np.tile(t, g)            # fracción de la caja en sbytes y en tcprtt
    n_pts = g * g
    best = np.empty(len(X0))
    step = max(1, CHUNK // n_pts)
    for i in range(0, len(X0), step):
        sl = slice(i, i + step)
        x0, l, h = X0[sl], lo[sl], hi[sl]
        m = len(x0)
        Z = np.repeat(x0, n_pts, axis=0)             # cada fila repetida n_pts veces
        A, B = np.tile(a, m), np.tile(b, m)
        Z[:, js] = lerp(np.repeat(l[:, js], n_pts), np.repeat(h[:, js], n_pts), A)
        Z[:, jt] = lerp(np.repeat(l[:, jt], n_pts), np.repeat(h[:, jt], n_pts), B)
        best[sl] = score(Z).reshape(m, n_pts).min(axis=1)
    return best


def main():
    # main: entrena logística y RF, carga el VQC, corre [0a]-[0f], ataca en ambos conjuntos,
    # imprime las tablas y el veredicto de la regla, y guarda CSV y JSON si el árbol está limpio
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true", help="depuración; no guarda salidas")
    parser.add_argument("--checks-only", action="store_true",
                        help="solo [0b]-[0e] con 100 filas y un eps; no imprime ASR")
    args = parser.parse_args()
    commit, dirty = git_state()
    if dirty and not (args.allow_dirty or args.checks_only):
        raise SystemExit("[0a] árbol de git con cambios: versiona el script antes de correrlo")
    print(f"[0a] commit {commit}, árbol {'con cambios' if dirty else 'limpio'}")

    spec = json.load(open(INPUT_JSON))
    assert tuple(spec["scaler"]["columns"]) == adv.COLUMNS, "orden de columnas distinto"
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    X_ev, y_ev, _ = ap.load_eval_set()               # el tercer valor es el SHA-256 de val.csv
    grid = [e for e in json.load(open(diag.OUT_JSON))["grid"] if e > 0]
    if args.checks_only:
        grid = grid[:1]

    # Modelos clásicos: mismas filas, mismos ángulos, misma semilla que run_vqc_val.py
    models = build_models(SEED)
    ref = pd.read_csv(BASE_CSV).query("seed == @SEED").set_index("model")
    score, thr, auc = {}, {}, {}
    for name in ("logreg", "rf"):
        clf = models[name].fit(X_tr, y_tr)
        row = evaluate(y_va, clf.predict_proba(X_va)[:, 1])
        for k in ("AUC", "thr_cov"):
            assert abs(row[k] - ref.loc[name, k]) <= TOL_REPRO, f"[0b] {name}: {k} no reproduce"
        score[name] = lambda Z, c=clf: c.predict_proba(Z)[:, 1]
        thr[name], auc[name] = row["thr_cov"], row["AUC"]
    print(f"[0b] OK: AUC val logística {auc['logreg']:.6f}, RF {auc['rf']:.6f}")

    score_lr, grad_lr, w = logreg_score_grad(models["logreg"])
    err = finite_diff_error(score_lr, grad_lr, X_va[:200])
    assert err <= TOL_FD, f"[0c] gradiente de la logística: error relativo {err:.2e}"
    print(f"[0c] OK: gradiente analítico frente a diferencias finitas, error relativo {err:.1e}")

    info = json.load(open(MODEL_JSON))
    vqc = VQC(n_qubits=4, reps=info["L"])
    score["vqc"], grad_q = adv.make_score_grad(vqc, np.array(info["theta"]))
    thr["vqc"] = info["thr_cov"]
    grads = {"logreg": grad_lr, "vqc": grad_q}

    rows, n_det = [], {}
    for set_name, X, y in (("val", X_va, y_va), ("eval", X_ev, y_ev)):
        det = {m: (y == 1) & (score[m](X) >= thr[m]) for m in score}
        common = det["vqc"] & det["logreg"] & det["rf"]
        n_det[set_name] = {**{m: int(d.sum()) for m, d in det.items()}, "common": int(common.sum())}
        for m in ("logreg", "vqc", "rf"):
            X0 = X[det[m]]
            in_common = common[det[m]]               # población common dentro de la own de m
            if args.checks_only:
                X0, in_common = X0[:100], in_common[:100]
            for eps in grid:
                results = []                         # (variante, método, vector de evasión por fila)
                if m in grads:
                    for v in VARIANTS:
                        Xp = adv.attack(X0, grads[m], eps, v, "pgd")
                        if m == "logreg":
                            assert np.array_equal(Xp, vertex(X0, w, eps, v)), f"[0d] {v}, eps={eps}"
                        results.append((v, "pgd", score[m](Xp) < thr[m]))
                s_min = exhaustive_min(X0, score[m], eps, "B")
                if m == "logreg":
                    s_vert = score_lr(vertex(X0, w, eps, "B"))
                    assert np.allclose(s_min, s_vert, rtol=0, atol=1e-12), f"[0e] eps={eps}"
                results.append(("B", "exhaustive", s_min < thr[m]))
                for v, method, evaded in results:
                    for pop, mask in (("own", np.ones(len(X0), dtype=bool)), ("common", in_common)):
                        rows.append({"set": set_name, "population": pop, "model": m, "variant": v,
                                     "method": method, "eps": eps, "n": int(mask.sum()),
                                     "ASR": float(np.mean(evaded[mask]))})
    df = pd.DataFrame(rows)
    print("[0d] OK: logística, PGD = vértice cerrado en todas las variantes")
    print("[0e] OK: logística, búsqueda exhaustiva en B = vértice")

    if args.checks_only:
        print("[0f] se omite en --checks-only. Comprobaciones OK; no se imprime ningún ASR.")
        return

    ideal = pd.read_csv(IDEAL_CSV).query("method == 'pgd'")
    mine = df.query("set == 'val' and population == 'own' and model == 'vqc' and method == 'pgd'")
    merged = (mine.assign(e=mine["eps"].round(10))            # eps redondeado: el CSV
              .merge(ideal.assign(e=ideal["eps"].round(10)),  # puede variar el último decimal
                     on=["e", "variant"], suffixes=("", "_ref")))
    assert len(merged) == len(mine) and np.allclose(merged["ASR"], merged["ASR_ref"], rtol=0, atol=1e-12), \
        "[0f] el VQC no reproduce adv_constraints_ideal_val.csv"
    print(f"[0f] OK: VQC reproduce adv_constraints_ideal_val.csv ({n_det['val']['vqc']} detectados en val)")

    print("\nPendiente por ángulo de la logística, w/sigma: "
          + ", ".join(f"{c} {wj:+.4f}" for c, wj in zip(adv.COLUMNS, w)))
    print("Umbrales de cobertura: " + ", ".join(f"{m} {t:.4f}" for m, t in thr.items()))
    print(f"Detectados: {n_det}")
    for set_name in ("val", "eval"):
        for pop in ("own", "common"):
            t = (df.query("set == @set_name and population == @pop")
                   .pivot_table(index="eps", columns=["model", "variant", "method"], values="ASR"))
            print(f"\nASR, conjunto {set_name}, población {pop}")
            print(t.round(3).to_string())

    rule = df.query("set == 'eval' and population == 'own' and model == 'logreg' "
                    "and variant == 'B' and method == 'pgd'")["ASR"].max()
    verdict = ("columnas y modelo de amenaza" if rule <= 0.01 else
               "dependiente del modelo" if rule >= 0.05 else "sin atribución fuerte")
    print(f"\nRegla (eval, own, logística, B, PGD): ASR máximo {rule:.4f} -> {verdict}")

    if dirty:
        print("\nÁrbol con cambios: no se guardan salidas.")
        return
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    summary = {"commit": commit, "seed": SEED, "G": G, "grid": grid,
               "logreg_slope_per_angle": dict(zip(adv.COLUMNS, map(float, w))),
               "logreg_intercept": float(models["logreg"].named_steps["modelo"].intercept_[0]),
               "thr_cov": thr, "auc_val": auc, "n_detected": n_det,
               "fd_error": err, "rule_max_ASR": float(rule), "verdict": verdict}
    json.dump(summary, open(OUT_JSON, "w"), indent=2)
    print(f"\nSalidas: {OUT_CSV}, {OUT_JSON} (commit {commit})")


if __name__ == "__main__":
    main()