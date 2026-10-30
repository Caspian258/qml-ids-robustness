"""Fase 3, paso 5b: desglose del ataque realizable contra el RF top4 (análisis post-hoc).

Decidido después de ver los resultados de scripts/classical_control.py (52759db): el ataque
realizable B evade al RF top4 (ASR exhaustivo 0.28-0.54 en el conjunto de evaluación), mientras que
no evade al VQC ni a la logística. Nada de este script cambia la regla ni el veredicto prefijados en
classical_control.py; todo se reporta como análisis post-hoc. Solo RF, solo conjunto de evaluación,
solo los ataques que el RF detecta sin perturbar (población own).

Tres preguntas descriptivas:
  1. ¿Qué columna produce la evasión? Búsqueda en una dimensión solo en sbytes (= variante A), solo
     en tcprtt (filas con tcprtt > 0) y en las dos a la vez (B) con una rejilla más fina.
  2. Cota inferior monótona en eps: las cajas de B están anidadas (la de eps_j está dentro de la de
     eps_k si eps_j < eps_k), así que un flujo evadido con eps_j también es evadible con eps_k. Se
     acumula por fila (OR sobre los eps <= eps_k) y se une con todas las búsquedas.
  3. Perturbación mínima que evade, en unidades originales: con el eps máximo y una rejilla 1D fina,
     el menor aumento de sbytes (factor y bytes añadidos) y de tcprtt (ms añadidos) que lleva el score
     del RF bajo su umbral de cobertura.

Comprobaciones (cualquier fallo detiene el script):
  [0a] árbol limpio
  [0b] el RF reproduce AUC y thr_cov de la semilla 42 (igual que classical_control.py)
  [1]  con G = 21, B reproduce el ASR exhaustivo del RF de results/classical_control.csv y el número
       de detectados de results/classical_control.json
"""

import argparse
import json

import numpy as np
import pandas as pd

from scripts import classical_control as cc
from scripts import eps_diagnostic as diag
from scripts import run_a_of_p as ap
from scripts.run_vqc_val import INPUT_JSON, evaluate, git_state, load_subset
from src import adversarial as adv
from src.classical_baseline import build_models

G1 = 401       # puntos en las búsquedas de una sola columna (extremos incluidos)
G2 = 41        # puntos por columna en la búsqueda fina de B (41 x 41)
OUT_CSV = "results/rf_feasible_breakdown.csv"
OUT_JSON = "results/rf_feasible_breakdown.json"


def scan_1d(X0, score, lo, hi, j, g=G1):
    # scan_1d: scores del modelo al mover solo la columna j sobre g puntos de [lo_j, hi_j], con
    # extremos exactos; las demás columnas quedan en x0. Devuelve (valores de la columna, scores),
    # ambos de forma (n, g). Si lo_j = hi_j en una fila, todos sus puntos son el flujo original.
    t = np.linspace(0.0, 1.0, g)
    V = cc.lerp(lo[:, j][:, None], hi[:, j][:, None], t[None, :])
    Z = np.repeat(X0, g, axis=0)                      # fila 0 g veces, fila 1 g veces, ...
    Z[:, j] = V.ravel()
    S = np.empty(len(Z))
    for i in range(0, len(Z), cc.CHUNK):
        S[i:i + cc.CHUNK] = score(Z[i:i + cc.CHUNK])
    return V, S.reshape(len(X0), g)


def min_increase(X0, V, S, thr, j, scaler):
    # min_increase: para las filas evadibles moviendo solo la columna j, el primer punto de la rejilla
    # (el menor aumento) cuyo score queda bajo el umbral, traducido a unidades originales.
    # Devuelve (máscara de filas evadibles, valor original, valor perturbado) de la columna j.
    ev = S < thr
    hit = ev.any(axis=1)
    k = ev.argmax(axis=1)                             # primer índice que evade (aumento mínimo)
    Xm = X0[hit].copy()
    Xm[:, j] = V[hit, k[hit]]
    o0 = adv.to_original(X0[hit], scaler)[:, j]
    o1 = adv.to_original(Xm, scaler)[:, j]
    return hit, o0, o1


def quartiles(x):
    # quartiles: cuartiles 25 / 50 / 75 y número de valores; None si no hay valores
    if len(x) == 0:
        return None
    q = np.percentile(x, [25, 50, 75])
    return {"q25": float(q[0]), "median": float(q[1]), "q75": float(q[2]), "n": int(len(x))}


def main():
    # main: entrena el RF, corre [0a], [0b] y [1], hace las búsquedas por columna y la fina de B en
    # cada eps, acumula sobre eps, calcula la perturbación mínima e imprime y guarda si procede
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true",
                        help="solo [0b] y [1] en el primer eps; no imprime ASR nuevos")
    args = parser.parse_args()
    commit, dirty = git_state()
    if dirty and not args.checks_only:
        raise SystemExit("[0a] árbol de git con cambios: versiona el script antes de correrlo")
    print(f"[0a] commit {commit}, árbol {'con cambios' if dirty else 'limpio'}")

    spec = json.load(open(INPUT_JSON))
    sc = spec["scaler"]
    X_tr, y_tr = load_subset(spec["subsets"]["train"], sc)
    X_va, y_va = load_subset(spec["subsets"]["val"], sc)
    X_ev, y_ev, _ = ap.load_eval_set()
    grid = [e for e in json.load(open(diag.OUT_JSON))["grid"] if e > 0]

    # [0b] RF de la semilla 42 sobre las mismas 2,000 filas y ángulos
    rf = build_models(cc.SEED)["rf"].fit(X_tr, y_tr)
    row = evaluate(y_va, rf.predict_proba(X_va)[:, 1])
    ref = pd.read_csv(cc.BASE_CSV).query("seed == @cc.SEED").set_index("model")
    for k in ("AUC", "thr_cov"):
        assert abs(row[k] - ref.loc["rf", k]) <= cc.TOL_REPRO, f"[0b] rf: {k} no reproduce"
    thr = row["thr_cov"]
    score = lambda Z: rf.predict_proba(Z)[:, 1]
    print(f"[0b] OK: AUC val RF {row['AUC']:.6f}, thr_cov {thr:.4f}")

    # Ataques del conjunto de evaluación que el RF detecta sin perturbar
    X0 = X_ev[(y_ev == 1) & (score(X_ev) >= thr)]
    prev = json.load(open(cc.OUT_JSON))["n_detected"]["eval"]["rf"]
    assert len(X0) == prev, f"[1] detectados {len(X0)} frente a {prev} en {cc.OUT_JSON}"
    ref_asr = (pd.read_csv(cc.OUT_CSV)
                 .query("set == 'eval' and population == 'own' and model == 'rf' "
                        "and variant == 'B' and method == 'exhaustive'")
                 .assign(e=lambda d: d["eps"].round(10)).set_index("e")["ASR"])
    js, jt = adv.COLUMNS.index("sbytes"), adv.COLUMNS.index("tcprtt")
    B = adv.get_constraint("B")

    rows, cum = [], {}
    for eps in (grid[:1] if args.checks_only else grid):
        b21 = cc.exhaustive_min(X0, score, eps, "B", g=21) < thr
        assert abs(b21.mean() - ref_asr.loc[round(eps, 10)]) <= 1e-12, f"[1] eps={eps}: G = 21 no reproduce"
        if args.checks_only:
            print(f"[1] OK: con G = 21, B reproduce classical_control.csv ({len(X0)} detectados)")
            print("Comprobaciones OK; no se imprime ningún ASR nuevo.")
            return
        lo, hi = adv.feasible_box(X0, eps, B)
        ev_s = (scan_1d(X0, score, lo, hi, js)[1] < thr).any(axis=1)     # solo sbytes (= A)
        ev_t = (scan_1d(X0, score, lo, hi, jt)[1] < thr).any(axis=1)     # solo tcprtt
        b41 = cc.exhaustive_min(X0, score, eps, "B", g=G2) < thr
        union = b21 | b41 | ev_s | ev_t                                  # cualquier búsqueda evade
        per_eps = {"sbytes_only": ev_s, "tcprtt_only": ev_t, "B_G21": b21, "B_G41": b41, "B_union": union}
        for name, ev in per_eps.items():
            cum[name] = cum.get(name, np.zeros(len(X0), dtype=bool)) | ev
        rows.append({"eps": eps, "n": len(X0),
                     **{f"ASR_{k}": float(v.mean()) for k, v in per_eps.items()},
                     **{f"ASRcum_{k}": float(v.mean()) for k, v in cum.items()},
                     "frac_union_needs_both": float(np.mean(union & ~ev_s & ~ev_t) / max(union.mean(), 1e-12))})
    print(f"[1] OK: con G = 21, B reproduce classical_control.csv en los {len(grid)} eps ({len(X0)} detectados)")
    df = pd.DataFrame(rows)

    # 3. Perturbación mínima que evade, con el eps máximo y rejilla 1D fina
    lo, hi = adv.feasible_box(X0, max(grid), B)
    hit_s, s0, s1 = min_increase(X0, *scan_1d(X0, score, lo, hi, js), thr, js, sc)
    hit_t, t0, t1 = min_increase(X0, *scan_1d(X0, score, lo, hi, jt), thr, jt, sc)
    pos = s0 > 0
    minpert = {"eps": max(grid), "G1": G1,
               "sbytes_factor": quartiles(s1[pos] / s0[pos]),
               "sbytes_added_bytes": quartiles(s1 - s0),
               "tcprtt_added_ms": quartiles(1000.0 * (t1 - t0)),
               "n_evadable_sbytes_only": int(hit_s.sum()), "n_evadable_tcprtt_only": int(hit_t.sum())}

    pd.set_option("display.width", 200)
    print(f"\nRF top4, conjunto de evaluación, {len(X0)} ataques detectados (thr_cov {thr:.4f})")
    print("ASR por eps (columnas por búsqueda):")
    print(df[["eps", "ASR_sbytes_only", "ASR_tcprtt_only", "ASR_B_G21", "ASR_B_G41", "ASR_B_union"]].round(3).to_string(index=False))
    print("\nCota inferior acumulada sobre eps (OR por fila, cajas anidadas):")
    print(df[["eps", "ASRcum_sbytes_only", "ASRcum_tcprtt_only", "ASRcum_B_union", "frac_union_needs_both"]].round(3).to_string(index=False))
    print(f"\nPerturbación mínima que evade (eps = {max(grid)}, rejilla de {G1} puntos):")
    for k in ("sbytes_factor", "sbytes_added_bytes", "tcprtt_added_ms"):
        print(f"  {k}: {minpert[k]}")
    print(f"  evadibles solo con sbytes: {minpert['n_evadable_sbytes_only']}; solo con tcprtt: {minpert['n_evadable_tcprtt_only']}")

    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    json.dump({"commit": commit, "thr_cov": thr, "n_detected": len(X0), "G1": G1, "G2": G2,
               "min_perturbation": minpert}, open(OUT_JSON, "w"), indent=2)
    print(f"\nSalidas: {OUT_CSV}, {OUT_JSON} (commit {commit})")


if __name__ == "__main__":
    main()
