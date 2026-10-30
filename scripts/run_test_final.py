"""Fase 3, paso 8: corrida única en la submuestra de test (01_Proyecto.md §6.5, paso 8; §8, 2026-10-30).

Protocolo fijado y versionado antes de mirar test:
  - submuestra de test de vqc_input.json (10,000 filas, prevalencia 0.361), una sola vez
  - lambda en {0, 1, 8, 16, 24}; mismo modelo escalado de FakeBrisbane, misma cadena y transpilación
  - QEM: sin QEM, lectura, lectura + ZNE Richardson, lectura + ZNE lineal (solo ZNE queda fuera)
  - piso (eps = 0), ataque libre con eps en {0.372, 1.0} y B con eps = 1.0 (valores de results/eps_grid.json)
  - exacta (N = inf) + 5 semillas de shots; política R: umbrales re-elegidos en la submuestra de
    validación con el mismo lambda, QEM y shots. La parte de validación usa los mismos generadores
    que run_r_of_p.py, así que los umbrales deben coincidir con los de results/r_of_p_seeds.csv ([0d]).
    Test y sus perturbaciones usan generadores propios (códigos 4 y 5).
  - control clásico en test: logística y RF top4 (semilla 42, mismas 2,000 filas), umbral de cobertura
    de validación; B con eps = 1 (logística con PGD, RF con búsqueda exhaustiva 21 x 21) y VQC ideal con B
Criterios de réplica, fijados antes (se imprimen como SÍ / NO; si alguno es NO, se reporta como no replicado):
  (1) con lectura mitigada, la ASR exacta del ataque libre con eps = 1 varía <= 0.05 entre lambda = 0 y 24
  (2) el exceso de B sobre el piso (pareado por semilla, media de semillas) es <= 0.01 en todas las celdas
  (3) con lambda = 0, el piso de lectura + ZNE Richardson es mayor que el de lectura sola (media de semillas)
  (4) ASR de B en la logística <= 0.01 y ASR exhaustiva de B en el RF >= 0.20, con eps = 1
Es comprobación de generalización: el cambio de distribución validación -> test (AUC ideal 0.81 -> 0.66)
se confunde con el efecto del ruido; no reemplaza las curvas del conjunto de evaluación.

Comprobaciones previas (cualquier fallo detiene el script):
  [0a] árbol limpio; SHA-256, tamaño y prevalencia de la submuestra de test (load_subset)
  [0b] Aer frente a multinomial (precheck de run_a_of_p.py)
  [0c] lambda = 0 reproduce el AUC de validación de la Fase 1
  [0d] en cada lambda, semilla y configuración, thr_cov_R coincide con results/r_of_p_seeds.csv (<= 1e-12)
  [0e] con lambda = 0, Aer = NumPy en los flujos de test perturbados (<= 1e-9)
  [0f] con lambda = 0, el AUC exacto en test reproduce la Fase 1 (results/vqc_test_seeds.csv, semilla 42)
  [0g] logística y RF reproducen su AUC y umbral de validación (igual que classical_control.py)
--checks-only: solo lambda = 0 y [0a]-[0g]; no calcula ni imprime ninguna métrica de ataque en test.
"""

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts import classical_control as cc
from scripts import run_a_of_p as ap
from scripts import run_r_of_p as rr
from scripts.run_vqc_val import DATA_DIR, INPUT_JSON, load_subset
from scripts.run_vqc_val import evaluate as evaluate_classical
from src import adversarial as adv
from src.classical_baseline import build_models
from src.quantum_classifier import VQC

LAMBDAS = (0.0, 1.0, 8.0, 16.0, 24.0)                         # subconjunto de la rejilla de la Fase 2
CONFIGS = (("none", "-"), ("readout", "-"), ("both", "richardson"), ("both", "linear"))
EPS_FREE = (0.372, 1.0)                                      # ataque libre (figura principal y cota)
EPS_B = (1.0,)                                               # ataque realizable B
TEST_CODE = 4                                                # parte de la semilla: test limpio
ADV_TEST_CODE = 5                                            # parte de la semilla: test perturbado
IDEAL_TOL = 1e-9                                             # [0e]
THR_TOL = 1e-12                                              # [0d]
G_RF = 21                                                    # rejilla de la búsqueda exhaustiva (como classical_control.py)
VQC_TEST_CSV = "results/vqc_test_seeds.csv"
OUT_CSV = "results/test_final_seeds.csv"
OUT_CLS = "results/test_final_classical.csv"
OUT_JSON = "results/test_final_run.json"


def pick_eps(grid, targets):
    # pick_eps: valor exacto de la rejilla más cercano a cada objetivo; falla si alguno dista > 1e-3
    out = []
    for t in targets:
        e = min(grid, key=lambda g: abs(g - t))
        assert abs(e - t) < 1e-3, f"eps {t} no está en la rejilla {grid}"
        out.append(e)
    return out


def load_test(spec):
    # load_test: ángulos, etiquetas y familias de la submuestra de test de vqc_input.json;
    # load_subset comprueba SHA-256 del CSV, tamaño y prevalencia
    sub = spec["subsets"]["test"]
    X, y = load_subset(sub, spec["scaler"])
    fam = pd.read_csv(DATA_DIR / sub["file"]).iloc[sub["positions"]]["attack_cat"].to_numpy()
    assert len(fam) == len(y), "attack_cat no cuadra con la submuestra de test"
    return np.asarray(X, dtype=float), y, fam


def criteria(df, cls, eps_free_hi):
    # criteria: evalúa los cuatro criterios de réplica fijados en el docstring y devuelve un dict
    sh = df[df["seed"] >= 0]
    ex = df[(df["seed"] == -1) & (df["config"] == "readout") & (df["variant"] == "free")
            & np.isclose(df["eps"], eps_free_hi)]
    c1 = float(ex["ASR"].max() - ex["ASR"].min())
    idx = ["lam", "seed", "config", "extrap"]
    floor = sh[sh["variant"] == "none"].set_index(idx)["ASR"]
    asr_b = sh[sh["variant"] == "B"].set_index(idx)["ASR"]
    excess = (asr_b - floor).groupby(level=["lam", "config", "extrap"]).mean()
    f0 = sh[(sh["lam"] == 0) & (sh["variant"] == "none")].groupby(["config", "extrap"])["ASR"].mean()
    lr = float(cls.loc["logreg", "ASR_B_pgd"])
    rf = float(cls.loc["rf", "ASR_B_exhaustive"])
    return {"1_exact_free_range": c1, "1_ok": c1 <= 0.05,
            "2_max_B_excess": float(excess.max()), "2_ok": bool(excess.max() <= 0.01),
            "3_floor_readout": float(f0[("readout", "-")]), "3_floor_both_rich": float(f0[("both", "richardson")]),
            "3_ok": bool(f0[("both", "richardson")] > f0[("readout", "-")]),
            "4_logreg_B": lr, "4_rf_B": rf, "4_ok": (lr <= 0.01) and (rf >= 0.20)}


def main():
    # main: comprobaciones, perturbaciones ideales de test, barrido de lambda con QEM y política R,
    # control clásico, criterios de réplica y salidas (solo con el árbol limpio)
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks-only", action="store_true",
                        help="solo lambda = 0 y [0a]-[0g]; no calcula métricas de ataque en test")
    args = parser.parse_args()
    commit, dirty = ap.git_state()
    if dirty and not args.checks_only:
        sys.exit("[0a] árbol de git con cambios fuera de results/: versiona el script antes de ejecutarlo.")
    t0 = time.time()

    info = json.load(open(ap.MODEL_JSON))
    theta = np.array(info["theta"])
    thr_f = {"thr_cov": info["thr_cov"], "thr_bud": info["thr_bud"]}
    ang_val, y_val = ap.load_val_subsample()
    spec = json.load(open(INPUT_JSON))
    ang_te, y_te, fam = load_test(spec)
    atk = y_te == 1
    fam_atk = fam[atk]
    print(f"[0a] commit {commit}, árbol {'con cambios' if dirty else 'limpio'}; test {len(y_te)} filas, "
          f"{atk.sum()} ataques (prevalencia {y_te.mean():.3f})")

    grid = json.load(open(rr.GRID_JSON))["grid"]
    eps_free, eps_b = pick_eps(grid, EPS_FREE), pick_eps(grid, EPS_B)
    eps_idx = {e: i for i, e in enumerate(grid)}
    ref_thr = pd.read_csv(rr.OUT_CSV).query("variant == 'none'")

    qc, x, th = ap.build_circuit(ap.N, info["L"])
    params = list(x) + list(th)
    values = {"val": rr.with_theta(ang_val, theta), "test": rr.with_theta(ang_te, theta)}

    # Perturbaciones ideales de los ataques de test (transferencia desde el modelo ideal, como R(p))
    vqc = VQC(n_qubits=ap.N, reps=info["L"])
    s_np, grad_s = adv.make_score_grad(vqc, theta)
    X_atk = ang_te[atk]
    pert = {("free", e): adv.attack(X_atk, grad_s, e, "free", "pgd") for e in eps_free}
    pert.update({("B", e): adv.attack(X_atk, grad_s, e, "B", "pgd") for e in eps_b})
    keys = [("none", 0.0)] + list(pert)

    b = ap.FakeBrisbane()
    chain = ap.select_chain(b)
    tqc = ap.transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    folded = {c: ap.fold_global(tqc, c) for c in ap.FACTORS}
    preps = ap.calibration_preps(b, chain)
    pre = ap.precheck(b, chain, tqc, params, values["val"])
    print("[0b] OK: Aer frente a multinomial")

    rows, z_ideal_te = [], None
    for lam in (LAMBDAS[:1] if args.checks_only else LAMBDAS):
        t_lam = time.time()
        model = ap.build_noise_model(b, lam, chain)
        A = ap.forward_mats(b, chain, lam)
        P = {(s, c): ap.apply_tensored(ap.exact_probs(folded[c], params, values[s], chain, model), A)
             for s in ("val", "test") for c in ap.FACTORS}
        P_cal = [ap.apply_tensored(ap.exact_probs(pc, None, None, chain, model), A)[0] for pc in preps]
        P_adv = {("none", 0.0): {c: P["test", c][atk] for c in ap.FACTORS}}
        for k in pert:
            P_adv[k] = {c: ap.apply_tensored(ap.exact_probs(folded[c], params, rr.with_theta(pert[k], theta),
                                                            chain, model), A) for c in ap.FACTORS}

        if lam == 0.0:
            auc0 = roc_auc_score(y_val, ap.score(ap.parity(P["val", 1], ap.N)))
            assert abs(auc0 - info["AUC"]) < ap.AUC_TOL, f"[0c] lam = 0: AUC {auc0} frente a Fase 1 {info['AUC']}"
            z_ideal_te = ap.parity(P["test", 1], ap.N)
            auc_te = roc_auc_score(y_te, ap.score(z_ideal_te))
            ref_te = pd.read_csv(VQC_TEST_CSV).query("model == 'vqc_L1' and seed == 42")["AUC"].iloc[0]
            assert abs(auc_te - ref_te) < ap.AUC_TOL, f"[0f] AUC en test {auc_te} frente a Fase 1 {ref_te}"
            err = max(np.max(np.abs(ap.score(ap.parity(P_adv[k][1], ap.N)) - s_np(pert[k]))) for k in pert)
            assert err <= IDEAL_TOL, f"[0e] score perturbado de Aer frente a NumPy: {err:.2e}"
            print(f"[0c] OK: AUC validación {auc0:.6f}; [0f] OK: AUC test ideal {auc_te:.6f} = Fase 1; "
                  f"[0e] OK: Aer = NumPy en test perturbado (máx. {err:.1e})")

        lam_code = int(round(lam * 10))
        for seed in (None,) + ap.SEEDS:
            if seed is None:                                   # N = inf: distribuciones sin muestrear
                probs, cal, probs_adv = P, P_cal, P_adv
            else:                                              # validación y calibración: generadores de R(p)
                probs = {}
                for c in ap.FACTORS:
                    probs["val", c] = ap.sample(P["val", c], np.random.default_rng([seed, lam_code, ap.SET_CODE["val"], c]))
                    probs["test", c] = ap.sample(P["test", c], np.random.default_rng([seed, lam_code, TEST_CODE, c]))
                cal = [ap.sample(P_cal[k][None, :], np.random.default_rng([seed, lam_code, ap.SET_CODE["cal"], k]))[0]
                       for k in (0, 1)]
                probs_adv = {(v, e): {c: ap.sample(P_adv[v, e][c], np.random.default_rng(
                    [seed, lam_code, ADV_TEST_CODE, c, rr.VAR_CODE[v], eps_idx[e] if e > 0 else 0]))
                    for c in ap.FACTORS} for v, e in keys}
            mats = ap.readout_matrices(cal[0], cal[1], ap.N)
            z = {s: ap.z_by_config({c: probs[s, c] for c in ap.FACTORS}, mats) for s in ("val", "test")}
            missing = set(CONFIGS) - set(z["test"])
            assert not missing, f"configuraciones {missing} no están en z_by_config: {list(z['test'])}"
            z_adv = None if args.checks_only else {k: ap.z_by_config(probs_adv[k], mats) for k in keys}
            seed_id = -1 if seed is None else seed
            for cfg_key in CONFIGS:
                cfg, extrap = cfg_key
                thr = ap.choose_thresholds(y_val, ap.score(z["val"][cfg_key]))["thr_cov"]    # política R
                r = ref_thr[(ref_thr["lam"] == lam) & (ref_thr["seed"] == seed_id)
                            & (ref_thr["config"] == cfg) & (ref_thr["extrap"] == extrap)]["thr_cov_R"]
                assert len(r) > 0 and np.all(np.abs(r - thr) <= THR_TOL), \
                    f"[0d] lam={lam} seed={seed_id} {cfg}/{extrap}: umbral {thr} frente a {list(r)}"
                if args.checks_only:
                    continue
                clean = ap.evaluate(y_val, z["val"][cfg_key], y_te, z["test"][cfg_key], z_ideal_te, thr_f)
                s_te = ap.score(z["test"][cfg_key])
                for v, e in keys:
                    rows.append({"lam": lam, "N": "exact" if seed is None else ap.SHOTS, "seed": seed_id,
                                 "config": cfg, "extrap": extrap, "variant": v, "eps": e, "thr_cov_R": thr,
                                 **{f"clean_{k}": clean[k] for k in rr.REPRO_COLS},
                                 **rr.adv_metrics(s_te[atk], ap.score(z_adv[v, e][cfg_key]), s_te[~atk], thr, fam_atk)})
        print(f"    lam = {lam:<4} [0d] OK: umbrales de la política R = r_of_p_seeds.csv ({time.time() - t_lam:.0f} s)")

    # Control clásico en test: mismos modelos, mismas filas y umbrales de validación que classical_control.py
    X_tr, y_tr = load_subset(spec["subsets"]["train"], spec["scaler"])
    X_va, y_va = load_subset(spec["subsets"]["val"], spec["scaler"])
    models = build_models(cc.SEED)
    ref = pd.read_csv(cc.BASE_CSV).query("seed == @cc.SEED").set_index("model")
    score_c, thr_c = {}, {}
    for name in ("logreg", "rf"):
        clf = models[name].fit(X_tr, y_tr)
        row = evaluate_classical(y_va, clf.predict_proba(X_va)[:, 1])
        for k in ("AUC", "thr_cov"):
            assert abs(row[k] - ref.loc[name, k]) <= cc.TOL_REPRO, f"[0g] {name}: {k} no reproduce"
        score_c[name] = lambda Z, c=clf: c.predict_proba(Z)[:, 1]
        thr_c[name] = row["thr_cov"]
    print(f"[0g] OK: logística y RF reproducen AUC y umbral de validación")
    if args.checks_only:
        print("Comprobaciones OK; no se calculó ninguna métrica de ataque en test.")
        return

    _, grad_lr, _ = cc.logreg_score_grad(models["logreg"])
    e1 = eps_b[0]
    cls_rows = []
    for name, s_fn, t, grad in (("vqc", s_np, thr_f["thr_cov"], grad_s), ("logreg", score_c["logreg"], thr_c["logreg"], grad_lr),
                                ("rf", score_c["rf"], thr_c["rf"], None)):
        X0 = ang_te[atk & (s_fn(ang_te) >= t)]
        asr_pgd = float(np.mean(s_fn(adv.attack(X0, grad, e1, "B", "pgd")) < t)) if grad is not None else float("nan")
        asr_exh = float(np.mean(cc.exhaustive_min(X0, s_fn, e1, "B", g=G_RF) < t))
        cls_rows.append({"model": name, "thr_cov": t, "n_detected": len(X0), "TPR_clean": len(X0) / atk.sum(),
                         "eps": e1, "ASR_B_pgd": asr_pgd, "ASR_B_exhaustive": asr_exh})
    cls = pd.DataFrame(cls_rows).set_index("model")

    df = pd.DataFrame(rows)
    crit = criteria(df, cls, eps_free[-1])
    df.assign(commit=commit).to_csv(OUT_CSV, index=False)
    cls.assign(commit=commit).to_csv(OUT_CLS)
    meta = {"commit": commit, "chain": list(chain), "lambdas": list(LAMBDAS), "configs": [list(c) for c in CONFIGS],
            "eps_free": eps_free, "eps_B": eps_b, "shots": ap.SHOTS, "seeds": list(ap.SEEDS),
            "n_test": int(len(y_te)), "n_attacks": int(atk.sum()), "criteria": crit, "precheck": pre,
            "perturbation_sha256": {f"{v}@{e}": rr.fingerprint(X) for (v, e), X in pert.items()},
            "elapsed_s": round(time.time() - t0, 1)}
    json.dump(meta, open(OUT_JSON, "w"), indent=2, default=float)

    # Resumen: medias de las 5 semillas por lambda y configuración; exacta de lectura para el criterio 1
    sh = df[df["seed"] >= 0].assign(col=lambda d: d["variant"] + "@" + d["eps"].round(3).astype(str))
    pd.set_option("display.width", 200)
    for cfg, extrap in CONFIGS:
        t = sh[(sh["config"] == cfg) & (sh["extrap"] == extrap)]
        print(f"\nTest, {cfg}/{extrap}: ASR (media de {len(ap.SEEDS)} semillas), AUC y FPR de cobertura limpios")
        tab = t.pivot_table(index="lam", columns="col", values="ASR", aggfunc="mean")
        tab["AUC"] = t.groupby("lam")["clean_AUC"].mean()
        tab["FPR_cov"] = t.groupby("lam")["clean_FPR_cov_R"].mean()
        print(tab.round(3).to_string())
    ex = df[(df["seed"] == -1) & (df["config"] == "readout") & (df["variant"] != "none")]
    print("\nASR exacta con lectura mitigada:")
    print(ex.pivot_table(index="lam", columns=["variant", "eps"], values="ASR").round(3).to_string())
    print("\nControl clásico en test (B, eps = 1):")
    print(cls.round(3).to_string())
    print("\nCriterios de réplica:")
    for k in ("1", "2", "3", "4"):
        vals = {kk: v for kk, v in crit.items() if kk.startswith(k + "_") and not kk.endswith("_ok")}
        print(f"  ({k}) {'SÍ' if crit[k + '_ok'] else 'NO'}  " + ", ".join(f"{kk[2:]} = {v:.4f}" for kk, v in vals.items()))
    print(f"\nSalidas: {OUT_CSV}, {OUT_CLS}, {OUT_JSON}; {meta['elapsed_s']} s")


if __name__ == "__main__":
    main()
