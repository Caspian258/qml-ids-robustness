"""Baselines clásicos sobre columnas reducidas para el VQC (paso 12).

Para cada semilla 42-46: misma división train/validación que el baseline completo (make_split),
modelos de build_models, umbrales elegidos en validación y métricas en validación. Test no se usa.
Conjuntos de columnas, para k en K_GRID:
  top{k}      primeras k columnas de la lista canónica (sin TTL), en ángulos: entrada del VQC
  top{k}_ttl  misma regla de selección con TTL permitido, en ángulos: comparabilidad
  pca{k}      log1p -> estandarización -> PCA(k) sobre las 53 columnas sin TTL: comparación
Cada conjunto se entrena con el train completo de la semilla y con una submuestra estratificada
de N_SUB filas de ese mismo train. Al final aplica la regla de k registrada en la bitácora.

Uso: python -m scripts.reduced_baselines
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.classical_baseline import build_models, make_split
from src.metrics import choose_thresholds, summary_metrics
from src.reduction import (K_GRID, TTL_COLS, fit_angle_scaler, select_features,
                           stratified_subsample, to_angles)

SEEDS = range(42, 47)                         # mismas 5 semillas que el baseline completo
SEL_SEED = 42                                 # la selección se hace una vez, con train.csv (semilla 42)
N_SUB = 2_000                                 # tamaño de la submuestra de entrenamiento del VQC
AUC_TOL = 0.01                                # tolerancia de la regla de k
CANON = ["sbytes", "dbytes", "dmean", "tcprtt", "rate", "dinpkt", "smean", "dur"]   # lista de la bitácora
DATA = Path("data/processed")
OUT_CSV = Path("results/reduced_baselines_val_seeds.csv")
OUT_JSON = Path("results/reduced_selection.json")


def git_state():
    # git_state: commit actual y si hay cambios sin versionar fuera de results/ (salidas de este script)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":(exclude)results"],
                           capture_output=True, text=True).stdout.strip() != ""
    return commit, dirty


def selections():
    # selections: aplica select_features sobre train.csv sin TTL y con TTL permitido.
    # Devuelve dos listas ordenadas de 8 columnas; k qubits = sus primeros k elementos.
    train = pd.read_csv(DATA / "train.csv")
    X = train.drop(columns=["label", "attack_cat"])
    y = train["label"]
    no_ttl, _, _ = select_features(X.drop(columns=TTL_COLS), y, seed=SEL_SEED)
    with_ttl, _, _ = select_features(X, y, seed=SEL_SEED)
    assert no_ttl == CANON, f"la selección sin TTL ya no coincide con la bitácora: {no_ttl}"
    return no_ttl, with_ttl


def angle_inputs(X_fit, X_list, cols):
    # angle_inputs: ajusta el escalado a ángulos con X_fit (train completo de la semilla)
    # y lo aplica a cada matriz de X_list. Es la misma entrada que verá el VQC.
    scaler = fit_angle_scaler(X_fit, cols)
    return [to_angles(X, scaler) for X in X_list]


def pca_model(model, k, seed):
    # pca_model: antepone log1p -> estandarización -> PCA(k) a una copia del modelo;
    # cada paso se ajusta solo con los datos con que se entrena el pipeline.
    return Pipeline([("log1p", FunctionTransformer(np.log1p)),
                     ("escala", StandardScaler()),
                     ("pca", PCA(n_components=k, random_state=seed)),
                     ("modelo", clone(model))])


def fmt(s):
    # fmt: "media ± desviación estándar muestral" de una serie de 5 semillas
    return f"{s.mean():.3f} ± {s.std():.3f}"


def main():
    # main: entrena y evalúa todas las combinaciones, guarda el CSV por semilla y el JSON con la regla de k
    commit, dirty = git_state()
    no_ttl, with_ttl = selections()
    print("selección sin TTL:", no_ttl)
    print("selección con TTL:", with_ttl)

    train_clean = pd.read_csv(DATA / "train_clean.csv")
    rows = []
    for seed in SEEDS:
        X_tr, y_tr, X_val, y_val, _, _ = make_split(train_clean, seed)
        assert X_tr.shape[1] == 56, X_tr.shape                   # solo características, sin label ni attack_cat
        # Familias de train para la submuestra: se asume que encode conserva el índice de train_clean
        assert (train_clean.loc[X_tr.index, "label"].to_numpy() == y_tr).all(), \
            "make_split no conserva el índice de train_clean: hay que obtener las familias de otra forma"
        fam_tr = train_clean.loc[X_tr.index, ["attack_cat"]]
        sub = stratified_subsample(fam_tr, N_SUB, seed)          # posiciones dentro del train de esta semilla

        X_tr53, X_val53 = X_tr.drop(columns=TTL_COLS), X_val.drop(columns=TTL_COLS)
        assert (X_tr53.to_numpy() >= 0).all(), "log1p del PCA requiere valores >= 0"

        for k in K_GRID:
            inputs = {}                                          # nombre -> (entrada train, entrada val, k de PCA o None)
            for name, cols in ((f"top{k}", no_ttl[:k]), (f"top{k}_ttl", with_ttl[:k])):
                A_tr, A_val = angle_inputs(X_tr, [X_tr, X_val], cols)
                inputs[name] = (A_tr, A_val, None)
            inputs[f"pca{k}"] = (X_tr53.to_numpy(dtype=float), X_val53.to_numpy(dtype=float), k)

            for fs, (A_tr, A_val, pca_k) in inputs.items():
                for train_label, idx in (("full", slice(None)), (f"sub{N_SUB}", sub)):
                    for model_name, model in build_models(seed).items():
                        est = pca_model(model, pca_k, seed) if pca_k else model
                        est.fit(A_tr[idx], y_tr[idx])
                        scores = est.predict_proba(A_val)[:, 1]   # probabilidad de ataque en validación
                        thr = choose_thresholds(y_val, scores)    # umbrales elegidos en validación
                        rows.append({"seed": seed, "features": fs, "k": k, "train": train_label,
                                     "model": model_name,
                                     **summary_metrics(y_val, scores, thr["thr_cov"], thr["thr_bud"]),
                                     "thr_cov": thr["thr_cov"], "thr_bud": thr["thr_bud"]})
            print(f"semilla {seed}, k={k}: listo")

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    metrics = ["AUC", "F1@0.5", "FPR@TPR0.95", "TPR@FPR0.01"]
    table = df.groupby(["train", "model", "features"])[metrics].agg(fmt)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(table)

    # Regla de k (bitácora, 2026-10-27): random forest, train completo, AUC medio en validación
    auc = df.query("model == 'rf' and train == 'full'").groupby("features")["AUC"].mean()
    ref = auc[f"top{max(K_GRID)}"]
    k_star = next(k for k in K_GRID if ref - auc[f"top{k}"] <= AUC_TOL)
    print(f"\nAUC RF (train completo): " + ", ".join(f"k={k} {auc[f'top{k}']:.4f}" for k in K_GRID))
    print(f"k elegido por la regla: {k_star}")

    OUT_JSON.write_text(json.dumps({
        "commit": commit, "dirty": dirty, "seeds": list(SEEDS), "selection_seed": SEL_SEED,
        "selection_no_ttl": no_ttl, "selection_with_ttl": with_ttl, "n_sub": N_SUB,
        "k_rule": f"menor k con AUC_RF(top8) - AUC_RF(topk) <= {AUC_TOL}, train completo, validación",
        "auc_rf_full": {f"top{k}": float(auc[f"top{k}"]) for k in K_GRID},
        "k_star": k_star}, indent=2) + "\n")


if __name__ == "__main__":
    main()
