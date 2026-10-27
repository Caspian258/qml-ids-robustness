"""Entrena y serializa los modelos finales del baseline clásico (paso 11, bitácora §8, 2026-10-27).

Uso, desde la raíz del repositorio:  python -m scripts.train_final_models
Escribe en models/: <modelo>_seed42.joblib (fuera de git) y <modelo>_seed42.json (versionado).
"""

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.classical_baseline import make_split, build_models
from src.metrics import choose_thresholds, rates_at, summary_metrics

SEED = 42                               # semilla del modelo serializado (coincide con una fila de results/test_seeds.csv)
PROCESSED = Path("data/processed")      # matrices generadas por src/preprocessing.py
MODELS_DIR = Path("models")             # destino: binarios .joblib (fuera de git) y metadatos .json
META_COLS = ["label", "attack_cat"]     # columnas de los CSV codificados que no son características
TEST_SETS = ["test", "test_official"]   # test limpio (métrica principal) y oficial (comparabilidad)
INPUT_FILES = ["train_clean.csv", "test.csv", "test_official.csv"]   # archivos que el script lee y cuyo hash se registra


def load_split(seed):
    """Rehace la división train/val de `seed` desde train_clean.csv y verifica que es idéntica
    (columnas, orden, valores y etiquetas) a train.csv y val.csv ya guardados.
    Devuelve (X_tr, y_tr, X_val, y_val, fam_val, levels), igual que make_split."""
    train_clean = pd.read_csv(PROCESSED / "train_clean.csv")              # salida de la limpieza, 45 columnas originales
    X_tr, y_tr, X_val, y_val, fam_val, levels = make_split(train_clean, seed, verbose=True)

    for name, X, y in [("train", X_tr, y_tr), ("val", X_val, y_val)]:
        saved = pd.read_csv(PROCESSED / f"{name}.csv")                    # matriz codificada guardada en el paso 4
        feats = saved.drop(columns=META_COLS)                             # deja solo las 56 características
        assert list(X.columns) == list(feats.columns), f"{name}: columnas u orden distintos"
        assert np.array_equal(X.to_numpy(dtype=float), feats.to_numpy(dtype=float),
                              equal_nan=True), f"{name}: valores distintos"  # equal_nan: NaN == NaN cuenta como igual
        assert np.array_equal(y, saved["label"].to_numpy()), f"{name}: etiquetas distintas"
        print(f"{name}: idéntico a {name}.csv ({X.shape[0]:,} filas × {X.shape[1]} columnas)")

    return X_tr, y_tr, X_val, y_val, fam_val, levels


def load_encoded(name):
    """Lee un CSV codificado de data/processed y devuelve (X con las 56 características, y binaria)."""
    df = pd.read_csv(PROCESSED / f"{name}.csv")
    return df.drop(columns=META_COLS), df["label"].to_numpy()


def train_and_evaluate(X_tr, y_tr, X_val, y_val, seed):
    """Entrena los modelos de build_models(seed), elige los dos umbrales en validación y los aplica
    sin cambios a cada test. Devuelve {nombre: dict} con el modelo, los scores de validación,
    los umbrales, las métricas de summary_metrics por conjunto y el FPR real del presupuesto en test."""
    tests = {name: load_encoded(name) for name in TEST_SETS}               # se leen una sola vez para los dos modelos
    results = {}
    for name, model in build_models(seed).items():
        model.fit(X_tr, y_tr)                                              # entrena solo con train (80,648 filas)
        s_val = model.predict_proba(X_val)[:, 1]                           # predict_proba()[:, 1]: probabilidad de "ataque"
        thr = choose_thresholds(y_val, s_val)                              # umbrales elegidos SOLO en validación
        res = {"model": model, "s_val": s_val, "thresholds": thr,
               "metrics": {"val": summary_metrics(y_val, s_val, thr["thr_cov"], thr["thr_bud"])}}

        for tname, (X_te, y_te) in tests.items():
            assert list(X_te.columns) == list(X_tr.columns), f"{tname}: columnas distintas a train"
            s_te = model.predict_proba(X_te)[:, 1]
            res["metrics"][tname] = summary_metrics(y_te, s_te, thr["thr_cov"], thr["thr_bud"])  # mismas claves que test_seeds.csv
            if tname == "test":
                res["fpr_bud_test"] = rates_at(y_te, s_te, thr["thr_bud"])[1]                    # FPR real del umbral de presupuesto
        print(f"{name}: entrenado; FPR del presupuesto en test limpio = {res['fpr_bud_test']:.4f}")
        results[name] = res
    return results


def fingerprint(scores):
    """Huella de verificación: SHA-256 de los scores redondeados a 10 decimales.
    El redondeo tolera diferencias de ~1e-16 por orden de suma en coma flotante; + 0.0 convierte -0.0 en 0.0."""
    s = np.round(np.asarray(scores, dtype=np.float64), 10) + 0.0
    return hashlib.sha256(s.tobytes()).hexdigest()


def sha256_file(path):
    """SHA-256 de un archivo, leído en bloques de 1 MB para no cargarlo entero en memoria."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):                   # iter(f, b""): repite f.read hasta fin de archivo
            h.update(chunk)
    return h.hexdigest()


def git_state():
    """Commit actual y si hay cambios sin commit fuera de models/ (los archivos ignorados no cuentan).
    models/ se excluye porque contiene las salidas de este mismo script, que no afectan al modelo."""
    run = lambda *args: subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--", ".", ":(exclude)models"))}  # ":(exclude)": pathspec que omite models/


def json_params(model):
    """Hiperparámetros del modelo para el JSON: valores simples tal cual; objetos (pasos del pipeline) como texto."""
    simple = (int, float, str, bool, type(None))
    return {k: v if isinstance(v, simple) else repr(v) for k, v in model.get_params(deep=True).items()}


def to_json(obj):
    """Convierte lo que json no sabe serializar: escalares de numpy (.item()) y el resto como texto."""
    return obj.item() if hasattr(obj, "item") else str(obj)


def save_model(name, res, X_tr, X_val, levels, seed, git):
    """Guarda el modelo con joblib, lo recarga y comprueba la huella, y escribe su JSON de metadatos."""
    MODELS_DIR.mkdir(exist_ok=True)
    stem = f"{name}_seed{seed}"
    bin_path, json_path = MODELS_DIR / f"{stem}.joblib", MODELS_DIR / f"{stem}.json"

    joblib.dump(res["model"], bin_path, compress=3)                        # compress=3: compresión zlib moderada
    fp = fingerprint(res["s_val"])
    reloaded = joblib.load(bin_path)                                       # solo se cargan archivos propios: joblib ejecuta código
    assert fingerprint(reloaded.predict_proba(X_val)[:, 1]) == fp, f"{name}: el modelo recargado no coincide"

    meta = {
        "model": name,
        "estimator": type(res["model"]).__name__,
        "params": json_params(res["model"]),
        "seed": seed,
        "training": {"source": "data/processed/train_clean.csv",
                     "split": "src.classical_baseline.make_split(train_clean, seed): 80% train / 20% validation, stratified by attack_cat",
                     "n_train": len(X_tr), "n_val": len(X_val)},
        "features": list(X_tr.columns),                                    # orden exacto de las 56 columnas de entrada
        "category_levels": {k: [str(x) for x in v] for k, v in levels.items()},
        "decision_rule": "score = predict_proba(X)[:, 1]; a flow is flagged as an attack if score >= threshold",
        "thresholds": res["thresholds"],                                   # elegidos en validación (choose_thresholds)
        "metrics": res["metrics"],                                         # summary_metrics en val, test y test_official
        "warning": (f"Thresholds were chosen on validation. On the clean test set the budget threshold "
                    f"gives FPR {res['fpr_bud_test']:.3f}, not 0.01, because of train/test distribution shift."),
        "fingerprint_val_sha256": fp,
        "input_sha256": {f: sha256_file(PROCESSED / f) for f in INPUT_FILES},
        "git": git,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=to_json)  # default: aplica to_json a lo no serializable

    size_mb = bin_path.stat().st_size / 1e6
    print(f"{name}: {bin_path} ({size_mb:.2f} MB), {json_path}, huella {fp[:12]}…")


def main():
    """Punto de entrada: reproduce la división, entrena, evalúa y serializa ambos modelos."""
    git = git_state()                                                      # antes de escribir nada en models/
    X_tr, y_tr, X_val, y_val, fam_val, levels = load_split(SEED)
    results = train_and_evaluate(X_tr, y_tr, X_val, y_val, SEED)
    for name, res in results.items():
        save_model(name, res, X_tr, X_val, levels, SEED, git)


if __name__ == "__main__":   # ejecuta main() al llamar el archivo como script, no al importarlo desde otro módulo
    main()