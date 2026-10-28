"""Conjunto de evaluación de las Fases 2-3.

Elige 5,000 filas de val.csv, estratificadas por familia, fuera de la submuestra de validación
de models/vqc_input.json (esa submuestra sigue fijando umbrales y parámetros). En estas filas se
miden A(p) y R(p). Guarda posiciones de fila, no copias, en models/vqc_eval_split.json.
"""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.reduction import save_json, stratified_subsample

SEED = 42                                      # misma semilla que el resto del proyecto
N_EVAL = 5000                                  # mismo tamaño que la submuestra de validación
PREVALENCE_TOL = 0.01                          # diferencia máxima de prevalencia aceptada frente a la submuestra de validación
INPUT_JSON = Path("models/vqc_input.json")     # submuestras ya fijadas en la Fase 0 (no se modifica)
VAL_CSV = Path("data/processed/val.csv")       # validación codificada (20,163 filas)
OUTPUT_JSON = Path("models/vqc_eval_split.json")


def sha256(path):
    # sha256: huella SHA-256 de un archivo, leído por bloques de 1 MB para no cargarlo entero en memoria
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state(exclude):
    # git_state: devuelve (commit corto, árbol sucio). "Sucio" ignora la ruta de salida de este
    # script, para que una segunda ejecución no se bloquee por su propio JSON
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    status = subprocess.run(["git", "status", "--porcelain"],
                            capture_output=True, text=True, check=True).stdout.splitlines()
    dirty = any(line[3:] != str(exclude) for line in status)   # line[3:] es la ruta en el formato porcelain
    return commit, dirty


def main():
    # main: verifica entradas, elige el conjunto de evaluación, comprueba sus propiedades y lo guarda

    commit, dirty = git_state(OUTPUT_JSON)
    if dirty:                                                  # mismo criterio que los scripts de protocolo
        raise SystemExit("El árbol de git tiene cambios sin commit: haz commit antes de ejecutar.")

    back = json.load(open(INPUT_JSON))                         # submuestras de la Fase 0
    val_info = back["subsets"]["val"]

    # 1. La entrada es exactamente la misma con la que se construyó la submuestra de validación
    val_hash = sha256(VAL_CSV)
    assert val_hash == val_info["sha256"], "val.csv cambió desde que se construyó vqc_input.json"
    val = pd.read_csv(VAL_CSV)
    assert len(val) == val_info["n_rows_file"], "número de filas de val.csv distinto del registrado"

    # 2. Candidatas: todas las posiciones de val.csv que NO están en la submuestra de 5,000
    used = np.array(val_info["positions"])
    candidates = np.setdiff1d(np.arange(len(val)), used)      # posiciones ordenadas de val.csv
    assert len(candidates) == len(val) - len(used)

    # 3. Muestreo estratificado con la misma función de la Fase 0. Devuelve posiciones dentro del
    #    DataFrame que recibe (0..len-1), así que se traducen de vuelta a posiciones de val.csv
    pool = val.iloc[candidates].reset_index(drop=True)
    chosen_in_pool = stratified_subsample(pool, N_EVAL, SEED)
    positions = np.sort(candidates[np.asarray(chosen_in_pool)])
    sub = val.iloc[positions]

    # 4. Comprobaciones
    assert len(positions) == N_EVAL, "tamaño incorrecto"
    assert len(np.unique(positions)) == N_EVAL, "posiciones repetidas"
    assert np.intersect1d(positions, used).size == 0, "se solapa con la submuestra de validación"
    prevalence = float(sub["label"].mean())
    assert abs(prevalence - val_info["prevalence"]) <= PREVALENCE_TOL, "prevalencia fuera de tolerancia"
    families = {k: int(v) for k, v in sub["attack_cat"].value_counts().sort_index().items()}
    assert set(families) == set(val_info["families"]), "faltan o sobran familias frente a la submuestra de validación"

    # 5. Guardar, con el mismo formato por conjunto que vqc_input.json
    out = {
        "purpose": "evaluation set for A(p) and R(p); disjoint from subsets.val of vqc_input.json",
        "seed": SEED,
        "commit": commit,
        "dirty": dirty,
        "source": str(INPUT_JSON),
        "source_sha256": sha256(INPUT_JSON),
        "excluded": "subsets.val.positions of vqc_input.json",
        "eval": {
            "file": VAL_CSV.name,
            "n": N_EVAL,
            "n_rows_file": len(val),
            "n_candidates": int(len(candidates)),
            "positions": [int(p) for p in positions],
            "prevalence": round(prevalence, 4),
            "families": families,
            "sha256": val_hash,
        },
    }
    save_json(out, OUTPUT_JSON)

    # Resumen en pantalla
    print(f"candidatas: {len(candidates)}  elegidas: {N_EVAL}  commit: {commit}")
    print(f"prevalencia: {prevalence:.4f} (submuestra de validación: {val_info['prevalence']})")
    for fam, n in families.items():
        print(f"  {fam:<15} eval {n:>5}   val {val_info['families'][fam]:>5}")


if __name__ == "__main__":
    main()