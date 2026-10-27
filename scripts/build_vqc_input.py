"""Entrada del VQC (paso 12): columnas, escalador a ángulos e índices de submuestras.

Lee k de results/reduced_selection.json, ajusta el escalado a ángulos con train.csv completo
(división de la semilla 42) y elige submuestras estratificadas por familia de train.csv, val.csv
y test.csv. Guarda posiciones de fila, no copias de datos, en models/vqc_input.json.
Ningún modelo se entrena ni se evalúa aquí.

Uso: python -m scripts.build_vqc_input
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.reduced_baselines import git_state          # mismo criterio de "dirty" (excluye results/)
from src.reduction import fit_angle_scaler, save_json, stratified_subsample, to_angles

SEED = 42                                                # división de train.csv / val.csv
SIZES = {"train": 2_000, "val": 5_000, "test": 10_000}   # tamaños registrados en la bitácora
DATA = Path("data/processed")
SEL_JSON = Path("results/reduced_selection.json")
OUT = Path("models/vqc_input.json")


def sha256(path):
    # sha256: huella del archivo de origen; si el CSV cambia, las posiciones guardadas dejan de ser válidas
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    # main: construye, guarda y verifica la entrada del VQC
    sel = json.loads(SEL_JSON.read_text())
    k = sel["k_star"]
    cols = sel["selection_no_ttl"][:k]                   # primeras k columnas de la lista canónica
    frames = {name: pd.read_csv(DATA / f"{name}.csv") for name in SIZES}

    scaler = fit_angle_scaler(frames["train"], cols)     # ajustado con train.csv completo, no con la submuestra
    subsets = {}
    for name, n in SIZES.items():
        df = frames[name]
        pos = stratified_subsample(df, n, SEED)          # posiciones de fila dentro del CSV
        sub = df.iloc[pos]
        _, clipped = to_angles(sub, scaler, return_clipped=True)
        subsets[name] = {
            "file": f"{name}.csv", "sha256": sha256(DATA / f"{name}.csv"),
            "n_rows_file": len(df), "n": len(pos),
            "prevalence": float(sub["label"].mean()),
            "families": {str(f): int(c) for f, c in sub["attack_cat"].value_counts().items()},
            "clipped_fraction": clipped,
            "positions": pos.tolist(),
        }
        print(f"{name:5s} n={len(pos):6,d}  prevalencia={sub['label'].mean():.3f}  "
              f"recorte máx={max(clipped.values()):.4f}")

    commit, dirty = git_state()
    save_json({"commit": commit, "dirty": dirty, "seed": SEED, "k": k, "columns": cols,
               "scaler": scaler, "subsets": subsets,
               "source_selection": str(SEL_JSON)}, OUT)

    # Verificación: recarga el JSON y reconstruye los ángulos desde cero
    back = json.loads(OUT.read_text())
    for name, n in SIZES.items():
        theta = to_angles(frames[name].iloc[back["subsets"][name]["positions"]], back["scaler"])
        assert theta.shape == (n, k), theta.shape
        assert theta.min() >= 0 and theta.max() <= np.pi
    print(f"verificación OK: k={k}, columnas={cols}, commit={commit}, dirty={dirty}")


if __name__ == "__main__":
    main()
