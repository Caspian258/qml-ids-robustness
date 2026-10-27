"""Reducción del dataset para el VQC (paso 12, Fase 0).

Selección de columnas por información mutua con filtro de redundancia, escalado a ángulos en
[0, pi] y submuestras estratificadas. Todas las reglas se ajustan solo con train.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split

TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]   # excluidas del VQC (bitácora, 2026-10-27)
K_GRID = (4, 6, 8)                            # número de qubits candidatos
RHO_MAX = 0.9                                 # |Spearman| máximo permitido entre columnas seleccionadas
ANGLE_MAX = float(np.pi)                      # los ángulos viven en [0, pi]


def binary_mask(X):
    # binary_mask: True para cada columna que solo toma valores en {0, 1}.
    # mutual_info_classif usa conteos para estas columnas y un estimador kNN para las continuas.
    return X.apply(lambda c: set(c.unique()) <= {0, 1}).to_numpy()


def mi_ranking(X, y, seed):
    # mi_ranking: información mutua (en nats) entre cada columna y la etiqueta, de mayor a menor.
    # `seed` fija el ruido interno del estimador kNN para que el resultado sea reproducible.
    mi = mutual_info_classif(X.to_numpy(dtype=float), np.asarray(y),
                             discrete_features=binary_mask(X), random_state=seed)
    return pd.Series(mi, index=X.columns).sort_values(ascending=False)


def select_features(X, y, seed, k_max=max(K_GRID), rho_max=RHO_MAX):
    # select_features: recorre el ranking de MI y acepta una columna solo si su |Spearman| con
    # todas las ya aceptadas es <= rho_max; se detiene al llegar a k_max.
    # Los primeros k elementos de la lista son la selección para k qubits (selecciones anidadas).
    # Devuelve (seleccionadas en orden, descartadas como (columna, con cuál chocó, |rho|), ranking de MI).
    ranking = mi_ranking(X, y, seed)
    rho = X.rank().corr().abs()               # Spearman = Pearson calculado sobre los rangos
    selected, rejected = [], []
    for f in ranking.index:
        if len(selected) == k_max:
            break
        clash = rho.loc[f, selected]          # |rho| contra cada columna ya aceptada (vacío al inicio)
        if len(selected) and (clash > rho_max).any():
            rejected.append((f, clash.idxmax(), float(clash.max())))
        else:
            selected.append(f)
    return selected, rejected, ranking


def _check_nonnegative(X, columns):
    # _check_nonnegative: log1p solo tiene sentido físico para conteos, bytes, tiempos y tasas (>= 0);
    # falla en vez de recortar en silencio si aparece un valor negativo.
    if (X[columns].to_numpy(dtype=float) < 0).any():
        raise ValueError("valores negativos en columnas que se transforman con log1p")


def fit_angle_scaler(X_train, columns):
    # fit_angle_scaler: aprende, solo con train, la transformación x -> theta en [0, pi]:
    #   theta = pi * (log1p(x) - lo) / (hi - lo),  con lo, hi = mínimo y máximo de log1p(x) en train.
    # Devuelve un dict serializable a JSON con todo lo necesario para aplicarla e invertirla.
    _check_nonnegative(X_train, columns)
    Z = np.log1p(X_train[columns].to_numpy(dtype=float))
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    if (hi <= lo).any():
        raise ValueError("columna constante en train: no se puede escalar")
    return {"columns": list(columns), "transform": "log1p_minmax_clip",
            "angle_max": ANGLE_MAX, "lo": lo.tolist(), "hi": hi.tolist()}


def to_angles(X, scaler, return_clipped=False):
    # to_angles: aplica la transformación guardada en `scaler` y devuelve una matriz (filas, k) de ángulos.
    # Los valores fuera del rango de train (posibles en val/test) se recortan a 0 o a pi.
    # Con return_clipped=True devuelve además la fracción de filas recortadas en cada columna.
    cols = scaler["columns"]
    _check_nonnegative(X, cols)
    lo, hi = np.array(scaler["lo"]), np.array(scaler["hi"])
    theta = ANGLE_MAX * (np.log1p(X[cols].to_numpy(dtype=float)) - lo) / (hi - lo)
    clipped = ((theta < 0) | (theta > ANGLE_MAX)).mean(axis=0)
    theta = np.clip(theta, 0.0, ANGLE_MAX)
    return (theta, dict(zip(cols, clipped.tolist()))) if return_clipped else theta


def from_angles(theta, scaler):
    # from_angles: inversa de to_angles (sin deshacer el recorte): ángulos -> unidades originales.
    # La Fase 3 la usa para traducir una perturbación en el circuito a bytes, tiempo o tasa.
    lo, hi = np.array(scaler["lo"]), np.array(scaler["hi"])
    return np.expm1(lo + np.asarray(theta, dtype=float) / ANGLE_MAX * (hi - lo))


def stratified_subsample(df, n, seed, by="attack_cat"):
    # stratified_subsample: posiciones de fila (0..len(df)-1) de n filas elegidas al azar,
    # conservando la proporción de cada valor de `by` (por defecto, cada familia de ataque).
    # Devuelve posiciones ordenadas, no copias de los datos.
    positions = np.arange(len(df))
    chosen, _ = train_test_split(positions, train_size=n,
                                 stratify=df[by].to_numpy(), random_state=seed)
    return np.sort(chosen)


def save_json(obj, path):
    # save_json: escribe un dict como JSON legible (indentado, claves ordenadas) y crea la carpeta si falta.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
