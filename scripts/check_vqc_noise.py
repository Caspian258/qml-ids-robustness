"""Comprobación 4d: el VQC entrenado (L = 1, semilla 42) en el chip simulado.

1. lam = 0: <ZZZZ> en el chip (transpilado a la cadena de Brisbane) coincide con Statevector de
   Qiskit en 200 filas, y el AUC en la submuestra de validación reproduce el de la Fase 1.
2. Informativo, lam = 1, 2, 4: AUC y variación de la atenuación entre flujos.

Valores esperados exactos (matriz de densidad): sin shots y sin error de lectura.
Usa la submuestra de validación (ajuste), no el conjunto de evaluación de las curvas.
"""

import json

import numpy as np
import pandas as pd
from qiskit import transpile
from qiskit.quantum_info import Pauli, SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from sklearn.metrics import roc_auc_score

from src.noise_models import build_noise_model, select_chain
from src.quantum_classifier import build_circuit
from src.reduction import to_angles

MODEL_JSON = "models/vqc/vqc_L1_seed42.json"   # pesos entrenados y AUC de validación de la Fase 1
INPUT_JSON = "models/vqc_input.json"           # escalador y posiciones de la submuestra de validación
VAL_CSV = "data/processed/val.csv"
LAMBDAS = (1.0, 2.0, 4.0)                      # valores informativos (lam = 0 se comprueba aparte)
N_SV = 200                                     # filas comparadas contra Statevector
CHUNK = 1000                                   # filas por llamada a Aer (lotes grandes son más lentos por fila)
AUC_TOL = 1e-9
SV_TOL = 1e-10


def load_val_subsample():
    # load_val_subsample: ángulos (n, 4) y etiquetas (n,) de la submuestra de validación de 5,000
    back = json.load(open(INPUT_JSON))
    val = pd.read_csv(VAL_CSV)
    sub = val.iloc[back["subsets"]["val"]["positions"]]
    angles = np.asarray(to_angles(sub, back["scaler"]), dtype=float)
    return angles, sub["label"].to_numpy()


def device_zzzz(tqc, params, values, chain, model):
    # device_zzzz: <ZZZZ> exacto del circuito transpilado `tqc` para cada fila de `values`
    # (una columna por parámetro, en el orden de `params`), bajo el modelo de ruido `model`
    circ = tqc.copy()
    circ.save_expectation_value(Pauli("ZZZZ"), list(chain))
    sim = AerSimulator(method="density_matrix", noise_model=model)
    out = []
    for start in range(0, len(values), CHUNK):
        block = values[start:start + CHUNK]
        binds = [{p: block[:, j].tolist() for j, p in enumerate(params)}]   # un juego de valores por fila
        res = sim.run(circ, parameter_binds=binds).result()
        out.extend(float(np.real(res.data(i)["expectation_value"])) for i in range(len(block)))
    return np.array(out)


def score(z):
    # score: score del VQC a partir de <ZZZZ>, igual que en la Fase 1
    return (1 - z) / 2


def main():
    # main: construye el circuito, lo transpila a la cadena y corre las comprobaciones
    model_info = json.load(open(MODEL_JSON))
    assert model_info["L"] == 1 and model_info["n_params"] == 8
    theta = np.array(model_info["theta"])

    angles, y = load_val_subsample()
    qc, x, th = build_circuit(4, model_info["L"])
    params = list(x) + list(th)                                       # orden de las columnas de `values`
    values = np.hstack([angles, np.tile(theta, (len(angles), 1))])    # misma theta para todas las filas

    b = FakeBrisbane()
    chain = select_chain(b)
    tqc = transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    assert set(tqc.parameters) == set(params), "el transpilado perdió o cambió parámetros"
    print(f"cadena {chain}; operaciones tras transpilar: {dict(tqc.count_ops())}")

    # 1a. lam = 0 frente a Statevector (referencia independiente del chip y del simulador NumPy)
    z0 = device_zzzz(tqc, params, values, chain, build_noise_model(b, 0.0, chain))
    zz = SparsePauliOp("ZZZZ")
    ref = np.array([float(np.real(Statevector(qc.assign_parameters(dict(zip(params, row))))
                                  .expectation_value(zz))) for row in values[:N_SV]])
    diff = np.max(np.abs(z0[:N_SV] - ref))
    assert diff < SV_TOL, f"lam = 0: diferencia con Statevector {diff:.2e}"
    print(f"[1a] lam = 0 frente a Statevector ({N_SV} filas): diferencia máxima {diff:.1e}")

    # 1b. lam = 0 reproduce el AUC de validación de la Fase 1
    auc0 = roc_auc_score(y, score(z0))
    assert abs(auc0 - model_info["AUC"]) < AUC_TOL, f"AUC {auc0} frente a {model_info['AUC']}"
    print(f"[1b] AUC lam = 0: {auc0:.6f} (Fase 1: {model_info['AUC']:.6f})")

    # 2. Informativo: AUC y atenuación por flujo (cociente z_lam / z_0 donde |z_0| no es casi 0)
    mask = np.abs(z0) > 0.05
    print(f"[2] lam    AUC       cociente z/z0: mín    mediana  máx    ({mask.sum()} filas con |z0| > 0.05)")
    for lam in LAMBDAS:
        z = device_zzzz(tqc, params, values, chain, build_noise_model(b, lam, chain))
        r = z[mask] / z0[mask]
        print(f"    {lam:<5}  {roc_auc_score(y, score(z)):.6f}   {r.min():.4f}  {np.median(r):.4f}  {r.max():.4f}")

    print("Comprobaciones 1a y 1b pasaron.")


if __name__ == "__main__":
    main()