"""Verifica la parte de lectura de src/mitigation.py.

1. Álgebra (sin simulador): apply_tensored coincide con el producto de Kronecker explícito;
   aplicar y luego invertir devuelve la distribución original; con lectura simétrica la paridad
   solo se reescala por prod(a_i) (§2 de 01_Proyecto.md).
2. Calibración en Aer (FakeBrisbane, cadena 4b, lam = 1 y 8, 4,096 shots): las probabilidades de
   lectura estimadas coinciden con las del modelo dentro del error de muestreo.
"""

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane

from src.mitigation import (apply_tensored, calibration_circuits, counts_to_probs,
                            mitigate_readout, parity, readout_matrices)
from src.noise_models import build_noise_model, readout_probabilities, select_chain

N = 4
SHOTS = 4096
LAMBDAS = (1.0, 8.0)
ALG_TOL = 1e-12


def random_confusion(rng, sym=False):
    # random_confusion: matriz de confusión 2x2 aleatoria con errores en [0, 0.2);
    # con sym=True, P(1|0) = P(0|1)
    p10 = rng.uniform(0, 0.2)
    p01 = p10 if sym else rng.uniform(0, 0.2)
    return np.array([[1 - p10, p01], [p10, 1 - p01]])


def check_algebra():
    # check_algebra: comprobaciones exactas, sin simulador
    rng = np.random.default_rng(42)
    mats = [random_confusion(rng) for _ in range(N)]
    probs = rng.dirichlet(np.ones(2 ** N), size=50)          # 50 distribuciones aleatorias

    full = mats[3]
    for M in (mats[2], mats[1], mats[0]):                    # kron(A3, A2, A1, A0): bit 0 al final
        full = np.kron(full, M)
    d1 = np.max(np.abs(apply_tensored(probs, mats) - probs @ full.T))
    assert d1 < ALG_TOL, f"apply_tensored frente a Kronecker: {d1:.1e}"

    d2 = np.max(np.abs(mitigate_readout(apply_tensored(probs, mats), mats) - probs))
    assert d2 < ALG_TOL, f"aplicar e invertir: {d2:.1e}"

    sym = [random_confusion(rng, sym=True) for _ in range(N)]
    scale = np.prod([1 - 2 * A[1, 0] for A in sym])         # a_i = 1 - P(1|0) - P(0|1)
    d3 = np.max(np.abs(parity(apply_tensored(probs, sym), N) - scale * parity(probs, N)))
    assert d3 < ALG_TOL, f"lectura simétrica, reescalado de la paridad: {d3:.1e}"
    print(f"[1] álgebra: Kronecker {d1:.1e}, ida y vuelta {d2:.1e}, reescalado simétrico {d3:.1e}")


def check_calibration():
    # check_calibration: estima las matrices en Aer y las compara con las del modelo escalado
    b = FakeBrisbane()
    chain = select_chain(b)
    true = readout_probabilities(b, chain)                   # {qubit físico: (P(1|0), P(0|1))} con lam = 1
    sx_max = max(b.target["sx"][(q,)].error for q in chain)
    tcs = transpile(calibration_circuits(N), backend=b, initial_layout=list(chain),
                    optimization_level=1, seed_transpiler=42)
    print(f"[2] cadena {chain}, {SHOTS} shots; tolerancia = 4 errores estándar + 2·lam·error de sx")
    print("    lam   qubit  dir     modelo   estimado  |dif|    tol")
    ok = True
    for lam in LAMBDAS:
        sim = AerSimulator(noise_model=build_noise_model(b, lam, chain), seed_simulator=42)
        res = sim.run(tcs, shots=SHOTS).result()
        mats = readout_matrices(counts_to_probs(res.get_counts(0), N),
                                counts_to_probs(res.get_counts(1), N), N)
        for i, q in enumerate(chain):                        # qubit lógico i = físico chain[i]
            for name, est, ref in (("1|0", mats[i][1, 0], lam * true[q][0]),
                                   ("0|1", mats[i][0, 1], lam * true[q][1])):
                tol = 4 * np.sqrt(ref * (1 - ref) / SHOTS) + 2 * lam * sx_max
                flag = "" if abs(est - ref) <= tol else "  <-- fuera"
                ok &= abs(est - ref) <= tol
                print(f"    {lam:<5} {q:<6} {name}   {ref:.4f}   {est:.4f}    {abs(est - ref):.4f}  {tol:.4f}{flag}")
    assert ok, "alguna probabilidad estimada queda fuera de tolerancia (ver tabla)"


def main():
    # main: corre ambas comprobaciones
    check_algebra()
    check_calibration()
    print("Comprobaciones 1 y 2 pasaron.")


if __name__ == "__main__":
    main()