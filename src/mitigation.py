"""Mitigación de error cuántico (decisión 6).

Parte 1, lectura: inversión por qubit (tensored) con matrices estimadas por calibración.
Parte 2, ZNE: plegado global del circuito ya transpilado y extrapolación a ruido cero
(Richardson, principal; ajuste lineal por mínimos cuadrados, secundaria).

Convención de bits (la de Qiskit): el qubit lógico i se mide en el bit clásico i, y en las
claves de `counts` el bit clásico 0 es el carácter de la derecha. El índice de un resultado en
un vector de probabilidades es sum_i b_i 2^i.
"""

import numpy as np
from qiskit import QuantumCircuit


def calibration_circuits(n):
    # calibration_circuits: dos circuitos lógicos de n qubits que preparan |0...0> y |1...1> y
    # miden el qubit i en el bit clásico i; se transpilan con la misma cadena que el VQC
    circs = []
    for flip in (False, True):
        qc = QuantumCircuit(n, n, name=f"cal_{int(flip)}")
        if flip:
            qc.x(range(n))
        qc.measure(range(n), range(n))
        circs.append(qc)
    return circs


def counts_to_probs(counts, n):
    # counts_to_probs: dict de Qiskit {'b_{n-1}...b_0': cuenta} -> vector de 2^n frecuencias
    # relativas, con índice sum_i b_i 2^i
    p = np.zeros(2 ** n)
    for key, c in counts.items():
        p[int(key.replace(" ", ""), 2)] += c
    return p / p.sum()


def readout_matrices(p0, p1, n):
    # readout_matrices: matriz de confusión 2x2 de cada qubit, A_i[leído, preparado], estimada con
    # las marginales de los circuitos de calibración (p0: preparado |0...0>, p1: preparado |1...1>);
    # cada columna suma 1
    idx = np.arange(2 ** n)
    mats = []
    for i in range(n):
        bit = (idx >> i) & 1
        p10 = p0[bit == 1].sum()        # P_i(1|0): preparado 0, leído 1
        p01 = p1[bit == 0].sum()        # P_i(0|1): preparado 1, leído 0
        mats.append(np.array([[1 - p10, p01],
                              [p10, 1 - p01]]))
    return mats


def apply_tensored(probs, mats):
    # apply_tensored: aplica (M_{n-1} ⊗ ... ⊗ M_0) a cada fila de `probs` (forma (m, 2^n)) sin
    # construir la matriz completa; la matriz mats[i] actúa sobre el bit i del índice
    n = len(mats)
    probs = np.atleast_2d(np.asarray(probs, dtype=float))
    t = probs.reshape((probs.shape[0],) + (2,) * n)     # ejes 1..n = bits n-1, ..., 0
    for i, M in enumerate(mats):
        axis = n - i                                     # el bit i ocupa el eje n - i
        t = np.moveaxis(np.tensordot(M, t, axes=([1], [axis])), 0, axis)
    return t.reshape(probs.shape)


def mitigate_readout(probs, mats):
    # mitigate_readout: corrige el error de lectura aplicando ⊗_i A_i^{-1}; el resultado puede
    # tener entradas negativas (cuasiprobabilidades), válidas para calcular valores esperados
    return apply_tensored(probs, [np.linalg.inv(A) for A in mats])


def parity(probs, n):
    # parity: <Z^{⊗n}> = sum_b p(b) (-1)^{popcount(b)}, una por fila de `probs`
    idx = np.arange(2 ** n)
    sign = 1 - 2 * (np.array([bin(k).count("1") for k in idx]) % 2)
    return np.atleast_2d(probs) @ sign


# ---------------------------------------------------------------- Parte 2: ZNE

def _inverse_isa(circ):
    # _inverse_isa: inversa de un circuito ya transpilado, escrita solo con compuertas de la base
    # del dispositivo para que el modelo de ruido les asigne su error:
    # ecr y x son su propia inversa; rz(θ)^† = rz(-θ); sx^† = rz(π) · sx · rz(π) salvo fase global
    inv = circ.copy_empty_like()
    for inst in reversed(circ.data):
        op, q = inst.operation, inst.qubits
        if op.name in ("ecr", "cx", "x", "id"):
            inv.append(op, q)
        elif op.name == "rz":
            inv.rz(-op.params[0], q[0])
        elif op.name == "sx":
            inv.rz(np.pi, q[0])
            inv.sx(q[0])
            inv.rz(np.pi, q[0])
        else:
            raise ValueError(f"compuerta no prevista al invertir: {op.name}")
    return inv


def fold_global(circ, c):
    # fold_global: plegado global U -> U (U^† U)^k con c = 2k + 1 impar, sobre un circuito YA
    # transpilado (no se vuelve a transpilar: el optimizador cancelaría U^† U). Las mediciones
    # finales se separan y se añaden al final: el error de lectura no se amplifica
    if c < 1 or c % 2 == 0:
        raise ValueError(f"el factor de plegado debe ser impar y >= 1, no {c}")
    body, meas = circ.copy_empty_like(), []
    for inst in circ.data:
        if inst.operation.name == "measure":
            meas.append(inst)
        elif inst.operation.name == "barrier":
            continue
        elif meas:
            raise ValueError("hay compuertas después de una medición; no se puede plegar")
        else:
            body.append(inst.operation, inst.qubits, inst.clbits)
    inv = _inverse_isa(body)
    out = body.copy()
    for _ in range((c - 1) // 2):
        out.compose(inv, inplace=True)
        out.compose(body, inplace=True)
    for inst in meas:
        out.append(inst.operation, inst.qubits, inst.clbits)
    return out


def zne_weights(factors, method):
    # zne_weights: pesos w tales que el valor extrapolado a ruido cero es sum_j w_j y(c_j);
    # "richardson": polinomio que pasa por todos los puntos (Lagrange evaluado en c = 0);
    # "linear": intercepto del ajuste lineal por mínimos cuadrados.
    # sqrt(sum w_j^2) es el factor que multiplica el error estándar con shots iguales por factor
    c = np.asarray(factors, dtype=float)
    if method == "richardson":
        return np.array([np.prod([ck / (ck - cj) for ck in c if ck != cj]) for cj in c])
    if method == "linear":
        X = np.column_stack([np.ones_like(c), c])
        return np.linalg.pinv(X)[0]
    raise ValueError(f"método de extrapolación desconocido: {method}")


def extrapolate(factors, values, method):
    # extrapolate: valor a ruido cero; `values` tiene forma (len(factors), m), una fila por factor
    return zne_weights(factors, method) @ np.asarray(values, dtype=float)