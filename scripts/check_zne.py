"""Verifica la parte de ZNE de src/mitigation.py.

1. Extrapolación (sin simulador): pesos de Richardson y lineal para c = 1, 3, 5; Richardson
   recupera exactamente el valor en cero de datos cuadráticos y el ajuste lineal el de datos
   lineales; factor de error estándar sqrt(sum w^2).
2. Identidades de compuertas usadas al invertir: ECR · ECR = I y rz(π) sx rz(π) = sx^† (salvo fase).
3. Plegado del VQC transpilado a la cadena: c veces las ECR, sx y x del original; mismos parámetros.
4. Sin ruido, el circuito plegado da el mismo <ZZZZ> que el original (200 filas).
5. Con ruido (lam = 1 y 4, valores esperados exactos, sin shots ni lectura): ZNE reduce el sesgo
   frente al ideal en la submuestra de validación. Richardson debe reducir la mediana de |z - z_ideal|.
"""

import json

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import ECRGate
from qiskit.quantum_info import Operator
from qiskit_ibm_runtime.fake_provider import FakeBrisbane
from sklearn.metrics import roc_auc_score

from scripts.check_vqc_noise import MODEL_JSON, device_zzzz, load_val_subsample, score
from src.mitigation import extrapolate, fold_global, zne_weights
from src.noise_models import build_noise_model, select_chain
from src.quantum_classifier import build_circuit

FACTORS = (1, 3, 5)
LAMBDAS = (1.0, 4.0)
N_EQ = 200          # filas para la comprobación de equivalencia sin ruido
TOL = 1e-10


def check_weights():
    # check_weights: pesos conocidos y exactitud sobre datos sintéticos
    w_r, w_l = zne_weights(FACTORS, "richardson"), zne_weights(FACTORS, "linear")
    assert np.allclose(w_r, [15 / 8, -5 / 4, 3 / 8]), w_r
    assert np.allclose(w_l, [13 / 12, 1 / 3, -5 / 12]), w_l
    c = np.array(FACTORS, dtype=float)
    rng = np.random.default_rng(42)
    a, b2, d = rng.normal(size=(3, 100))                       # 100 curvas aleatorias
    quad = a + np.outer(c, b2) + np.outer(c ** 2, d)            # y(c) = a + b c + d c^2
    lin = a + np.outer(c, b2)                                   # y(c) = a + b c
    e_r = np.max(np.abs(extrapolate(FACTORS, quad, "richardson") - a))
    e_l = np.max(np.abs(extrapolate(FACTORS, lin, "linear") - a))
    assert e_r < TOL and e_l < TOL, (e_r, e_l)
    print(f"[1] pesos Richardson {np.round(w_r, 4)}, lineal {np.round(w_l, 4)}; "
          f"factor de error estándar ×{np.sqrt(np.sum(w_r ** 2)):.2f} / ×{np.sqrt(np.sum(w_l ** 2)):.2f}; "
          f"error en datos sintéticos {e_r:.1e} / {e_l:.1e}")


def check_gate_identities():
    # check_gate_identities: las dos identidades en las que se apoya _inverse_isa
    ecr = Operator(ECRGate())
    assert ecr.compose(ecr).equiv(Operator(np.eye(4))), "ECR no es su propia inversa"
    qc = QuantumCircuit(1)
    qc.rz(np.pi, 0)
    qc.sx(0)
    qc.rz(np.pi, 0)
    ref = QuantumCircuit(1)
    ref.sxdg(0)
    assert Operator(qc).equiv(Operator(ref)), "rz(π) sx rz(π) no es sx^†"
    print("[2] ECR·ECR = I y rz(π) sx rz(π) = sx^† (salvo fase)")


def main():
    # main: prepara el VQC transpilado (igual que check_vqc_noise.py) y corre las comprobaciones
    check_weights()
    check_gate_identities()

    info = json.load(open(MODEL_JSON))
    theta = np.array(info["theta"])
    angles, y = load_val_subsample()
    qc, x, th = build_circuit(4, info["L"])
    params = list(x) + list(th)
    values = np.hstack([angles, np.tile(theta, (len(angles), 1))])
    b = FakeBrisbane()
    chain = select_chain(b)
    tqc = transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)

    # 3. Conteo de compuertas y parámetros tras plegar
    base = dict(tqc.count_ops())
    folded = {c: fold_global(tqc, c) for c in FACTORS}
    for c, fc in folded.items():
        ops = dict(fc.count_ops())
        for g in ("ecr", "sx", "x"):
            assert ops.get(g, 0) == c * base.get(g, 0), f"c = {c}: {g} {ops.get(g, 0)} frente a {c * base.get(g, 0)}"
        assert set(fc.parameters) == set(params), f"c = {c}: el plegado cambió los parámetros"
    print("[3] compuertas por factor: " + "; ".join(
        f"c = {c}: ecr {dict(fc.count_ops())['ecr']}, sx {dict(fc.count_ops())['sx']}" for c, fc in folded.items()))

    # 4. Sin ruido, plegar no cambia el valor esperado
    ideal_model = build_noise_model(b, 0.0, chain)
    z_ideal = device_zzzz(tqc, params, values, chain, ideal_model)
    for c in FACTORS[1:]:
        zc = device_zzzz(folded[c], params, values[:N_EQ], chain, ideal_model)
        d = np.max(np.abs(zc - z_ideal[:N_EQ]))
        assert d < TOL, f"c = {c} sin ruido: diferencia {d:.1e}"
    print(f"[4] sin ruido, plegado = original en {N_EQ} filas (tolerancia {TOL:.0e})")

    # 5. Con ruido: sesgo frente al ideal, sin y con ZNE (valores exactos)
    print(f"[5] {len(values)} filas; mediana de |z - z_ideal| y AUC (ideal {roc_auc_score(y, score(z_ideal)):.4f})")
    print("    lam   sin ZNE          Richardson       lineal")
    for lam in LAMBDAS:
        model = build_noise_model(b, lam, chain)
        zs = np.array([device_zzzz(folded[c], params, values, chain, model) for c in FACTORS])
        cols = {"raw": zs[0],
                "richardson": extrapolate(FACTORS, zs, "richardson"),
                "linear": extrapolate(FACTORS, zs, "linear")}
        bias = {k: np.median(np.abs(v - z_ideal)) for k, v in cols.items()}
        auc = {k: roc_auc_score(y, score(v)) for k, v in cols.items()}
        print("    " + f"{lam:<5} " + "  ".join(f"{bias[k]:.4f} ({auc[k]:.4f})" for k in cols))
        assert bias["richardson"] < bias["raw"], f"lam = {lam}: Richardson no reduce el sesgo"
    print("Comprobaciones 1 a 5 pasaron.")


if __name__ == "__main__":
    main()