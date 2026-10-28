"""Verificación de src/noise_models.py (decisión 4c).

1. La regla de qubits reproduce la cadena registrada de Brisbane: (112, 126, 125, 124).
2. lam = 1: las compuertas coinciden con NoiseModel.from_backend() y la lectura con properties().
3. lam = 0 y lam -> 0: un circuito de prueba de 4 qubits da el valor ideal de <ZZZZ>.
4. Informativo: <ZZZZ> del circuito de prueba para varios lam (sin lectura).
"""

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Pauli, SparsePauliOp, Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeBrisbane, FakeCairoV2

from src.noise_models import build_noise_model, readout_probabilities, scaled_backend, select_chain

EXPECTED_CHAIN = (112, 126, 125, 124)   # registrada en 01_Proyecto.md, decisión 4b
TOL = 1e-10


def test_circuit(seed=0):
    # test_circuit: circuito de 4 qubits con la misma forma que el VQC (RY, cadena de CX, RY),
    # con ángulos aleatorios fijos; no depende de los pesos entrenados
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(4)
    for i, a in enumerate(rng.uniform(0, np.pi, 4)):
        qc.ry(a, i)
    for i in range(3):
        qc.cx(i, i + 1)
    for i, a in enumerate(rng.uniform(-np.pi, np.pi, 4)):
        qc.ry(a, i)
    return qc


def zzzz_on_device(qc, backend, chain, model):
    # zzzz_on_device: <ZZZZ> exacto (matriz de densidad, sin shots) del circuito transpilado al
    # chip con los qubits lógicos 0..3 en `chain`, bajo el modelo de ruido `model`.
    # No incluye error de lectura: save_expectation_value no mide.
    tqc = transpile(qc, backend=backend, initial_layout=list(chain),
                    optimization_level=1, seed_transpiler=42)
    tqc.save_expectation_value(Pauli("ZZZZ"), list(chain))
    sim = AerSimulator(method="density_matrix", noise_model=model)
    return float(np.real(sim.run(tqc).result().data()["expectation_value"]))


def main():
    # main: corre las cuatro comprobaciones; cualquier fallo detiene el script con un mensaje
    b = FakeBrisbane()

    # 1. Regla de qubits
    chain = select_chain(b)
    assert chain == EXPECTED_CHAIN, f"cadena {chain} distinta de la registrada {EXPECTED_CHAIN}"
    print(f"[1] Brisbane: cadena {chain} (coincide con la registrada)")
    print(f"    Cairo:    cadena {select_chain(FakeCairoV2())}")

    # 2a. lam = 1, compuertas: la copia escalada con lam = 1 debe dar el mismo modelo que el backend original
    ref = NoiseModel.from_backend(b, readout_error=False)
    same = NoiseModel.from_backend(scaled_backend(b, 1.0), readout_error=False)
    assert same == ref, "lam = 1: el modelo de compuertas no coincide con from_backend"
    print("[2] lam = 1: compuertas idénticas a from_backend")

    # 2b. lam = 1, lectura: cada qubit de la cadena con su P(1|0) y P(0|1) de properties()
    model = build_noise_model(b, 1.0, chain)
    ro = {tuple(e["gate_qubits"][0]): np.array(e["probabilities"])
          for e in model.to_dict()["errors"] if e["type"] == "roerror"}
    for q, (p10, p01) in readout_probabilities(b, chain).items():
        expected = np.array([[1 - p10, p10], [p01, 1 - p01]])
        assert np.allclose(ro[(q,)], expected, atol=TOL), f"lectura del qubit {q} no coincide"
        kind = "simétrica" if abs(p10 - p01) < 1e-12 else "asimétrica"
        print(f"    q{q}: P(1|0) {p10:.4f}  P(0|1) {p01:.4f}  ({kind})")

    # 2c. lam = 2: errores de compuerta x2 y T1, T2 /2 en los qubits y conexiones de la cadena.
    #     (con lam = 1 escalar y no escalar dan lo mismo; esta comprobación sí detecta un escalado ausente)
    b2 = scaled_backend(b, 2.0)
    for i in range(3):
        key = next(k for k in b.target["ecr"] if set(k) == {chain[i], chain[i + 1]})
        e0, e2 = b.target["ecr"][key].error, b2.target["ecr"][key].error
        assert abs(e2 - 2 * e0) < TOL, f"ECR {key}: {e2} no es el doble de {e0}"
    for q in chain:
        qp0, qp2 = b.target.qubit_properties[q], b2.target.qubit_properties[q]
        assert abs(qp2.t1 - qp0.t1 / 2) < 1e-12 * qp0.t1, f"T1 del qubit {q} no se escaló"
        assert abs(qp2.t2 - qp0.t2 / 2) < 1e-12 * qp0.t2, f"T2 del qubit {q} no se escaló"
    print("    lam = 2: ECR x2 y T1, T2 /2 en la cadena")

    # 3. lam = 0 y lam -> 0 reproducen el valor ideal en el chip
    qc = test_circuit()
    ideal = float(np.real(Statevector(qc).expectation_value(SparsePauliOp("ZZZZ"))))
    at0 = zzzz_on_device(qc, b, chain, build_noise_model(b, 0.0, chain))
    near0 = zzzz_on_device(qc, b, chain, build_noise_model(b, 1e-6, chain))
    assert abs(at0 - ideal) < TOL, f"lam = 0: {at0} frente al ideal {ideal}"
    assert abs(near0 - ideal) < 1e-4, f"lam = 1e-6: {near0} frente al ideal {ideal}"
    print(f"[3] ideal {ideal:+.6f}   lam=0 {at0:+.6f}   lam=1e-6 {near0:+.6f}")

    # 4. Informativo: cómo cambia <ZZZZ> con lam (compuertas y relajación; la lectura no entra aquí)
    print("[4] <ZZZZ> del circuito de prueba frente a lam:")
    for lam in (0.0, 0.5, 1.0, 2.0, 4.0):
        v = zzzz_on_device(qc, b, chain, build_noise_model(b, lam, chain))
        print(f"    lam {lam:>4}: {v:+.6f}   cociente frente al ideal {v / ideal:.4f}")

    print("Todas las comprobaciones pasaron.")


if __name__ == "__main__":
    main()