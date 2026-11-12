"""Checks of the noise model and of ZNE folding on FakeCairoV2 (sensitivity appendix).

Same checks as scripts/check_noise_models.py and scripts/check_zne.py, adapted to a chip whose
qubit chain uses two different 2-qubit gates (cx on 10->12 and 18->15, ecr on 15->12). Reuses
the functions of those scripts without modifying them.

1. The qubit rule (decision 4b) gives the chain (10, 12, 15, 18).
2. lam = 1: gates identical to NoiseModel.from_backend() and readout identical to properties().
   lam = 2: the error of each chain link is doubled, looked up in the 2-qubit gate the link
   actually has (cx or ecr), and T1, T2 of each chain qubit are halved.
3. lam = 0 and lam = 1e-6: the 4-qubit test circuit gives the ideal <ZZZZ>.
4. CX·CX = I and ECR·ECR = I (the self-inverse gates used when folding).
5. Folding the transpiled VQC with c = 1, 3, 5 multiplies by c the cx, ecr, sx and x gates and
   keeps the parameters; without noise, folded = original on 200 rows (tolerance 1e-10).
6. lambda ceiling = 0.5 / largest readout error of the chain; 24 must be below it.
Any failure stops the script with a message.
"""

import json

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CXGate, ECRGate
from qiskit.quantum_info import Operator, SparsePauliOp, Statevector
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeCairoV2

from scripts.check_noise_models import test_circuit, zzzz_on_device
from scripts.check_vqc_noise import MODEL_JSON, device_zzzz, load_val_subsample
from scripts.check_zne import FACTORS, N_EQ, TOL
from src.mitigation import fold_global
from src.noise_models import build_noise_model, readout_probabilities, scaled_backend, select_chain
from src.quantum_classifier import build_circuit

EXPECTED_CHAIN = (10, 12, 15, 18)     # measured with the Cairo preflight
TWO_QUBIT_GATES = ("cx", "ecr")       # native 2-qubit gates of FakeCairoV2
FOLDED_GATES = ("cx", "ecr", "sx", "x")
LAM_MAX_GRID = 24.0                   # largest lambda of the reduced protocol


def link_gate(backend, a, b):
    # link_gate: (gate name, qargs) of the single 2-qubit gate defined on the pair {a, b};
    # fails if the pair has none or more than one, so the lookup is never ambiguous
    found = [(g, k) for g in TWO_QUBIT_GATES if g in backend.target.operation_names
             for k in backend.target[g] if set(k) == {a, b}]
    assert len(found) == 1, f"pair {a}-{b}: expected one 2-qubit gate, found {found}"
    return found[0]


def check_chain(b):
    # check_chain: [1] the qubit rule reproduces the expected Cairo chain
    chain = select_chain(b)
    assert chain == EXPECTED_CHAIN, f"chain {chain} differs from the expected {EXPECTED_CHAIN}"
    print(f"[1] Cairo: chain {chain} (matches the expected one)")
    return chain


def check_scaling(b, chain):
    # check_scaling: [2] lam = 1 equals from_backend / properties(); lam = 2 doubles the link
    # errors (cx or ecr) and halves T1, T2 on the chain
    ref = NoiseModel.from_backend(b, readout_error=False)
    same = NoiseModel.from_backend(scaled_backend(b, 1.0), readout_error=False)
    assert same == ref, "lam = 1: the gate model does not match from_backend"
    print("[2] lam = 1: gates identical to from_backend")

    model = build_noise_model(b, 1.0, chain)
    ro = {tuple(e["gate_qubits"][0]): np.array(e["probabilities"])
          for e in model.to_dict()["errors"] if e["type"] == "roerror"}
    for q, (p10, p01) in readout_probabilities(b, chain).items():
        expected = np.array([[1 - p10, p10], [p01, 1 - p01]])
        assert np.allclose(ro[(q,)], expected, atol=TOL), f"readout of qubit {q} does not match"
        print(f"    q{q}: P(1|0) {p10:.4f}  P(0|1) {p01:.4f}")

    b2 = scaled_backend(b, 2.0)
    for i in range(len(chain) - 1):
        g, key = link_gate(b, chain[i], chain[i + 1])
        e0, e2 = b.target[g][key].error, b2.target[g][key].error
        assert abs(e2 - 2 * e0) < TOL, f"{g} {key}: {e2} is not twice {e0}"
        print(f"    lam = 2: {g} {key[0]}->{key[1]} error {e0:.3e} -> {e2:.3e}")
    for q in chain:
        qp0, qp2 = b.target.qubit_properties[q], b2.target.qubit_properties[q]
        assert abs(qp2.t1 - qp0.t1 / 2) < 1e-12 * qp0.t1, f"T1 of qubit {q} was not scaled"
        assert abs(qp2.t2 - qp0.t2 / 2) < 1e-12 * qp0.t2, f"T2 of qubit {q} was not scaled"
    print("    lam = 2: T1, T2 /2 on the chain")


def check_ideal_limit(b, chain):
    # check_ideal_limit: [3] lam = 0 and lam = 1e-6 reproduce the ideal <ZZZZ> on the chip
    qc = test_circuit()
    ideal = float(np.real(Statevector(qc).expectation_value(SparsePauliOp("ZZZZ"))))
    at0 = zzzz_on_device(qc, b, chain, build_noise_model(b, 0.0, chain))
    near0 = zzzz_on_device(qc, b, chain, build_noise_model(b, 1e-6, chain))
    assert abs(at0 - ideal) < TOL, f"lam = 0: {at0} vs ideal {ideal}"
    assert abs(near0 - ideal) < 1e-4, f"lam = 1e-6: {near0} vs ideal {ideal}"
    print(f"[3] ideal {ideal:+.6f}   lam=0 {at0:+.6f}   lam=1e-6 {near0:+.6f}")


def check_gate_identities():
    # check_gate_identities: [4] cx and ecr are their own inverse (same qubit order)
    eye = Operator(np.eye(4))
    for name, gate in (("CX", CXGate()), ("ECR", ECRGate())):
        op = Operator(gate)
        assert op.compose(op).equiv(eye), f"{name} is not its own inverse"
    print("[4] CX·CX = I and ECR·ECR = I")


def check_folding(b, chain):
    # check_folding: [5] gate counts and parameters after folding the transpiled VQC, and
    # folded = original without noise on N_EQ rows of the validation subsample
    info = json.load(open(MODEL_JSON))
    theta = np.array(info["theta"])
    angles, _ = load_val_subsample()
    qc, x, th = build_circuit(4, info["L"])
    params = list(x) + list(th)
    values = np.hstack([angles[:N_EQ], np.tile(theta, (N_EQ, 1))])
    tqc = transpile(qc, backend=b, initial_layout=list(chain), optimization_level=1, seed_transpiler=42)
    base = dict(tqc.count_ops())
    assert base.get("cx", 0) > 0 and base.get("ecr", 0) > 0, f"the transpiled VQC should use cx and ecr: {base}"

    folded = {c: fold_global(tqc, c) for c in FACTORS}
    for c, fc in folded.items():
        ops = dict(fc.count_ops())
        for g in FOLDED_GATES:
            assert ops.get(g, 0) == c * base.get(g, 0), f"c = {c}: {g} {ops.get(g, 0)} vs {c * base.get(g, 0)}"
        assert set(fc.parameters) == set(params), f"c = {c}: folding changed the parameters"
    print("[5] gates per factor: " + "; ".join(
        f"c = {c}: " + ", ".join(f"{g} {dict(fc.count_ops()).get(g, 0)}" for g in FOLDED_GATES)
        for c, fc in folded.items()))

    ideal_model = build_noise_model(b, 0.0, chain)
    z0 = device_zzzz(tqc, params, values, chain, ideal_model)
    for c in FACTORS[1:]:
        d = np.max(np.abs(device_zzzz(folded[c], params, values, chain, ideal_model) - z0))
        assert d < TOL, f"c = {c} without noise: difference {d:.1e}"
    print(f"    without noise, folded = original on {N_EQ} rows (tolerance {TOL:.0e})")


def check_ceiling(b, chain):
    # check_ceiling: [6] lambda at which some readout error of the chain reaches 0.5; the grid
    # maximum must be below it (build_noise_model raises above it)
    rp = readout_probabilities(b, chain)
    worst_q, worst = max(((q, max(p)) for q, p in rp.items()), key=lambda t: t[1])
    ceiling = 0.5 / worst
    assert LAM_MAX_GRID < ceiling, f"lam = {LAM_MAX_GRID} is not below the ceiling {ceiling:.2f}"
    build_noise_model(b, LAM_MAX_GRID, chain)            # must build without raising
    print(f"[6] lambda ceiling 0.5 / {worst:.4f} (qubit {worst_q}) = {ceiling:.2f}; "
          f"lam = {LAM_MAX_GRID:g} below it and its model builds")


def main():
    # main: runs checks 1 to 6 on FakeCairoV2; any failure stops the script
    b = FakeCairoV2()
    chain = check_chain(b)
    check_scaling(b, chain)
    check_ideal_limit(b, chain)
    check_gate_identities()
    check_folding(b, chain)
    check_ceiling(b, chain)
    print("All checks passed.")


if __name__ == "__main__":
    main()
