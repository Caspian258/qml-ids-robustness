"""Compare three exact simulators of the 4-qubit VQC: agreement and speed."""
import time

import numpy as np
from qiskit.circuit import Parameter
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit_aer.primitives import EstimatorV2 as AerEstimator

from scripts.time_vqc_circuit import (ITER_GUESSES, N_QUBITS, N_ROWS, N_SEEDS, SEED,
                                      bind_matrix, build_circuit)

N_CHECK = 100     # rows per block used to check agreement with the reference simulator
TOL = 1e-10       # maximum accepted absolute difference in <Z⊗Z⊗Z⊗Z>


class NumpyVQC:
    # NumpyVQC: exact statevector simulator for circuits made only of RY and CX gates,
    # vectorised over rows (one row = one parameter binding). It reads the gate list
    # from the Qiskit circuit, so it simulates the same circuit, gate by gate.

    def __init__(self, qc):
        # __init__: stores the gates as (name, qubit indices, column of the angle in `values`)
        self.n = qc.num_qubits
        order = list(qc.parameters)                       # same column order as bind_matrix
        self.ops = []
        for inst in qc.data:
            name = inst.operation.name
            qubits = [qc.find_bit(q).index for q in inst.qubits]
            if name == "ry":
                angle = inst.operation.params[0]
                if not isinstance(angle, Parameter):
                    raise ValueError("each RY angle must be a single parameter")
                self.ops.append(("ry", qubits, order.index(angle)))
            elif name == "cx":
                self.ops.append(("cx", qubits, None))
            else:
                raise ValueError(f"unsupported gate: {name}")
        # parity: eigenvalue of Z⊗...⊗Z for each basis index (+1 even number of 1s, -1 odd)
        self.parity = np.array([(-1) ** bin(b).count("1") for b in range(2 ** self.n)])

    def _axis(self, q):
        # _axis: tensor axis of qubit q; axis 1 holds the highest qubit (Qiskit little-endian)
        return 1 + (self.n - 1 - q)

    def _ry(self, psi, q, theta):
        # _ry: applies RY(theta_r) to qubit q in every row r; theta has shape (rows,)
        ax = self._axis(q)
        a0, a1 = np.take(psi, 0, axis=ax), np.take(psi, 1, axis=ax)
        shape = (-1,) + (1,) * (self.n - 1)               # broadcast one angle per row
        c, s = np.cos(theta / 2).reshape(shape), np.sin(theta / 2).reshape(shape)
        return np.stack([c * a0 - s * a1, s * a0 + c * a1], axis=ax)

    def _cx(self, psi, ctrl, tgt):
        # _cx: flips qubit tgt in the part of the state where qubit ctrl is 1
        psi = psi.copy()
        idx = [slice(None)] * (self.n + 1)
        idx[self._axis(ctrl)] = 1                         # select control = 1
        tax = self._axis(tgt) - (self._axis(tgt) > self._axis(ctrl))  # axis shift after slicing
        sub = psi[tuple(idx)]
        psi[tuple(idx)] = np.flip(sub, axis=tax).copy()   # copy avoids overlapping memory
        return psi

    def expval(self, values):
        # expval: exact <Z⊗...⊗Z> for every row of values (rows, n_params)
        rows = values.shape[0]
        psi = np.zeros((rows,) + (2,) * self.n)
        psi[(slice(None),) + (0,) * self.n] = 1.0         # every row starts in |0...0>
        for name, qubits, col in self.ops:
            if name == "ry":
                psi = self._ry(psi, qubits[0], values[:, col])
            else:
                psi = self._cx(psi, qubits[0], qubits[1])
        return (psi.reshape(rows, -1) ** 2) @ self.parity  # amplitudes are real (RY and CX only)


def timed(fn, values):
    # timed: runs fn(values) and returns (result, wall-clock seconds)
    t0 = time.perf_counter()
    out = fn(values)
    return out, time.perf_counter() - t0


def main():
    # main: for each L, checks that NumPy and Aer agree with StatevectorEstimator,
    # then times one forward pass and one parameter-shift gradient with NumPy and Aer.
    rng = np.random.default_rng(SEED)
    X = rng.uniform(0, np.pi, size=(N_ROWS, N_QUBITS))    # fake inputs; only timing matters
    obs = SparsePauliOp("Z" * N_QUBITS)
    ref_est, aer_est = StatevectorEstimator(), AerEstimator()

    for reps in (1, 2, 3):
        qc, xp, tp = build_circuit(reps)
        P = len(tp)
        theta = rng.uniform(-np.pi, np.pi, size=P)
        fwd = bind_matrix(qc, xp, tp, X, theta)
        shifts = np.vstack([theta + s * np.pi / 2 * np.eye(P)[j]
                            for j in range(P) for s in (+1, -1)])
        grad_vals = bind_matrix(qc, xp, tp, np.tile(X, (2 * P, 1)),
                                np.repeat(shifts, N_ROWS, axis=0))

        sim = NumpyVQC(qc)
        aer = lambda v: aer_est.run([(qc, obs, v)]).result()[0].data.evs   # Aer exact expectation
        ref = lambda v: ref_est.run([(qc, obs, v)]).result()[0].data.evs   # reference (slow)

        # Agreement: 100 forward rows + 100 rows spread over all shifted weight vectors
        check = np.vstack([fwd[:N_CHECK], grad_vals[:: len(grad_vals) // N_CHECK][:N_CHECK]])
        r = ref(check)
        d_np, d_aer = np.max(np.abs(sim.expval(check) - r)), np.max(np.abs(aer(check) - r))
        assert d_np <= TOL, f"NumPy differs from reference: {d_np:.2e}"
        print(f"L={reps}  P={P:2d}  max|diff| vs reference: numpy={d_np:.1e}  aer={d_aer:.1e}")

        aer(fwd[:10])                                     # warm-up call for Aer
        for label, fn in (("numpy", sim.expval), ("aer", aer)):
            _, t_f = timed(fn, fwd)
            _, t_g = timed(fn, grad_vals)
            hours = (t_f + t_g) * max(ITER_GUESSES) * N_SEEDS / 3600
            print(f"      {label:5s} forward={t_f:7.3f}s  gradient={t_g:7.3f}s  "
                  f"-> {max(ITER_GUESSES)} it x {N_SEEDS} seeds = {hours:6.3f} h")


if __name__ == "__main__":
    main()