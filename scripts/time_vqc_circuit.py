"""Time the forward pass and the parameter-shift gradient of the 4-qubit VQC for L = 1, 2, 3."""
import time

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp

N_QUBITS = 4          # one qubit per selected column (k = 4)
N_ROWS = 2000         # size of the VQC training subsample
SEED = 42
ITER_GUESSES = (100, 300)   # assumed L-BFGS-B iterations for the projection (not measured)
N_SEEDS = 5


def build_circuit(reps):
    # build_circuit: returns the VQC circuit (RY angle encoding + real_amplitudes ansatz),
    # the list of input parameters x and the list of trainable parameters theta.
    x = ParameterVector("x", N_QUBITS)                    # input angles, one per qubit
    qc = QuantumCircuit(N_QUBITS)
    for i in range(N_QUBITS):
        qc.ry(x[i], i)                                    # encoding: RY(x_i) on qubit i
    ansatz = real_amplitudes(N_QUBITS, reps=reps, entanglement="linear")  # RY layers + CX chain
    qc.compose(ansatz, inplace=True)
    return qc, list(x), list(ansatz.parameters)           # theta has 4*(reps+1) parameters


def bind_matrix(qc, x_params, theta_params, X, Theta):
    # bind_matrix: builds the (rows, n_params) value array in the order Qiskit uses
    # (qc.parameters), so inputs and weights land on the right parameters.
    order = list(qc.parameters)
    idx_x = [order.index(p) for p in x_params]
    idx_t = [order.index(p) for p in theta_params]
    values = np.empty((X.shape[0], len(order)))
    values[:, idx_x] = X                                  # one row of inputs per evaluation
    values[:, idx_t] = Theta                              # (P,) is broadcast; (rows, P) is copied
    return values


def timed_run(estimator, qc, obs, values):
    # timed_run: computes <obs> for every row of values in one Estimator call;
    # returns the expectation values and the wall-clock seconds.
    t0 = time.perf_counter()
    evs = estimator.run([(qc, obs, values)]).result()[0].data.evs
    return evs, time.perf_counter() - t0


def main():
    # main: for each L, times one forward pass and one full parameter-shift gradient,
    # then prints the projected training cost.
    rng = np.random.default_rng(SEED)
    X = rng.uniform(0, np.pi, size=(N_ROWS, N_QUBITS))    # fake inputs; only timing matters
    obs = SparsePauliOp("Z" * N_QUBITS)                   # parity observable Z⊗Z⊗Z⊗Z
    estimator = StatevectorEstimator()                    # exact expectation values, no shots

    for reps in (1, 2, 3):
        qc, xp, tp = build_circuit(reps)
        P = len(tp)
        theta = rng.uniform(-np.pi, np.pi, size=P)        # random weights, as at initialisation

        fwd = bind_matrix(qc, xp, tp, X, theta)
        timed_run(estimator, qc, obs, fwd[:10])           # warm-up call, not timed
        evs, t_fwd = timed_run(estimator, qc, obs, fwd)
        assert np.all(np.abs(evs) <= 1 + 1e-9), "expectation value outside [-1, 1]"

        # Shifted weight vectors: theta + pi/2 e_j and theta - pi/2 e_j for every j -> (2P, P)
        shifts = np.vstack([theta + s * np.pi / 2 * np.eye(P)[j]
                            for j in range(P) for s in (+1, -1)])
        X_rep = np.tile(X, (2 * P, 1))                    # all rows, once per shifted vector
        Theta_rep = np.repeat(shifts, N_ROWS, axis=0)     # each shifted vector for all rows
        grad_vals = bind_matrix(qc, xp, tp, X_rep, Theta_rep)
        _, t_grad = timed_run(estimator, qc, obs, grad_vals)

        t_iter = t_fwd + t_grad
        n_evals = N_ROWS * (2 * P + 1)
        print(f"L={reps}  P={P:2d}  CX={qc.count_ops().get('cx', 0)}  "
              f"forward={t_fwd:6.2f}s  gradient={t_grad:7.2f}s  "
              f"per-eval={1e6 * t_iter / n_evals:6.1f}us")
        for it in ITER_GUESSES:
            hours = t_iter * it * N_SEEDS / 3600
            print(f"      projection: {it} iterations x {N_SEEDS} seeds = {hours:5.2f} h")


if __name__ == "__main__":
    main()