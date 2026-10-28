"""Variational quantum classifier (VQC) simulated exactly with a vectorised NumPy statevector.

Circuit: RY(x_i) angle encoding on each qubit + real_amplitudes ansatz (linear CX chain).
Score: s = (1 - <Z⊗...⊗Z>) / 2. Training: binary cross-entropy, exact parameter-shift
gradient, L-BFGS-B. The simulator reads the gate list of the Qiskit circuit and is checked
against Qiskit's StatevectorEstimator with verify_against_qiskit().
"""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import real_amplitudes
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

SHIFT = np.pi / 2   # parameter-shift step, exact for gates exp(-i θ P / 2) with P a Pauli
EPS = 1e-12         # clip for the score inside the logarithms of the loss


def build_circuit(n_qubits, reps):
    # build_circuit: returns the VQC circuit, its input parameters x and its trainable parameters theta
    x = ParameterVector("x", n_qubits)
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(x[i], i)                                    # encoding: RY(x_i) on qubit i
    ansatz = real_amplitudes(n_qubits, reps=reps, entanglement="linear")
    qc.compose(ansatz, inplace=True)                      # trainable part: RY layers + CX chain
    return qc, list(x), list(ansatz.parameters)


class StatevectorSim:
    # StatevectorSim: exact statevector simulator for circuits made only of RY and CX gates,
    # vectorised over rows (one row = one full set of parameter values).

    def __init__(self, qc):
        # __init__: reads the gate list; stores (name, qubit indices, column of the angle)
        self.n = qc.num_qubits
        order = list(qc.parameters)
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
        cols = [c for _, _, c in self.ops if c is not None]
        if sorted(cols) != list(range(len(order))):       # the 2-term shift rule needs this
            raise ValueError("every parameter must appear in exactly one RY gate")
        # parity[b]: eigenvalue of Z⊗...⊗Z on basis state b (+1 if even number of 1s, else -1)
        self.parity = np.array([(-1) ** bin(b).count("1") for b in range(2 ** self.n)])

    def _axis(self, q):
        # _axis: tensor axis of qubit q; axis 1 holds the highest qubit (Qiskit little-endian)
        return 1 + (self.n - 1 - q)

    def _ry(self, psi, q, theta):
        # _ry: applies RY(theta_r) to qubit q in every row r; theta has shape (rows,)
        ax = self._axis(q)
        a0, a1 = np.take(psi, 0, axis=ax), np.take(psi, 1, axis=ax)
        shape = (-1,) + (1,) * (self.n - 1)
        c, s = np.cos(theta / 2).reshape(shape), np.sin(theta / 2).reshape(shape)
        return np.stack([c * a0 - s * a1, s * a0 + c * a1], axis=ax)

    def _cx(self, psi, ctrl, tgt):
        # _cx: flips qubit tgt in the part of the state where qubit ctrl is 1
        psi = psi.copy()
        idx = [slice(None)] * (self.n + 1)
        idx[self._axis(ctrl)] = 1
        tax = self._axis(tgt) - (self._axis(tgt) > self._axis(ctrl))
        sub = psi[tuple(idx)]
        psi[tuple(idx)] = np.flip(sub, axis=tax).copy()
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


class VQC:
    # VQC: binary classifier. score(X) is the probability-like output in [0, 1];
    # fit() trains theta with L-BFGS-B on the binary cross-entropy.

    def __init__(self, n_qubits=4, reps=2):
        # __init__: builds the circuit and the simulator; theta_ stays None until fit()
        self.n_qubits, self.reps = n_qubits, reps
        self.circuit, self.x_params, self.theta_params = build_circuit(n_qubits, reps)
        order = list(self.circuit.parameters)
        self._idx_x = [order.index(p) for p in self.x_params]
        self._idx_t = [order.index(p) for p in self.theta_params]
        self._sim = StatevectorSim(self.circuit)
        self.n_params = len(self.theta_params)            # 4 * (reps + 1) for real_amplitudes
        self.theta_ = None

    def _values(self, X, Theta):
        # _values: places inputs X (rows, k) and weights Theta ((P,) or (rows, P)) in Qiskit order
        values = np.empty((X.shape[0], len(self._idx_x) + len(self._idx_t)))
        values[:, self._idx_x] = X
        values[:, self._idx_t] = Theta
        return values

    def expval(self, X, theta):
        # expval: <Z⊗...⊗Z> for each row of X with weights theta
        return self._sim.expval(self._values(X, theta))

    def score(self, X, theta=None):
        # score: s = (1 - <O>) / 2 in [0, 1]; uses the trained theta_ if theta is not given
        theta = self.theta_ if theta is None else theta
        return (1.0 - self.expval(X, theta)) / 2.0

    def grad_expval_theta(self, X, theta):
        # grad_expval_theta: (rows, P) exact d<O>/dtheta_j per row, by parameter-shift
        n, P = X.shape[0], self.n_params
        shifted = np.concatenate([theta + SHIFT * np.eye(P), theta - SHIFT * np.eye(P)])  # (2P, P)
        ev = self.expval(np.tile(X, (2 * P, 1)), np.repeat(shifted, n, axis=0)).reshape(2 * P, n)
        return ((ev[:P] - ev[P:]) / 2.0).T

    def grad_expval_x(self, X, theta):
        # grad_expval_x: (rows, k) exact d<O>/dx_i per row, by parameter-shift on the inputs
        # (each x_i enters one RY gate); this is the input gradient for the Phase 3 attack
        k = X.shape[1]
        E = np.eye(k)
        Xs = np.concatenate([X + SHIFT * E[i] for i in range(k)] +
                            [X - SHIFT * E[i] for i in range(k)])          # (2k * rows, k)
        ev = self.expval(Xs, theta).reshape(2 * k, X.shape[0])
        return ((ev[:k] - ev[k:]) / 2.0).T

    def loss_and_grad(self, theta, X, y):
        # loss_and_grad: binary cross-entropy and its exact gradient w.r.t. theta
        s = np.clip(self.score(X, theta), EPS, 1.0 - EPS)
        loss = -np.mean(y * np.log(s) + (1 - y) * np.log(1 - s))
        dloss_ds = (s - y) / (s * (1 - s)) / len(y)         # (rows,)
        ds_dtheta = -0.5 * self.grad_expval_theta(X, theta)  # (rows, P)
        return loss, dloss_ds @ ds_dtheta

    def fit(self, X, y, seed, maxiter=300):
        # fit: random init in [-pi, pi] from `seed`, then L-BFGS-B with full batch;
        # stores theta_, theta0_, loss_history_ and the scipy result in result_
        rng = np.random.default_rng(seed)
        self.theta0_ = rng.uniform(-np.pi, np.pi, size=self.n_params)
        self.loss_history_ = []

        def record(intermediate_result):
            # record: callback that saves the loss after each L-BFGS-B iteration
            self.loss_history_.append(float(intermediate_result.fun))

        self.result_ = minimize(self.loss_and_grad, self.theta0_, args=(X, y), jac=True,
                                method="L-BFGS-B", options={"maxiter": maxiter},
                                callback=record)
        self.theta_ = self.result_.x
        return self

    def verify_against_qiskit(self, X, theta, n_rows=50, tol=1e-10):
        # verify_against_qiskit: max |difference| between this simulator and
        # StatevectorEstimator on the first n_rows; raises if it exceeds tol
        values = self._values(X[:n_rows], theta)
        obs = SparsePauliOp("Z" * self.n_qubits)
        ref = StatevectorEstimator().run([(self.circuit, obs, values)]).result()[0].data.evs
        diff = float(np.max(np.abs(self._sim.expval(values) - ref)))
        if diff > tol:
            raise RuntimeError(f"simulator differs from Qiskit by {diff:.2e}")
        return diff