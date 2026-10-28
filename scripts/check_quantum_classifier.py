"""Numerical checks for src/quantum_classifier.py on random data (no dataset needed)."""
import numpy as np

from src.quantum_classifier import VQC

SEED = 42
H = 1e-6        # step of the central finite differences
TOL_GRAD = 1e-7  # accepted |parameter-shift - finite difference|


def fd_grad(f, v):
    # fd_grad: central finite-difference gradient of the scalar function f at vector v
    g = np.zeros_like(v)
    for j in range(len(v)):
        e = np.zeros_like(v)
        e[j] = H
        g[j] = (f(v + e) - f(v - e)) / (2 * H)
    return g


def main():
    # main: for L = 1, 2, 3 runs four checks and prints the largest error of each
    rng = np.random.default_rng(SEED)
    X = rng.uniform(0, np.pi, size=(300, 4))            # random inputs in the encoding range
    for reps in (1, 2, 3):
        model = VQC(n_qubits=4, reps=reps)
        theta = rng.uniform(-np.pi, np.pi, size=model.n_params)

        # 1. Agreement with Qiskit
        d_qiskit = model.verify_against_qiskit(X, theta)

        # 2. d<O>/dtheta and d<O>/dx against finite differences, on 3 rows
        err_t, err_x = 0.0, 0.0
        for r in range(3):
            xr = X[r:r + 1]
            g_t = model.grad_expval_theta(xr, theta)[0]
            g_x = model.grad_expval_x(xr, theta)[0]
            fd_t = fd_grad(lambda t: model.expval(xr, t)[0], theta)
            fd_x = fd_grad(lambda v: model.expval(v[None, :], theta)[0], xr[0])
            err_t = max(err_t, np.max(np.abs(g_t - fd_t)))
            err_x = max(err_x, np.max(np.abs(g_x - fd_x)))

        # 3. Loss gradient against finite differences (teacher labels, see 4)
        teacher = rng.uniform(-np.pi, np.pi, size=model.n_params)
        y = (model.score(X, teacher) > 0.5).astype(float)  # labels the model can represent
        _, g_loss = model.loss_and_grad(theta, X, y)
        fd_loss = fd_grad(lambda t: model.loss_and_grad(t, X, y)[0], theta)
        err_loss = np.max(np.abs(g_loss - fd_loss))

        # 4. Toy training: the student must reduce the loss on the teacher's labels
        model.fit(X, y, seed=SEED + 1, maxiter=100)
        loss0 = model.loss_and_grad(model.theta0_, X, y)[0]
        acc = np.mean((model.score(X) > 0.5) == y)

        print(f"L={reps}  P={model.n_params:2d}  qiskit={d_qiskit:.1e}  "
              f"dtheta={err_t:.1e}  dx={err_x:.1e}  dloss={err_loss:.1e}")
        print(f"      toy fit: loss {loss0:.3f} -> {model.result_.fun:.3f} in {model.result_.nit} it, "
              f"train acc {acc:.3f}, positives {y.mean():.2f}, msg: {model.result_.message}")
        assert max(err_t, err_x, err_loss) < TOL_GRAD, "gradient check failed"
        assert model.result_.fun < loss0, "training did not reduce the loss"


if __name__ == "__main__":
    main()