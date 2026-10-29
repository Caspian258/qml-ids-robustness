"""Ataques de evasión de la Fase 3: PGD y FGSM L_inf en ángulos, con o sin restricciones (§5.1).

Decisión 2: PGD L_inf en el espacio de ángulos, K = 20, alpha = 2.5 eps / K, inicio en el flujo
original, objetivo: bajar el score s (evasión). Decisión 5: el atacante solo controla parte de las
columnas y solo puede aumentarlas. Cada variante se expresa como una caja [lo, hi] por fila y por
columna, y PGD proyecta con np.clip sobre esa caja. Sin restricciones, la caja y el bucle son los
de scripts/eps_diagnostic.py, así que el resultado es idéntico bit a bit.

Como el escalador (log1p + min-max) es creciente, "aumentar en bytes o segundos" equivale a
"aumentar el ángulo". Para tcprtt el escalador tiene lo = 0, así que ángulo 0 <=> tcprtt = 0.
"""

import numpy as np

ANGLE_MAX = np.pi
K = 20
COLUMNS = ("sbytes", "dbytes", "dmean", "tcprtt")   # orden de los qubits en vqc_input.json

# CONSTRAINTS: variantes de la decisión 5.
#   cols           columnas que el atacante puede modificar
#   increase_only  True = solo puede aumentarlas (padding, retrasar el ACK)
#   needs_positive columnas que solo se modifican si su valor original es > 0
#                  (tcprtt = 0 en flujos sin saludo TCP completo: no hay ACK que retrasar)
# "free" (None) es el ataque sin restricciones: cota superior, no amenaza operativa.
CONSTRAINTS = {
    "free": None,
    "B": {"cols": ("sbytes", "tcprtt"), "increase_only": True, "needs_positive": ("tcprtt",)},
    "A": {"cols": ("sbytes",), "increase_only": True, "needs_positive": ()},
}


def get_constraint(name):
    # get_constraint: devuelve la variante por nombre ("free", "B", "A"); falla si no existe
    if name not in CONSTRAINTS:
        raise ValueError(f"Restricción desconocida: {name}; opciones: {list(CONSTRAINTS)}")
    return CONSTRAINTS[name]


def feasible_box(x0, eps, constraint=None, columns=COLUMNS):
    # feasible_box: límites (lo, hi), de la misma forma que x0, del conjunto factible con presupuesto eps.
    #   constraint None: bola L_inf de radio eps intersecada con [0, pi] (igual que eps_diagnostic.py).
    #   constraint dict: columnas no modificables fijas (lo = hi = x0); modificables entre x0
    #   (o x0 - eps si no es increase_only) y x0 + eps, dentro de [0, pi]; las de needs_positive
    #   quedan fijas en las filas donde x0 == 0.
    x0 = np.asarray(x0, dtype=float)
    if constraint is None:
        return np.maximum(x0 - eps, 0.0), np.minimum(x0 + eps, ANGLE_MAX)
    columns = list(columns)
    lo, hi = x0.copy(), x0.copy()
    for c in constraint["cols"]:
        j = columns.index(c)
        xj = x0[:, j]
        movable = xj > 0 if c in constraint["needs_positive"] else np.ones(len(x0), dtype=bool)
        lo_j = xj if constraint["increase_only"] else np.maximum(xj - eps, 0.0)
        hi_j = np.minimum(xj + eps, ANGLE_MAX)
        lo[:, j] = np.where(movable, lo_j, xj)
        hi[:, j] = np.where(movable, hi_j, xj)
    return lo, hi


def pgd(x0, grad_s, eps, constraint=None, steps=K, columns=COLUMNS):
    # pgd: PGD L_inf que BAJA el score. Cada paso mueve alpha = 2.5 eps / steps en la dirección
    # -sign(ds/dx) y proyecta (np.clip) a la caja de feasible_box. grad_s(X) devuelve ds/dx por fila.
    # Si el gradiente pide bajar una columna que solo puede subir, la proyección la deja en x0.
    x0 = np.asarray(x0, dtype=float)
    if eps == 0:
        return x0.copy()
    lo, hi = feasible_box(x0, eps, constraint, columns)
    alpha = 2.5 * eps / steps
    x = x0.copy()
    for _ in range(steps):
        x = np.clip(x - alpha * np.sign(grad_s(x)), lo, hi)
    return x


def fgsm(x0, grad_s, eps, constraint=None, columns=COLUMNS):
    # fgsm: un solo paso de tamaño eps en la dirección que baja el score, con la misma proyección
    x0 = np.asarray(x0, dtype=float)
    if eps == 0:
        return x0.copy()
    lo, hi = feasible_box(x0, eps, constraint, columns)
    return np.clip(x0 - eps * np.sign(grad_s(x0)), lo, hi)


def make_score_grad(vqc, theta):
    # make_score_grad: funciones s(X) y ds/dX del VQC ideal (simulador NumPy) con pesos theta;
    # s = (1 - <ZZZZ>) / 2, así que ds/dx = -(1/2) d<ZZZZ>/dx
    score = lambda Z: vqc.score(Z, theta)
    grad_s = lambda Z: -0.5 * vqc.grad_expval_x(Z, theta)
    return score, grad_s


def attack(x0, grad_s, eps, constraint="free", method="pgd"):
    # attack: punto de entrada para los scripts; constraint por nombre y method "pgd" o "fgsm"
    c = get_constraint(constraint)
    if method == "pgd":
        return pgd(x0, grad_s, eps, c)
    if method == "fgsm":
        return fgsm(x0, grad_s, eps, c)
    raise ValueError(f"Método desconocido: {method}")


def to_original(angles, scaler):
    # to_original: ángulos -> unidades originales, inverso de log1p + min-max (sin deshacer el recorte):
    # x = expm1(lo + angle (hi - lo) / pi); solo para traducir perturbaciones en el reporte
    lo, hi = np.asarray(scaler["lo"]), np.asarray(scaler["hi"])
    return np.expm1(lo + np.asarray(angles) * (hi - lo) / scaler["angle_max"])
