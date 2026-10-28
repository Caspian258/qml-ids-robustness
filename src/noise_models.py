"""Modelo de ruido escalado por lambda a partir de la instantánea de un backend real.

p := lambda multiplica todas las tasas de error del dispositivo:
  - error de cada compuerta (en el target)                      -> x lambda
  - T1 y T2 de cada qubit                                        -> / lambda
  - lectura: P(1|0) y P(0|1) de cada qubit (de properties())     -> x lambda
lambda = 0 es la simulación ideal; lambda = 1, el dispositivo calibrado.

Compuertas y relajación los arma NoiseModel.from_backend() sobre una copia escalada del backend.
La lectura se añade aparte porque, con un BackendV2, from_backend la hace simétrica.
"""

import copy

from qiskit.providers import QubitProperties
from qiskit_aer.noise import NoiseModel, ReadoutError


def two_qubit_errors(backend):
    # two_qubit_errors: error de 2 qubits por par de qubits vecinos, sin importar la dirección.
    # Si el chip tiene varias compuertas nativas de 2 qubits (Cairo: ecr y cx), toma la menor.
    target = backend.target
    errors = {}
    for name in target.operation_names:
        op = target.operation_from_name(name)
        if isinstance(op, type) or getattr(op, "num_qubits", 0) != 2:   # salta control de flujo y 1 qubit
            continue
        for qargs, props in target[name].items():
            if props is None or props.error is None:
                continue
            pair = tuple(sorted(qargs))
            errors[pair] = min(errors.get(pair, 1.0), props.error)
    return errors


def measure_error(backend, q):
    # measure_error: error de lectura simétrico del qubit q según el target (1.0 si no existe)
    props = backend.target["measure"].get((q,))
    return props.error if props is not None and props.error is not None else 1.0


def linear_chains(edges, n=4):
    # linear_chains: todas las cadenas lineales de n qubits distintos unidos por pares de `edges`.
    # Cada cadena aparece una sola vez (se queda la orientación con primer qubit < último).
    neighbors = {}
    for a, b in edges:
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    chains = []

    def grow(path):
        # grow: alarga la cadena un vecino a la vez hasta tener n qubits
        if len(path) == n:
            chains.append(tuple(path))
            return
        for q in sorted(neighbors[path[-1]]):
            if q not in path:
                grow(path + [q])

    for q in sorted(neighbors):
        grow([q])
    return [c for c in chains if c[0] < c[-1]]


def select_chain(backend, n=4, broken=0.5):
    # select_chain: regla de la decisión 4b. La cadena lineal de n qubits con menor suma de los
    # errores de sus n-1 conexiones de 2 qubits y de sus n errores de lectura (target), excluyendo
    # cadenas con alguna conexión rota (error >= broken). Empates: orden de la tupla.
    edges = two_qubit_errors(backend)
    scored = []
    for chain in linear_chains(edges, n):
        e2 = [edges[tuple(sorted(chain[i:i + 2]))] for i in range(n - 1)]
        if max(e2) >= broken:
            continue
        score = sum(e2) + sum(measure_error(backend, q) for q in chain)
        scored.append((score, chain))
    if not scored:
        raise ValueError(f"{backend.name}: no hay cadenas de {n} qubits sin conexiones rotas")
    return min(scored)[1]


def readout_probabilities(backend, qubits):
    # readout_probabilities: {q: (P(1|0), P(0|1))} para cada qubit, leídos de properties().
    # P(1|0) = leer 1 cuando estaba en 0; P(0|1) = leer 0 cuando estaba en 1.
    props = backend.properties()
    return {q: (props.qubit_property(q, "prob_meas1_prep0")[0],
                props.qubit_property(q, "prob_meas0_prep1")[0]) for q in qubits}


def scaled_backend(backend, lam):
    # scaled_backend: copia del backend con errores de compuerta x lam y T1, T2 / lam.
    # Copia el backend entero, no solo el target, porque from_backend lee T1/T2 de
    # backend.target.qubit_properties. Las duraciones de las compuertas no cambian.
    if lam <= 0:
        raise ValueError("lam debe ser > 0; para lam = 0 usar build_noise_model, que devuelve un modelo vacío")
    new = copy.deepcopy(backend)
    target = new.target
    for name in target.operation_names:
        for qargs, props in target[name].items():
            if props is None or props.error is None:
                continue
            props.error = props.error * lam                    # error de compuerta (y de medición, que aquí no se usa)
    # target.qubit_properties devuelve copias: modificarlas no cambia el target. Se construye una
    # lista nueva con T1/lam y T2/lam (más lambda = relajación más rápida) y se asigna completa.
    old_qps = target.qubit_properties or []
    new_qps = [None if qp is None else
               QubitProperties(t1=None if qp.t1 is None else qp.t1 / lam,
                               t2=None if qp.t2 is None else qp.t2 / lam,
                               frequency=qp.frequency)
               for qp in old_qps]
    target.qubit_properties = new_qps
    # comprobación inmediata: si la asignación no surtió efecto, detenerse en vez de seguir en silencio
    for old, now in zip(old_qps, target.qubit_properties):
        if old is not None and old.t1 is not None:
            if abs(now.t1 - old.t1 / lam) > 1e-12 * old.t1 / lam:
                raise RuntimeError("no se pudieron escalar T1/T2 en el target")
            break
    return new


def build_noise_model(backend, lam, qubits):
    # build_noise_model: modelo de ruido completo para el factor lam.
    #   lam = 0 -> NoiseModel vacío (simulación ideal).
    #   lam > 0 -> compuertas y relajación de from_backend sobre la copia escalada, sin lectura,
    #              más lectura asimétrica (P(1|0), P(0|1)) x lam en los qubits indicados.
    if lam == 0:
        return NoiseModel()
    model = NoiseModel.from_backend(scaled_backend(backend, lam), readout_error=False)
    for q, (p10, p01) in readout_probabilities(backend, qubits).items():
        p10, p01 = p10 * lam, p01 * lam
        if max(p10, p01) > 0.5:
            raise ValueError(f"lam = {lam}: error de lectura > 0.5 en el qubit {q}")
        # filas = estado preparado (0, 1); columnas = resultado leído (0, 1)
        model.add_readout_error(ReadoutError([[1 - p10, p10], [p01, 1 - p01]]), [q])
    return model