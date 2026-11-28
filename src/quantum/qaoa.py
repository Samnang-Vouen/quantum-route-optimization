"""Stage 2: QAOA with the Grover mixer (GM-QAOA), and standard QAOA to compare.

``distances`` is a (k+1) x (k+1) table in km whose first row is the start.
Qubit i*k + t holds x(i, t), as in grover.py. The angles ``params`` are
[gamma_1..gamma_p, beta_1..beta_p].
"""
from itertools import combinations, permutations
from math import pi
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from src.quantum import grover
from src.frames import RouteResult

TIE_KM = 0.01  # routes have differ by at most 0.01km have the same length
MAX_K = 3  # above this, U as one matrix does not fit in memory


# ---- cost -------------------------------------------------------------------

def _matrix(distances, k):
    """Return (names, D) and check the size."""
    D = np.asarray(distances, dtype=float)
    if D.shape != (k + 1, k + 1):
        raise ValueError(f"distances must be {k + 1} x {k + 1}, the start first")
    if isinstance(distances, pd.DataFrame):
        return list(distances.index), D
    return ["Start"] + [f"Province {i + 1}" for i in range(k)], D


def route_lengths(distances, k):
    """Return {order: km} for every round trip."""
    _, D = _matrix(distances, k)
    lengths = {}
    for order in permutations(range(k)):
        stops = [0] + [i + 1 for i in order] + [0]
        lengths[order] = float(sum(D[a, b] for a, b in zip(stops, stops[1:])))
    return lengths


def _scale(distances, k):
    """Return (best km, gap km, worst km).

    The gap is from the best tour to the next one that is really longer, so
    tied tours do not make it zero.
    """
    km = sorted(route_lengths(distances, k).values())
    longer = [v - km[0] for v in km if v - km[0] > TIE_KM]
    return km[0], (longer[0] if longer else 1.0), km[-1]


def cost_terms(distances, k):
    """Return (constant, linear, quadratic) so that

        cost(x) = constant + sum linear[q] x_q + sum quadratic[q, r] x_q x_r

    The best tour costs 0 and the next longer one costs 1. Every row and column
    that does not hold exactly one 1 adds a penalty, which puts every invalid
    bitstring above every valid route.
    """
    _, D = _matrix(distances, k)
    best, gap, worst = _scale(distances, k)
    constant, linear, quadratic = 0.0, {}, {}

    def q(i, t):
        return i * k + t

    def add(a, b, value):
        if a == b:  # x * x = x
            linear[a] = linear.get(a, 0.0) + value
        else:
            key = (min(a, b), max(a, b))
            quadratic[key] = quadratic.get(key, 0.0) + value

    # route length in km
    for i in range(k):
        add(q(i, 0), q(i, 0), D[0, i + 1])
        add(q(i, k - 1), q(i, k - 1), D[i + 1, 0])
        for j in range(k):
            if i != j:
                for t in range(k - 1):
                    add(q(i, t), q(j, t + 1), D[i + 1, j + 1])

    # penalty * (1 - sum of x)^2 for each row and column. A wrong bitstring breaks
    # at least two of them, so it costs at least worst + 2 * gap.
    penalty = worst / 2 + gap
    rows = [[q(i, t) for t in range(k)] for i in range(k)]
    columns = [[q(i, t) for i in range(k)] for t in range(k)]
    for line in rows + columns:
        constant += penalty
        for a in line:
            add(a, a, -penalty)
        for a, b in combinations(line, 2):
            add(a, b, 2 * penalty)

    return ((constant - best) / gap,
            {a: v / gap for a, v in linear.items()},
            {ab: v / gap for ab, v in quadratic.items()})


def outcome_costs(distances, k):
    """Return the scaled cost that the optimiser uses for each measured bitstring.

    Invalid bitstrings all get one cost, 1 above the worst tour. The penalties in
    cost_terms are much larger, and a few leaked bitstrings would then hide the
    differences between tours.
    """
    best, gap, worst = _scale(distances, k)
    costs = np.full(2 ** (k * k), (worst - best) / gap + 1.0)
    for order, km in route_lengths(distances, k).items():
        costs[int(grover.encode_route(order, k), 2)] = (km - best) / gap
    return costs


# ---- circuits ---------------------------------------------------------------

def cost_layer(gamma, distances, k):
    """Return the circuit for the phase exp(-i * gamma * cost) on each bitstring."""
    constant, linear, quadratic = cost_terms(distances, k)
    qc = QuantumCircuit(k * k, name="cost")
    qc.global_phase = -gamma * constant
    for a, v in linear.items():
        qc.p(-gamma * v, a)
    for (a, b), v in quadratic.items():
        qc.cp(-gamma * v, a, b)
    return qc


def grover_mixer(beta, U):
    """Return U^dagger, then the phase exp(-i * beta) on |0...0> only, then U.

    This equals I - (1 - exp(-i*beta)) |psi0><psi0| with |psi0> = U|0...0>. It
    only ever adds a multiple of |psi0>, so it cannot leave the valid routes
    that |psi0> is made of.
    """
    n = U.num_qubits
    qc = QuantumCircuit(n, name="Grover mixer")
    qc.compose(U.inverse(), inplace=True)
    # Phase exp(-i * beta) on |0...0> only, the only place where beta acts. X turns
    # |0...0> into |1...1>, the multi-controlled phase acts on |1...1> alone, and X
    # turns it back (the same trick as the Grover oracle).
    qc.x(range(n))
    qc.mcp(-beta, list(range(n - 1)), n - 1)
    qc.x(range(n))
    qc.compose(U, inplace=True)
    return qc


def gm_qaoa_circuit(params, p, U, distances, k):
    """Return U, then p rounds of cost layer and Grover mixer. Not measured."""
    qc = QuantumCircuit(k * k, name="GM-QAOA")
    qc.compose(U, inplace=True)
    for layer in range(p):
        qc.compose(cost_layer(params[layer], distances, k), inplace=True)
        qc.compose(grover_mixer(params[p + layer], U), inplace=True)
    return qc


def standard_qaoa_circuit(params, p, distances, k):
    """Return |+...+>, then p rounds of cost layer and X mixer. Not measured."""
    n = k * k
    qc = QuantumCircuit(n, name="standard QAOA")
    qc.h(range(n))
    for layer in range(p):
        qc.compose(cost_layer(params[layer], distances, k), inplace=True)
        qc.rx(2 * params[p + layer], range(n))
    return qc


# ---- optimisation -----------------------------------------------------------

def measure(probabilities, distances, k):
    """Return the quality numbers of one probability distribution.

    approximation_ratio = shortest km / mean km of the valid outcomes, so 1 is
    perfect. It ignores invalid outcomes; read it together with p_valid.
    """
    lengths = route_lengths(distances, k)
    best = min(lengths.values())
    prob = {o: float(probabilities[int(grover.encode_route(o, k), 2)]) for o in lengths}
    p_valid = sum(prob.values())
    mean_km = sum(p * lengths[o] for o, p in prob.items()) / p_valid if p_valid else None
    return {
        "p_optimal": sum(p for o, p in prob.items() if lengths[o] - best <= TIE_KM),
        "p_valid": p_valid,
        "approximation_ratio": best / mean_km if mean_km else None,
    }, prob


def _optimise(algorithm, build, distances, k, p, seed):
    """Minimise the expected cost with COBYLA from 10 random starts.

    evaluations = cost evaluations over all starts. The frames are the
    improvements made by the best start. The result also holds "angles", the best
    [gamma_1..gamma_p, beta_1..beta_p], so the same circuit can be rebuilt (for
    example to run it with noise).
    """
    names, _ = _matrix(distances, k)
    began = perf_counter()
    angles = ParameterVector("angle", 2 * p)
    template = build(angles)  # built once, then only the angles change
    costs = outcome_costs(distances, k)
    evaluations = 0

    def run_start(x0):
        improvements = []

        def expected_cost(x):
            nonlocal evaluations
            evaluations += 1
            bound = template.assign_parameters(dict(zip(angles, x)))
            probabilities = Statevector(bound).probabilities()
            value = float(probabilities @ costs)
            if not improvements or value < improvements[-1][0]:
                improvements.append((value, probabilities, [float(a) for a in x]))
            return value

        minimize(expected_cost, x0, method="COBYLA", options={"maxiter": 300})
        return improvements

    rng = np.random.default_rng(seed)
    starts = [run_start(rng.uniform(0, pi, 2 * p)) for _ in range(10)]
    improvements = min(starts, key=lambda found: found[-1][0])

    frames = []
    for step, (value, probabilities, _) in enumerate(improvements, 1):
        numbers, prob = measure(probabilities, distances, k)
        frame = grover._frame(f"QAOA improvement {step}/{len(improvements)} (p={p})", prob, k)
        frames.append({**frame, "stage": "qaoa", "expected_cost": value, **numbers})

    lengths = route_lengths(distances, k)
    answer = max(prob, key=prob.get)  # the most likely valid route at the end
    route = [names[0]] + [names[i + 1] for i in answer] + [names[0]]
    result = RouteResult(algorithm, route, lengths[answer], evaluations,
                         (perf_counter() - began) * 1000, frames).to_dict()
    result["angles"] = improvements[-1][2]  # the angles of the last, best improvement
    return result


def as_one_gate(circuit):
    """Return the same circuit as a single matrix gate. Much faster to repeat."""
    backend = AerSimulator(method="unitary")
    copy = circuit.copy()
    copy.save_unitary()
    matrix = backend.run(transpile(copy, backend, optimization_level=0)).result().get_unitary()
    gate = QuantumCircuit(circuit.num_qubits, name="U")
    gate.append(UnitaryGate(np.asarray(matrix)), range(circuit.num_qubits))
    return gate


def run_gm_qaoa(distances, k, p, seed=7):
    """Run Grover, then QAOA with the Grover mixer. Returns the shared result dict.

    The quality numbers (p_optimal, p_valid, approximation_ratio) are in every
    frame; the last frame is the final answer.
    """
    if k > MAX_K:
        raise ValueError(f"k={k} needs U as a 2^{k * k} x 2^{k * k} matrix; use k <= {MAX_K}")
    circuit, _ = grover.grover_valid_routes(k)
    U = as_one_gate(circuit)  # it is used 2p+1 times per cost evaluation
    return _optimise("gm_qaoa", lambda angles: gm_qaoa_circuit(angles, p, U, distances, k),
                     distances, k, p, seed)


def run_standard_qaoa(distances, k, p, seed=7):
    """Run standard QAOA (uniform start, X mixer) with the same cost and optimiser."""
    if k > MAX_K:
        raise ValueError(f"k={k} is too slow here; use k <= {MAX_K}")
    return _optimise("standard_qaoa",
                     lambda angles: standard_qaoa_circuit(angles, p, distances, k),
                     distances, k, p, seed)


def print_report(result):
    """Print the numbers that describe one QAOA run."""
    last = result["frames"][-1]
    ratio = last["approximation_ratio"]
    print(f"{result['algorithm']}: P(optimal) {last['p_optimal']:.4f}, "
          f"P(valid) {last['p_valid']:.4f}, "
          f"approximation ratio {'none' if ratio is None else f'{ratio:.4f}'}, "
          f"{result['evaluations']} cost evaluations, {result['runtime_ms'] / 1000:.1f} s")
    print(f"  {result['best_cost_km']:.1f} km  " + " -> ".join(result["best_route"]), flush=True)


if __name__ == "__main__":
    from src import data

    chosen = [data.START, "Siem Reap", "Battambang", "Kampot"]
    table = data.distance_matrix().loc[chosen, chosen]
    print_report(run_standard_qaoa(table, 3, 2))
    print_report(run_gm_qaoa(table, 3, 2))
