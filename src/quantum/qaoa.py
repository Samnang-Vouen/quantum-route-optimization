"""Stage 2: QAOA with the Grover mixer (GM-QAOA).

``distances`` is a (k+1) x (k+1) table in km whose first row is the start.
Qubit i*k + t holds x(i, t), as in grover.py. The angles ``params`` are
[gamma_1..gamma_p, beta_1..beta_p].
"""
from itertools import combinations, permutations
from math import pi
from time import perf_counter

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

from src.quantum import grover
from src.frames import RouteResult

TIE_KM = 0.01  # routes have differ by at most 0.01km have the same length
MAX_K = 4  # above this, one GM-QAOA run takes many minutes (k = 5: 2^25 amplitudes)
MATRIX_MAX_K = 3  # up to here U is simulated as one matrix; k = 4 would need 64 GB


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
    """Return (unit km, bound km), from the distance table alone.

    unit is the longest single leg; costs are in units of it. bound = (k + 1) legs
    of that length, more than any round trip can be. Neither needs the routes, so
    no answer leaks into the cost: QAOA finds the right size of gamma itself (the
    optimiser searches gamma on a log scale).
    """
    _, D = _matrix(distances, k)
    unit = float(D.max()) or 1.0
    return unit, (k + 1) * unit


def cost_terms(distances, k):
    """Return (constant, linear, quadratic) so that

        cost(x) = constant + sum linear[q] x_q + sum quadratic[q, r] x_q x_r

    A valid route costs its length in units of the longest leg. Every row and
    column that does not hold exactly one 1 adds a penalty, which puts every
    invalid bitstring above every valid route.
    """
    _, D = _matrix(distances, k)
    unit, bound = _scale(distances, k)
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
    # at least two of them and the distance terms are never negative, so it costs at
    # least bound + 2 units: more than any round trip.
    penalty = bound / 2 + unit
    for line in grover.lines(k):
        constant += penalty
        for a in line:
            add(a, a, -penalty)
        for a, b in combinations(line, 2):
            add(a, b, 2 * penalty)

    return (constant / unit,
            {a: v / unit for a, v in linear.items()},
            {ab: v / unit for ab, v in quadratic.items()})


def outcome_costs(distances, k):
    """Return the scaled cost of every bitstring, as the optimiser scores a shot.

    Each bitstring is scored on its own, the way a measured shot would be: the cost
    polynomial for a valid route (its length in units), and one fixed cost, 1 above
    the bound, for an invalid bitstring. The penalties in cost_terms are much
    larger, and a few leaked bitstrings would then hide the differences between
    tours. The routes are never listed.
    """
    unit, bound = _scale(distances, k)
    return np.where(grover.valid_mask(k), qubo_values(distances, k), bound / unit + 1.0)


def qubo_values(distances, k):
    """Return the QUBO cost (cost_terms) of every bitstring: the phase the cost layer
    gives it is exp(-i * gamma * value)."""
    constant, linear, quadratic = cost_terms(distances, k)
    n = k * k
    bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    costs = np.full(2 ** n, constant)
    for a, v in linear.items():
        costs += v * bits[:, a]
    for (a, b), v in quadratic.items():
        costs += v * bits[:, a] * bits[:, b]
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


def grover_mixer(beta, U, k):
    """Return U^dagger, then the phase exp(-i * beta) on |0...0> only, then U.

    This equals I - (1 - exp(-i*beta)) |psi0><psi0| with |psi0> = U|0...0>: it only
    ever adds a multiple of |psi0>. |psi0> is Grover's state, which is almost only
    valid routes (99.7% for 3 provinces, 94.5% for 2), so the mixer keeps the state
    almost entirely inside the valid routes; the small invalid part of |psi0> comes
    along. U may include Grover's helper qubits. They are |0> before U and after
    U^dagger, so the phase only needs to look at the k*k route qubits.
    """
    n = k * k
    qc = QuantumCircuit(U.num_qubits, name="Grover mixer")
    qc.compose(U.inverse(), inplace=True)
    # Phase exp(-i * beta) on |0...0> only, the only place where beta acts. X turns
    # |0...0> into |1...1>, the multi-controlled phase acts on |1...1> alone, and X
    # turns it back.
    qc.x(range(n))
    qc.mcp(-beta, list(range(n - 1)), n - 1)
    qc.x(range(n))
    qc.compose(U, inplace=True)
    return qc


def gm_qaoa_circuit(params, p, U, distances, k):
    """Return U, then p rounds of cost layer and Grover mixer. Not measured.

    U is Grover's circuit (route qubits, then helpers) or route_gate(k); the result
    has as many qubits as U, and the route qubits come first.
    """
    qc = QuantumCircuit(U.num_qubits, name="GM-QAOA")
    qc.compose(U, inplace=True)
    for layer in range(p):
        qc.compose(cost_layer(params[layer], distances, k), qubits=range(k * k), inplace=True)
        qc.compose(grover_mixer(params[p + layer], U, k), inplace=True)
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


STARTS = 20  # random starts of the optimiser
TRAIN_SHOTS = 1000  # shots per cost evaluation, as on a real device
GAMMA_RANGE = (0.3, 300)  # gamma starts spread over this range on a log scale


def _optimise(algorithm, probabilities_of, distances, k, p, seed):
    """Minimise the expected cost with COBYLA from STARTS random starts.

    Like on a real device, the optimiser only sees TRAIN_SHOTS measured shots per
    evaluation, not the exact probabilities. Gamma is optimised as log(gamma), with
    starts spread from GAMMA_RANGE[0] to GAMMA_RANGE[1]: the cost unit is the
    longest leg, so the right size of gamma depends on the trip, and the optimiser
    has to find it.

    probabilities_of(angles) returns the exact probability of every route-qubit
    bitstring for [gamma_1..gamma_p, beta_1..beta_p].

    evaluations = cost evaluations over all starts. The frames are the
    improvements made by the best start (their probabilities are exact, for the
    charts). The result also holds "angles", the best [gamma_1..gamma_p,
    beta_1..beta_p], so the same circuit can be rebuilt (for example to run it with
    noise).
    """
    names, _ = _matrix(distances, k)
    began = perf_counter()
    costs = outcome_costs(distances, k)
    shots = np.random.default_rng(seed + 1)
    evaluations = 0

    def real_angles(x):
        return [float(np.exp(u)) for u in x[:p]] + [float(b) for b in x[p:]]

    def run_start(x0):
        improvements = []

        def expected_cost(x):
            nonlocal evaluations
            evaluations += 1
            values = real_angles(x)
            probabilities = probabilities_of(values)
            counts = shots.multinomial(TRAIN_SHOTS, probabilities / probabilities.sum())
            value = float(counts @ costs) / TRAIN_SHOTS  # what the device's shots say
            if not improvements or value < improvements[-1][0]:
                improvements.append((value, probabilities, values))
            return value

        minimize(expected_cost, x0, method="COBYLA", options={"maxiter": 300})
        return improvements

    rng = np.random.default_rng(seed)
    low, high = np.log(GAMMA_RANGE[0]), np.log(GAMMA_RANGE[1])
    improvements = None
    for _ in range(STARTS):
        # Keep only the best start, so the other starts' saved probability vectors can
        # be freed as we go. The strict < keeps the first minimum, like min().
        found = run_start(np.concatenate([rng.uniform(low, high, p), rng.uniform(0, pi, p)]))
        if improvements is None or found[-1][0] < improvements[-1][0]:
            improvements = found

    frames = []
    for step, (value, probabilities, _) in enumerate(improvements, 1):
        numbers, prob = measure(probabilities, distances, k)
        frame = grover._frame(f"Optimiser improvement {step}/{len(improvements)} (p={p})", prob, k)
        frames.append({**frame, "stage": "qaoa", "expected_cost": value, **numbers})

    lengths = route_lengths(distances, k)
    answer = max(prob, key=prob.get)  # the most likely valid route at the end
    route = [names[0]] + [names[i + 1] for i in answer] + [names[0]]
    result = RouteResult(algorithm, route, lengths[answer], evaluations,
                         (perf_counter() - began) * 1000, frames).to_dict()
    result["angles"] = improvements[-1][2]  # the angles of the last, best improvement
    return result


def route_gate(k):
    """Return Grover's circuit as one matrix gate on the k*k route qubits only.

    The same state as the full circuit with its helper qubits (grover.route_unitary
    is checked against it), but much faster to simulate the 2p+1 times that every
    cost evaluation needs. A real device runs the full circuit instead.
    """
    gate = QuantumCircuit(k * k, name="U")
    gate.append(UnitaryGate(grover.route_unitary(k), check_input=False), range(k * k))
    return gate


def state_simulator(distances, k, p):
    """Return probabilities_of(angles) for GM-QAOA, simulated on state vectors.

    For k = 4 the matrix U would need 64 GB, but GM-QAOA never needs U itself:
    - the start is Grover's state |psi0> (grover.grover_state: 2^(k*k) numbers);
    - the cost layer multiplies each amplitude by exp(-i * gamma * QUBO value);
    - the mixer is I - (1 - exp(-i*beta)) |psi0><psi0| (§3.2 of docs/qaoa.md), which
      only needs |psi0> again.
    This gives the same probabilities as the circuit (checked against it for k <= 3).
    The work buffers are reused between calls, and the returned array is new on every
    call, so callers that keep it (the optimiser does) are safe.
    """
    psi0 = grover.grover_state(k)
    phase = qubo_values(distances, k)
    psi = np.empty_like(psi0)  # working state, overwritten on every call
    mixer = np.empty_like(psi0)  # the mixer's additive term

    def probabilities_of(angles):
        np.copyto(psi, psi0)
        for gamma, beta in zip(angles[:p], angles[p:]):
            np.multiply(psi, np.exp(-1j * gamma * phase), out=psi)  # cost layer
            scale = (np.exp(-1j * beta) - 1) * np.vdot(psi0, psi)
            np.multiply(psi0, scale, out=mixer)
            np.add(psi, mixer, out=psi)  # mixer
        probabilities = np.empty(psi0.size)
        np.abs(psi, out=probabilities)
        return np.square(probabilities, out=probabilities)

    return probabilities_of


def circuit_simulator(distances, k, p):
    """Return probabilities_of(angles) for GM-QAOA, simulated as a circuit with U as one
    matrix gate (route_gate). Used up to MATRIX_MAX_K."""
    angles = ParameterVector("angle", 2 * p)
    template = gm_qaoa_circuit(angles, p, route_gate(k), distances, k)  # built once

    def probabilities_of(values):
        bound = template.assign_parameters(dict(zip(angles, values)))
        return Statevector(bound).probabilities(range(k * k))

    return probabilities_of


def gm_qaoa_probabilities(angles, p, distances, k):
    """Return GM-QAOA's exact probability of every route-qubit bitstring."""
    simulate = (circuit_simulator if k <= MATRIX_MAX_K else state_simulator)(distances, k, p)
    return simulate(angles)


def run_gm_qaoa(distances, k, p, seed=7):
    """Run Grover, then QAOA with the Grover mixer. Returns the shared result dict.

    The quality numbers (p_optimal, p_valid, approximation_ratio) are in every
    frame; the last frame is the final answer. Up to k = 3 it simulates the circuit
    with U as one matrix; for k = 4 it uses state vectors (state_simulator).
    """
    if k > MAX_K:
        raise ValueError(f"k={k} would take too long to simulate; use k <= {MAX_K}")
    simulate = (circuit_simulator if k <= MATRIX_MAX_K else state_simulator)(distances, k, p)
    return _optimise("gm_qaoa", simulate, distances, k, p, seed)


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
    print_report(run_gm_qaoa(table, 3, 2))
