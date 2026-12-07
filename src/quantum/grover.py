"""Stage 1: Grover search for valid routes.

Encoding: x(i, t) = 1 if province i is at position t, held by qubit i*k + t.
Bitstrings are written the way Qiskit prints them, with qubit 0 on the right, so
int(bitstring, 2) is the index in a Statevector.
An order such as (2, 0, 1) lists the province at each position; Phnom Penh is
not included.

The k*k route qubits are followed by 2k helper qubits, one per row and one per
column of the k x k grid. The oracle uses them to check "exactly one 1 in this row /
column" and always returns them to |0>, so measuring the route qubits alone is
enough. The oracle never lists the routes: its size grows like k^3, not like k!.

Run ``python -m src.quantum.grover`` to print the circuit cost.
"""
from functools import lru_cache
from itertools import permutations
from math import factorial, floor, pi, sqrt

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def encode_route(order, k):
    """Return the bitstring of a route, for example (0, 1) with k=2 -> "1001"."""
    if sorted(order) != list(range(k)):
        raise ValueError(f"{order} must contain each of 0..{k - 1} exactly once")
    x = sum(1 << (i * k + t) for t, i in enumerate(order))
    return format(x, f"0{k * k}b")


def decode(bitstring, k):
    """Return the order as a tuple, or None if the bitstring is not a valid route."""
    if len(bitstring) != k * k or set(bitstring) - {"0", "1"}:
        raise ValueError(f"{bitstring!r} must be {k * k} characters of 0 and 1")
    bits = bitstring[::-1]  # now bits[q] belongs to qubit q
    order = []
    for t in range(k):
        here = [i for i in range(k) if bits[i * k + t] == "1"]
        if len(here) != 1:
            return None
        order.append(here[0])
    return tuple(order) if len(set(order)) == k else None


def helper_qubits(k):
    """Helper qubits used by the oracle: one per row and one per column."""
    return 2 * k


def total_qubits(k):
    return k * k + helper_qubits(k)


def lines(k):
    """Return the 2k lines of the grid as qubit lists: the k rows (one province, every
    stop), then the k columns (one stop, every province). A bitstring is a valid route
    exactly when every line holds exactly one 1."""
    rows = [[i * k + t for t in range(k)] for i in range(k)]
    columns = [[i * k + t for i in range(k)] for t in range(k)]
    return rows + columns


def line_check(line, flag, num_qubits):
    """Return a circuit that flips `flag` when exactly one qubit of `line` is 1.

    One multi-controlled X per qubit of the line: "this one is 1 and the others are 0".
    At most one of them can fire, so together they compute "exactly one". The circuit
    is its own inverse, so running it again resets the flag.
    """
    qc = QuantumCircuit(num_qubits, name="exactly one")
    if len(line) == 1:
        qc.cx(line[0], flag)
        return qc
    for j in range(len(line)):
        # ctrl_state is read right to left: its last character belongs to line[0]
        state = "".join("1" if m == j else "0" for m in reversed(range(len(line))))
        qc.mcx(line, flag, ctrl_state=state)
    return qc


def validity_oracle(k):
    """Return a circuit that flips the sign of every valid route and nothing else.

    Check each of the 2k lines into its helper qubit, flip the sign when all 2k
    helpers are 1 (a multi-controlled Z), then run the checks again to reset the
    helpers to |0>. 2k(2k) + 1 gates, each with at most 2k - 1 controls: it never
    lists the k! routes and does not depend on distances.
    """
    n, total = k * k, total_qubits(k)
    qc = QuantumCircuit(total, name="validity oracle")
    checks = [line_check(line, n + h, total) for h, line in enumerate(lines(k))]
    for check in checks:
        qc.compose(check, inplace=True)
    flags = list(range(n, total))
    qc.mcp(pi, flags[:-1], flags[-1])  # multi-controlled Z: only when every line is fine
    for check in reversed(checks):
        qc.compose(check, inplace=True)
    return qc


@lru_cache(maxsize=8)
def valid_mask(k):
    """Return a boolean array over the 2^(k*k) bitstrings: True for valid routes.

    The same rule as the oracle (every row and column holds exactly one 1), for the
    fast matrix simulation; it does not list the routes either. Cached per k: it is
    called many times by the k = 4 path and the noise sweep, and no caller modifies the
    array it returns.
    """
    n = k * k
    x = np.arange(2 ** n)
    bits = ((x[:, None] >> np.arange(n)) & 1).reshape(-1, k, k)  # bits[x, i, t]
    return (bits.sum(axis=2) == 1).all(axis=1) & (bits.sum(axis=1) == 1).all(axis=1)


def route_unitary(k):
    """Return the Grover circuit's action on the k*k route qubits, as a matrix.

    With the helpers starting (and ending) in |0>, the circuit acts on the route
    qubits as (D O)^r H, where O flips the sign of valid routes and D = 2|s><s| - I.
    Simulating this 2^(k*k) matrix is much faster than the circuit with its helpers;
    tests check that both give the same state. It fits in memory up to k = 3 (512 x
    512); for k = 4 it would be 64 GB, so k = 4 uses grover_state instead.
    """
    n, r = k * k, grover_iterations(k)
    size = 2 ** n
    hadamard = np.array([[1.0]])
    for _ in range(n):
        hadamard = np.kron(hadamard, np.array([[1, 1], [1, -1]]) / sqrt(2))
    oracle = np.where(valid_mask(k), -1.0, 1.0)
    s = np.full(size, 1 / sqrt(size))
    U = hadamard.astype(complex)
    for _ in range(r):
        U = oracle[:, None] * U  # O
        U = 2 * np.outer(s, s @ U) - U  # D = 2|s><s| - I
    return U


def diffuser(n):
    """Return the reflection about the average amplitude: 2|s><s| - I."""
    qc = QuantumCircuit(n, name="diffuser", global_phase=pi)  # H X MCZ X H is minus this
    qc.h(range(n))  # |s> becomes |00...0>
    qc.x(range(n))  # ... and then |11...1>
    qc.mcp(pi, list(range(n - 1)), n - 1)
    qc.x(range(n))
    qc.h(range(n))
    return qc


def grover_iterations(k):
    """Return how many iterations to use. More would overshoot."""
    return floor(pi / 4 * sqrt(2 ** (k * k) / factorial(k)))


def unique_tours(k):
    """Return one order per tour. A route and its reverse are the same tour."""
    return [order for order in permutations(range(k)) if order <= order[::-1]]


def _frame(label, probability, k):
    """Return one animation frame. probability maps each valid order to a number."""
    tours = unique_tours(k)
    total = dict.fromkeys(tours, 0.0)
    for order, p in probability.items():
        total[min(order, order[::-1])] += float(p)
    tour_prob = [total[tour] for tour in tours]
    return {
        "stage": "grover",
        "label": label,
        "tour_prob": tour_prob,  # in the order of unique_tours(k)
        "invalid_prob": max(0.0, 1 - sum(tour_prob)),
    }


CIRCUIT_SIMULATION_MAX_QUBITS = 15  # above this (k >= 4), the frames use grover_states


def grover_circuit(k):
    """Return the Grover circuit: k*k route qubits, then the helper qubits.

    It starts from |00...0>, includes the first layer of H gates and is not
    measured, so QAOA can use it as U.
    """
    n = k * k
    one_iteration = validity_oracle(k).compose(diffuser(n), qubits=range(n))
    circuit = QuantumCircuit(total_qubits(k), name="grover")
    circuit.h(range(n))
    for _ in range(grover_iterations(k)):
        circuit.compose(one_iteration, inplace=True)
    return circuit


def grover_states(k):
    """Yield Grover's state on the k*k route qubits after 0, 1, ..., r iterations.

    The same operations as the circuit, applied to a vector of 2^(k*k) amplitudes:
    the oracle flips the sign of the valid routes (valid_mask: the same row/column
    rule, no route list), and the diffuser reflects every amplitude about the mean.
    The helpers are left out because they always return to |0>. A vector of 65,536
    numbers for k = 4, where the circuit with its 8 helpers would need 2^24.
    """
    size = 2 ** (k * k)
    valid = valid_mask(k)
    psi = np.full(size, 1 / sqrt(size), dtype=complex)
    yield psi
    for _ in range(grover_iterations(k)):
        psi = np.where(valid, -psi, psi)  # oracle
        psi = 2 * psi.mean() - psi  # diffuser: 2|s><s| - I, inversion about the mean
        yield psi


def grover_state(k):
    """Return Grover's final state on the route qubits (see grover_states)."""
    *_, psi = grover_states(k)
    return psi


def grover_valid_routes(k):
    """Return (circuit, frames).

    The circuit is grover_circuit(k). The probabilities in the frames are exact.
    Up to 15 qubits (k <= 3) they come from simulating the circuit itself, helpers
    included; for k = 4 (24 qubits) that takes minutes, so they come from
    grover_states, which is checked against the circuit for k <= 3.
    """
    n, iterations = k * k, grover_iterations(k)
    circuit = grover_circuit(k)
    orders = list(permutations(range(k)))
    # The helpers are the high qubits and are back at 0, so a route keeps its index.
    valid_states = [int(encode_route(order, k), 2) for order in orders]
    labels = [f"Start: all 2^{n} bitstrings equal"]
    labels += [f"Grover iteration {it}/{iterations}" for it in range(1, iterations + 1)]

    if circuit.num_qubits > CIRCUIT_SIMULATION_MAX_QUBITS:
        frames = [_frame(label, dict(zip(orders, np.abs(psi[valid_states]) ** 2)), k)
                  for label, psi in zip(labels, grover_states(k))]
        return circuit, frames

    one_iteration = validity_oracle(k).compose(diffuser(n), qubits=range(n))
    simulated = QuantumCircuit(total_qubits(k))  # the same circuit, plus snapshots
    simulated.h(range(n))
    simulated.save_amplitudes_squared(valid_states, label="0")
    for it in range(1, iterations + 1):
        simulated.compose(one_iteration, inplace=True)
        simulated.save_amplitudes_squared(valid_states, label=str(it))

    backend = AerSimulator(method="statevector")
    saved = backend.run(transpile(simulated, backend, optimization_level=0)).result().data()
    frames = [_frame(label, dict(zip(orders, saved[str(it)])), k)
              for it, label in enumerate(labels)]
    return circuit, frames


def circuit_cost(circuit, backend=None):
    """Return the depth and 2-qubit gate count after transpiling.

    Without a backend, any two qubits may interact (gates: cx, rz, sx, x).
    """
    target = {"backend": backend} if backend else {"basis_gates": ["cx", "rz", "sx", "x"]}
    compiled = transpile(circuit, optimization_level=1, seed_transpiler=7, **target)
    two_qubit = sum(1 for step in compiled.data if step.operation.num_qubits == 2)
    return {"depth": compiled.depth(), "two_qubit_gates": two_qubit}


def print_cost(k, backend=None):
    """Print the transpiled cost of the whole Grover circuit for k provinces."""
    circuit, frames = grover_valid_routes(k)
    cost = circuit_cost(circuit, backend)
    print(f"k={k} on {backend.name if backend else 'all-to-all qubits'}: "
          f"{circuit.num_qubits} qubits, {grover_iterations(k)} iterations, "
          f"depth {cost['depth']:,}, 2-qubit gates {cost['two_qubit_gates']:,}, "
          f"P(valid) {1 - frames[-1]['invalid_prob']:.4f}", flush=True)


if __name__ == "__main__":
    from qiskit_ibm_runtime.fake_provider import FakeFez

    print_cost(3)
    print_cost(3, FakeFez())
