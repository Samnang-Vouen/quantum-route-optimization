"""Stage 1: Grover search for valid routes.

Encoding: x(i, t) = 1 if province i is at position t, held by qubit i*k + t.
Bitstrings are written the way Qiskit prints them, with qubit 0 on the right, so
int(bitstring, 2) is the index in a Statevector.
An order such as (2, 0, 1) lists the province at each position; Phnom Penh is
not included.

Run ``python -m src.quantum.grover`` to print the circuit cost.
"""
from itertools import permutations
from math import factorial, floor, pi, sqrt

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


def validity_oracle(k):
    """Return a circuit that flips the sign of every valid route and nothing else.

    It uses one multi-controlled Z per valid route, so k! of them. It does not
    depend on distances.
    """
    n = k * k
    qc = QuantumCircuit(n, name="validity oracle")
    for order in permutations(range(k)):
        bits = encode_route(order, k)[::-1]
        zeros = [q for q in range(n) if bits[q] == "0"]
        if zeros:
            qc.x(zeros)  # this route becomes |11...1>
        qc.mcp(pi, list(range(n - 1)), n - 1)  # multi-controlled Z: flips only |11...1>
        if zeros:
            qc.x(zeros)  # undo
    return qc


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


def grover_valid_routes(k):
    """Return (circuit, frames).

    The circuit starts from |00...0>, includes the first layer of H gates and is
    not measured, so QAOA can use it as U. The probabilities in the frames are
    exact.
    """
    n, iterations = k * k, grover_iterations(k)
    one_iteration = validity_oracle(k).compose(diffuser(n))
    orders = list(permutations(range(k)))
    valid_states = [int(encode_route(order, k), 2) for order in orders]

    circuit = QuantumCircuit(n, name="grover")
    circuit.h(range(n))
    simulated = circuit.copy()  # the same circuit, plus a snapshot per iteration
    simulated.save_amplitudes_squared(valid_states, label="0")
    for it in range(1, iterations + 1):
        circuit.compose(one_iteration, inplace=True)
        simulated.compose(one_iteration, inplace=True)
        simulated.save_amplitudes_squared(valid_states, label=str(it))

    backend = AerSimulator(method="statevector")
    saved = backend.run(transpile(simulated, backend, optimization_level=0)).result().data()
    labels = [f"Start: all 2^{n} bitstrings equal"]
    labels += [f"Grover iteration {it}/{iterations}" for it in range(1, iterations + 1)]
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
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane

    print_cost(3)
    print_cost(3, FakeBrisbane())
