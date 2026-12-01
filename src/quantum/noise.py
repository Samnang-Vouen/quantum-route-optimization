"""Stage 3: the quantum circuits on noisy hardware.

Every circuit is compiled once for the IBM FakeFez chip (156 qubits, native gates cz,
rz, sx, x) and then run on these devices:

  ideal          no errors; the exact probabilities (Statevector), no shots
  depolarizing p after every sx, x and cz gate the qubits it touched become random
                 with probability p. rz stays noiseless: on IBM hardware it is a frame
                 change, not a pulse. p = 1 makes every gate fully random.
  FakeFez        the chip's own noise model: measured gate errors, T1/T2 relaxation and
                 readout errors

Two methods, and every result says which one it used:

  simulated  the compiled circuit runs in Aer (density matrix) with the noise model,
             SHOTS times, and the route qubits are counted.
  estimated  the circuit is too large to simulate with noise here: more than
             SIMULATE_MAX_QUBITS qubits (Grover and GM-QAOA for 3 provinces use 15:
             9 route qubits and 6 helpers) or more than SIMULATE_MAX_TWO_QUBIT
             two-qubit gates. A run then survives only if no gate fails and no qubit
             is misread, with probability f, and otherwise gives a random bitstring:
                 probability(x) = f * ideal(x) + (1 - f) / 2^n
             This is the same estimate as in quantum_project.

Run ``python -m src.quantum.noise`` for the sweep of the docs example.
"""
from functools import lru_cache
from math import exp, log1p
from time import perf_counter

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from src.quantum import grover, qaoa

LEVELS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.5, 1.0)  # depolarizing p; p = 0 is "ideal"
SHOTS = 4000
SEED = 7  # transpiler and simulator, so every run gives the same numbers
SIMULATE_MAX_TWO_QUBIT = 30_000  # larger circuits are estimated (see above)
SIMULATE_MAX_QUBITS = 10  # a density matrix of 2^10 x 2^10; 15 qubits would need 16 GB
CIRCUITS = ("Grover", "GM-QAOA")
IDEAL, FEZ = "ideal", "FakeFez"  # device keys next to the p values


# ---- devices ------------------------------------------------------------------

@lru_cache(maxsize=1)
def fake_fez():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    return FakeFez()


def depolarizing_model(p):
    """Depolarizing error p on every sx, x and cz gate; rz stays noiseless."""
    model = NoiseModel(basis_gates=["cz", "rz", "sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 1), ["sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cz"])
    return model


@lru_cache(maxsize=1)
def device_model():
    """FakeFez's own noise: gate errors, T1/T2 and readout errors."""
    return NoiseModel.from_backend(fake_fez())


def fez_two_qubit_error():
    """FakeFez's median cz error: where its point goes on the noise chart."""
    errors = [props.error for props in fake_fez().target["cz"].values()
              if props is not None and props.error is not None]
    return float(np.median(errors))


def device_label(device):
    if device == IDEAL:
        return "Ideal (no noise)"
    if device == FEZ:
        return "FakeFez (IBM Heron)"
    return f"Depolarizing p = {device:g}"


# ---- compiling ----------------------------------------------------------------

def compile_for_device(circuit, n):
    """Transpile for FakeFez and measure route qubit i (logical qubits 0..n-1) into
    classical bit i, so the measured bitstrings use the same encoding as
    grover.encode_route. Helper qubits are not measured: they end in |0>."""
    compiled = transpile(circuit, fake_fez(), optimization_level=1, seed_transpiler=SEED)
    where = compiled.layout.final_index_layout()  # logical qubit i -> physical qubit where[i]
    result = ClassicalRegister(n, "result")
    compiled.add_register(result)
    for logical, physical in enumerate(where[:n]):
        compiled.measure(physical, result[logical])
    return compiled


def gate_counts(compiled):
    ops = compiled.count_ops()
    return {"two_qubit": int(ops.get("cz", 0)),
            "one_qubit": int(sum(ops.get(g, 0) for g in ("sx", "x", "rz"))),
            "noisy_one_qubit": int(ops.get("sx", 0) + ops.get("x", 0)),
            "depth": int(compiled.depth())}


def survival(compiled, device, counts=None):
    """Chance that one run has no error at all (used only by the estimate)."""
    if device == IDEAL:
        return 1.0
    if device != FEZ:
        counts = counts or gate_counts(compiled)
        gates = counts["two_qubit"] + counts["noisy_one_qubit"]
        return 0.0 if device >= 1 else exp(gates * log1p(-device))
    return exp(log_survival(compiled))


def log_survival(compiled):
    """log of FakeFez's chance that every gate (and readout) of a compiled circuit
    works: the sum of log(1 - error) over its gates, from the chip's own error rates."""
    target, total = fake_fez().target, 0.0
    for step in compiled.data:
        name = step.operation.name
        if name in ("barrier", "rz", "delay"):
            continue
        qargs = tuple(compiled.find_bit(q).index for q in step.qubits)
        props = target[name].get(qargs) if name in target else None
        error = getattr(props, "error", None) or 0.0
        total += log1p(-min(error, 0.999999))
    return total


# ---- running ------------------------------------------------------------------

def simulate(compiled, device, n):
    """Return the probability of every bitstring (length 2^n), counted from SHOTS shots."""
    model = device_model() if device == FEZ else depolarizing_model(device)
    simulator = AerSimulator(method="density_matrix", noise_model=model, seed_simulator=SEED)
    counts = simulator.run(compiled, shots=SHOTS).result().get_counts()
    probabilities = np.zeros(2 ** n)
    for bits, hits in counts.items():
        probabilities[int(bits.replace(" ", ""), 2)] += hits / SHOTS
    return probabilities


def numbers(probabilities, ideal, distances, k):
    """The quality numbers of one distribution, plus each tour's probability."""
    quality, prob = qaoa.measure(probabilities, distances, k)
    lengths = qaoa.route_lengths(distances, k)
    tours = grover.unique_tours(k)
    tour_prob = dict.fromkeys(tours, 0.0)
    for order, p in prob.items():
        tour_prob[min(order, order[::-1])] += p
    top = max(tours, key=tour_prob.get)
    values = list(tour_prob.values())
    return {
        "tied": len(values) > 1 and max(values) - min(values) < 1e-12,  # no most likely tour
        **quality,
        "tour_prob": [tour_prob[t] for t in tours],  # in the order of unique_tours(k)
        "invalid_prob": max(0.0, 1 - quality["p_valid"]),
        "top_tour": tours.index(top),
        "top_km": lengths[top],
        "distance_from_ideal": 0.5 * float(np.abs(probabilities - ideal).sum()),
    }


def random_baseline(distances, k):
    """What guessing a random bitstring gives: where every curve ends at p = 1."""
    lengths = qaoa.route_lengths(distances, k)
    best = min(lengths.values())
    optimal = sum(1 for km in lengths.values() if km - best <= qaoa.TIE_KM)
    return {"p_valid": len(lengths) / 2 ** (k * k), "p_optimal": optimal / 2 ** (k * k)}


# ---- the sweep ----------------------------------------------------------------

FULL_COMPILE_MAX_QUBITS = 15  # larger circuits (k = 4) are compiled part by part


def circuits(distances, k, p, gm_angles):
    """{name: (circuit for the device, circuit for the exact ideal probabilities)}.

    The device needs U gate by gate, helper qubits included. The ideal
    probabilities use U as one matrix on the route qubits (qaoa.route_gate), which
    is much faster and gives the same state. Only for k <= qaoa.MATRIX_MAX_K.
    """
    U = grover.grover_circuit(k)
    U_matrix = qaoa.route_gate(k)
    return {
        "Grover": (U, U_matrix),
        "GM-QAOA": (qaoa.gm_qaoa_circuit(gm_angles, p, U, distances, k),
                    qaoa.gm_qaoa_circuit(gm_angles, p, U_matrix, distances, k)),
    }


def circuit_parts(name, distances, k, p, gm_angles):
    """[(part, how many times it appears)] that together make up one circuit.

    For circuits too large to compile whole (k = 4: Grover has 41 iterations, and
    GM-QAOA contains it 5 times, about 1.3 million two-qubit gates on FakeFez), each
    repeated part is compiled once and counted as often as it appears. U-dagger has
    the same gates as U, so it counts as U.
    """
    n, total, r = k * k, grover.total_qubits(k), grover.grover_iterations(k)
    h_layer = QuantumCircuit(total)
    h_layer.h(range(n))
    iteration = grover.validity_oracle(k).compose(grover.diffuser(n), qubits=range(n))
    measure = QuantumCircuit(total, n)
    measure.measure(range(n), range(n))
    if name == "Grover":
        return [(h_layer, 1), (iteration, r), (measure, 1)]
    cost = QuantumCircuit(total)
    cost.compose(qaoa.cost_layer(gm_angles[0], distances, k), qubits=range(n), inplace=True)
    zero_phase = QuantumCircuit(total)  # the mixer's phase on |0...0>
    zero_phase.x(range(n))
    zero_phase.mcp(-gm_angles[p], list(range(n - 1)), n - 1)
    zero_phase.x(range(n))
    uses = 2 * p + 1  # U at the start, then U-dagger and U in every mixer
    return [(h_layer, uses), (iteration, r * uses), (cost, p), (zero_phase, p),
            (measure, 1)]


def _compiled_parts(parts):
    """Compile each part once. Returns (cost, survival function)."""
    compiled = [(transpile(part, fake_fez(), optimization_level=1, seed_transpiler=SEED), m)
                for part, m in parts]
    cost = {"two_qubit": 0, "one_qubit": 0, "noisy_one_qubit": 0, "depth": 0}
    for c, m in compiled:
        for key, value in gate_counts(c).items():
            cost[key] += m * value

    def survive(device):
        if device == IDEAL:
            return 1.0
        if device != FEZ:
            return survival(None, device, cost)
        return exp(sum(m * log_survival(c) for c, m in compiled))

    return cost, survive


def sweep(distances, k, p, gm_angles, progress=None):
    """Run every circuit on every device. Returns a plain dict (it is pickled):

    {"levels", "baseline", "circuits": {name: {"method", "cost", "seconds",
                                               "devices": {device: numbers}}}}
    Devices are IDEAL, each p in LEVELS, and FEZ. For k = 4 the circuits are too
    large to compile whole: their gate counts come from compiled parts
    (circuit_parts) and the method is always "estimated".
    """
    out = {"levels": list(LEVELS), "shots": SHOTS, "baseline": random_baseline(distances, k),
           "fez_error": fez_two_qubit_error(), "circuits": {}}
    n, total = k * k, grover.total_qubits(k)
    whole = total <= FULL_COMPILE_MAX_QUBITS and k <= qaoa.MATRIX_MAX_K
    pairs = circuits(distances, k, p, gm_angles) if whole else dict.fromkeys(CIRCUITS)
    for name, pair in pairs.items():
        began = perf_counter()
        if whole:
            device_circuit, ideal_circuit = pair
            compiled = compile_for_device(device_circuit, n)
            cost = {**gate_counts(compiled), "qubits": device_circuit.num_qubits,
                    "counted": "whole circuit"}
            ideal = Statevector(ideal_circuit).probabilities()
            small = (device_circuit.num_qubits <= SIMULATE_MAX_QUBITS
                     and cost["two_qubit"] <= SIMULATE_MAX_TWO_QUBIT)

            def survive(device, compiled=compiled, cost=cost):
                return survival(compiled, device, cost)
        else:
            compiled, small = None, False
            cost, survive = _compiled_parts(circuit_parts(name, distances, k, p, gm_angles))
            cost.update(qubits=total, counted="compiled parts")
            ideal = (np.abs(grover.grover_state(k)) ** 2 if name == "Grover" else
                     qaoa.gm_qaoa_probabilities(gm_angles, p, distances, k))
        method = "simulated" if small else "estimated"
        devices = {IDEAL: numbers(ideal, ideal, distances, k)}
        for device in (*LEVELS, FEZ):
            if progress:
                progress(f"{name}: {device_label(device)}")
            if method == "simulated":
                probabilities = simulate(compiled, device, n)
                f = None
            else:
                f = survive(device)
                probabilities = f * ideal + (1 - f) / 2 ** n
            devices[device] = {**numbers(probabilities, ideal, distances, k), "survival": f}
        out["circuits"][name] = {"method": method, "cost": cost, "devices": devices,
                                 "seconds": perf_counter() - began}
    return out


if __name__ == "__main__":
    from src import data

    chosen = ["Battambang", "Siem Reap"]
    names = [data.START, *chosen]
    table, k, layers = data.distance_matrix().loc[names, names], len(chosen), 2
    gm = qaoa.run_gm_qaoa(table, k, layers)
    result = sweep(table, k, layers, gm["angles"],
                   progress=lambda text: print(" ", text, flush=True))
    print("random guessing:", result["baseline"])
    for name, c in result["circuits"].items():
        print(f"\n{name} ({c['method']}, {c['cost']['two_qubit']:,} two-qubit gates, "
              f"{c['seconds']:.0f} s)")
        for device, v in c["devices"].items():
            print(f"  {device_label(device):24s} P(valid) {v['p_valid']:6.1%}  "
                  f"P(optimal) {v['p_optimal']:6.1%}  top {v['top_km']:.0f} km")
