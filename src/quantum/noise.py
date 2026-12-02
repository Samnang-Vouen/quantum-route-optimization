"""Stage 3: the quantum circuits on noisy hardware.

Every circuit is compiled once for the IBM FakeFez chip (156 qubits, native gates cz,
rz, sx, x) and then run on these devices:

  ideal          no errors; the exact probabilities (Statevector), no shots
  depolarizing p after every sx, x and cz gate the qubits it touched become random
                 with probability p. rz stays noiseless: on IBM hardware it is a frame
                 change, not a pulse. p = 1 makes every gate fully random.
  FakeFez        the chip's own noise model: measured gate errors, T1/T2 relaxation and
                 readout errors
  FakeFez / 10,  the same chip with every gate and readout error divided by 10 or 100
  FakeFez / 100  and T1/T2 10 or 100 times longer: a better chip of the future

Three methods, and every device's result says which one it used:

  simulated     small circuits (at most SIMULATE_MAX_QUBITS qubits, k = 2): the
                compiled circuit runs in Aer (density matrix) with the noise model,
                SHOTS times, and the route qubits are counted.
  trajectories  larger circuits (k = 3, 15 qubits: a density matrix would need 16 GB):
                Aer runs the circuit TRAJECTORIES times as a statevector, and on each
                run every gate fails at random, as on the device. Each run gives the
                probability of every bitstring; their average is the noisy result. Used
                while about TRAJECTORY_MAX_ERRORS gate errors or fewer are expected per
                run; with more, the output is random anyway and it is estimated.
  estimated     a run survives only if no gate fails and no qubit is misread, with
                probability f, and otherwise gives a random bitstring:
                    probability(x) = f * ideal(x) + (1 - f) / 2^n
                This is the same estimate as in quantum_project.

Run ``python -m src.quantum.noise`` for the sweep of the docs example, or
``python -m src.quantum.noise 3`` for 3 provinces.
"""
import copy
import os
from functools import lru_cache
from math import exp, log1p
from time import perf_counter

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit.providers import QubitProperties
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error

from src.quantum import grover, qaoa

# depolarizing p; p = 0 is "ideal". Today's best chips are near 0.001; the smaller
# values stand for future chips, and are where 3 provinces still show a result.
LEVELS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 0.1, 1.0)
SHOTS = 4000
TRAJECTORIES = 80  # noisy statevector runs per device for the "trajectories" method
SEED = 7  # transpiler and simulator, so every run gives the same numbers
SIMULATE_MAX_TWO_QUBIT = 30_000  # density matrix only up to here
SIMULATE_MAX_QUBITS = 10  # a density matrix of 2^10 x 2^10; 15 qubits would need 16 GB
TRAJECTORY_MAX_QUBITS = 15  # a statevector of 2^15 amplitudes is small
TRAJECTORY_MAX_ERRORS = 12  # expected errors per run; above, f < 1e-5: random output
# With fewer cores (a free cloud server), the trajectories of 3 provinces would take more
# than 20 minutes, so those devices are estimated instead.
TRAJECTORY_MIN_CPUS = 4


def available_cpus():
    """How many CPU cores this process may really use. In a cloud container
    os.cpu_count() reports the whole host; the container's share is in its cgroup."""
    try:  # cgroup v2: "max 100000" or "200000 100000" (quota, period)
        with open("/sys/fs/cgroup/cpu.max") as f:
            quota, period = f.read().split()
        if quota != "max":
            return max(1, int(quota) // int(period))
    except (OSError, ValueError):
        pass
    try:  # cgroup v1
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
            quota = int(f.read())
        with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
            period = int(f.read())
        if quota > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1
CIRCUITS = ("Grover", "GM-QAOA")
IDEAL, FEZ = "ideal", "FakeFez"  # device keys next to the p values
FEZ_SCALE = {FEZ: 1.0, "FakeFez/10": 0.1, "FakeFez/100": 0.01}  # error-rate multiplier
FEZ_DEVICES = tuple(FEZ_SCALE)


# ---- devices ------------------------------------------------------------------

@lru_cache(maxsize=1)
def fake_fez():
    from qiskit_ibm_runtime.fake_provider import FakeFez
    return FakeFez()


def fez_scale(device):
    """The error multiplier of a FakeFez device, or None for any other device."""
    return FEZ_SCALE.get(device) if isinstance(device, str) else None


def depolarizing_model(p):
    """Depolarizing error p on every sx, x and cz gate; rz stays noiseless."""
    model = NoiseModel(basis_gates=["cz", "rz", "sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 1), ["sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cz"])
    return model


@lru_cache(maxsize=1)  # about 190 MB each: one at a time (the sweep runs them in order)
def device_model(scale=1.0):
    """FakeFez's own noise: gate errors, T1/T2 and readout errors. scale < 1 divides
    every error by 1/scale and makes T1 and T2 1/scale times longer."""
    backend = fake_fez()
    if scale != 1.0:
        backend = copy.deepcopy(backend)
        target = backend.target
        for name in target.operation_names:
            for props in target[name].values():
                if props is not None and props.error is not None:
                    props.error *= scale
        target.qubit_properties = [
            q if q is None else QubitProperties(
                t1=q.t1 and q.t1 / scale, t2=q.t2 and q.t2 / scale, frequency=q.frequency)
            for q in target.qubit_properties]
    return NoiseModel.from_backend(backend)


def model_for(device):
    scale = fez_scale(device)
    return device_model(scale) if scale is not None else depolarizing_model(device)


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
    if fez_scale(device) is not None:
        return f"FakeFez, errors ÷ {1 / fez_scale(device):.0f}"
    return f"Depolarizing p = {device:g}"


# ---- compiling ----------------------------------------------------------------

def transpile_for_device(circuit):
    """Transpile for FakeFez. Returns (compiled, where): route qubit i (logical qubit
    i) ends on physical qubit where[i]."""
    compiled = transpile(circuit, fake_fez(), optimization_level=1, seed_transpiler=SEED)
    return compiled, list(compiled.layout.final_index_layout())


def compile_for_device(circuit, n):
    """Transpile for FakeFez and measure route qubit i (logical qubits 0..n-1) into
    classical bit i, so the measured bitstrings use the same encoding as
    grover.encode_route. Helper qubits are not measured: they end in |0>."""
    compiled, where = transpile_for_device(circuit)
    result = ClassicalRegister(n, "result")
    compiled.add_register(result)
    for logical, physical in enumerate(where[:n]):
        compiled.measure(physical, result[logical])
    return compiled


def trajectory_circuit(circuit, n):
    """The compiled circuit for the trajectories method: instead of measuring, it saves
    the probability of every bitstring of the route qubits (bit i = route qubit i).
    Returns (circuit, where)."""
    compiled, where = transpile_for_device(circuit)
    compiled.save_probabilities(where[:n])
    return compiled, where[:n]


def gate_counts(compiled):
    ops = compiled.count_ops()
    return {"two_qubit": int(ops.get("cz", 0)),
            "one_qubit": int(sum(ops.get(g, 0) for g in ("sx", "x", "rz"))),
            "noisy_one_qubit": int(ops.get("sx", 0) + ops.get("x", 0)),
            "depth": int(compiled.depth())}


def survival(compiled, device, counts=None):
    """Chance that one run has no error at all (used by the estimate, and to choose
    between trajectories and the estimate)."""
    if device == IDEAL:
        return 1.0
    scale = fez_scale(device)
    if scale is None:
        counts = counts or gate_counts(compiled)
        gates = counts["two_qubit"] + counts["noisy_one_qubit"]
        return 0.0 if device >= 1 else exp(gates * log1p(-device))
    return exp(log_survival(compiled, scale))


def log_survival(compiled, scale=1.0):
    """log of FakeFez's chance that every gate (and readout) of a compiled circuit
    works: the sum of log(1 - error) over its gates, from the chip's own error rates
    (times scale)."""
    target, total = fake_fez().target, 0.0
    for step in compiled.data:
        name = step.operation.name
        if name in ("barrier", "rz", "delay"):
            continue
        qargs = tuple(compiled.find_bit(q).index for q in step.qubits)
        props = target[name].get(qargs) if name in target else None
        error = getattr(props, "error", None) or 0.0
        total += log1p(-min(scale * error, 0.999999))
    return total


# ---- running ------------------------------------------------------------------

def simulate(compiled, device, n):
    """Return the probability of every bitstring (length 2^n), counted from SHOTS shots."""
    simulator = AerSimulator(method="density_matrix", noise_model=model_for(device),
                             seed_simulator=SEED)
    counts = simulator.run(compiled, shots=SHOTS).result().get_counts()
    probabilities = np.zeros(2 ** n)
    for bits, hits in counts.items():
        probabilities[int(bits.replace(" ", ""), 2)] += hits / SHOTS
    return probabilities


def misread(probabilities, errors):
    """Apply readout errors: route qubit i is read wrong with probability errors[i]."""
    n = len(errors)
    p = np.asarray(probabilities, dtype=float).reshape((2,) * n)
    for i, e in enumerate(errors):
        axis = n - 1 - i  # bit i of the index is axis n-1-i of the reshaped array
        p = (1 - e) * p + e * np.flip(p, axis=axis)
    return p.reshape(-1)


def simulate_trajectories(circuit, where, device):
    """Return the probability of every bitstring of the route qubits: the average over
    TRAJECTORIES noisy statevector runs, each with its own random gate errors."""
    simulator = AerSimulator(method="statevector", noise_model=model_for(device),
                             seed_simulator=SEED)
    data = simulator.run(circuit, shots=TRAJECTORIES).result().data()
    probabilities = np.asarray(data["probabilities"], dtype=float)
    scale = fez_scale(device)
    if scale is not None:  # saving probabilities skips the readout: add it here
        measure = fake_fez().target["measure"]
        probabilities = misread(probabilities, [scale * (measure[(q,)].error or 0.0)
                                                for q in where])
    return probabilities / probabilities.sum()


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
        scale = fez_scale(device)
        if scale is None:
            return survival(None, device, cost)
        return exp(sum(m * log_survival(c, scale) for c, m in compiled))

    return cost, survive


def sweep(distances, k, p, gm_angles, progress=None):
    """Run every circuit on every device. Returns a plain dict (it is pickled):

    {"levels", "baseline", "circuits": {name: {"method", "cost", "seconds",
                                               "devices": {device: numbers}}}}
    Devices are IDEAL, each p in LEVELS, and FEZ_DEVICES. Each device's numbers say
    which "method" made them and the "expected_errors" per run. The circuit's
    "method" is "simulated" (k = 2), "trajectories" (k = 3: the devices with few
    enough errors; the others are estimated) or "estimated" (k = 4: the circuits are
    too large to compile whole, so their gate counts come from compiled parts).
    """
    out = {"levels": list(LEVELS), "shots": SHOTS, "trajectories": TRAJECTORIES,
           "baseline": random_baseline(distances, k),
           "fez_error": fez_two_qubit_error(), "circuits": {}}
    n, total = k * k, grover.total_qubits(k)
    # A whole circuit is compiled only when it will be simulated. Compiling GM-QAOA for
    # 3 provinces (78,000 two-qubit gates) needs about 2.5 GB; just to estimate, the
    # compiled parts (as for 4 provinces) give nearly the same gate counts.
    simulated = (total <= SIMULATE_MAX_QUBITS
                 or (total <= TRAJECTORY_MAX_QUBITS
                     and available_cpus() >= TRAJECTORY_MIN_CPUS))
    whole = total <= FULL_COMPILE_MAX_QUBITS and k <= qaoa.MATRIX_MAX_K and simulated
    pairs = circuits(distances, k, p, gm_angles) if whole else dict.fromkeys(CIRCUITS)
    for name, pair in pairs.items():
        began = perf_counter()
        traj = None
        if whole:
            device_circuit, ideal_circuit = pair
            compiled = compile_for_device(device_circuit, n)
            cost = {**gate_counts(compiled), "qubits": device_circuit.num_qubits,
                    "counted": "whole circuit"}
            ideal = Statevector(ideal_circuit).probabilities()
            if (device_circuit.num_qubits <= SIMULATE_MAX_QUBITS
                    and cost["two_qubit"] <= SIMULATE_MAX_TWO_QUBIT):
                method = "simulated"
            elif (device_circuit.num_qubits <= TRAJECTORY_MAX_QUBITS
                  and available_cpus() >= TRAJECTORY_MIN_CPUS):
                method = "trajectories"
                traj = trajectory_circuit(device_circuit, n)
            else:
                method = "estimated"

            def survive(device, compiled=compiled, cost=cost):
                return survival(compiled, device, cost)
        else:
            method = "estimated"
            cost, survive = _compiled_parts(circuit_parts(name, distances, k, p, gm_angles))
            cost.update(qubits=total, counted="compiled parts")
            ideal = (np.abs(grover.grover_state(k)) ** 2 if name == "Grover" else
                     qaoa.gm_qaoa_probabilities(gm_angles, p, distances, k))
        devices = {IDEAL: {**numbers(ideal, ideal, distances, k), "method": "exact",
                           "survival": 1.0, "expected_errors": 0.0}}
        for device in (*LEVELS, *FEZ_DEVICES):
            if progress:
                progress(f"{name}: {device_label(device)}")
            f = survive(device)
            errors = float("inf") if f <= 0 else -np.log(f)
            if method == "simulated":
                how, probabilities = "simulated", simulate(compiled, device, n)
            elif method == "trajectories" and errors <= TRAJECTORY_MAX_ERRORS:
                how, probabilities = "trajectories", simulate_trajectories(*traj, device)
            else:
                how, probabilities = "estimated", f * ideal + (1 - f) / 2 ** n
            devices[device] = {**numbers(probabilities, ideal, distances, k), "survival": f,
                               "method": how, "expected_errors": errors}
        out["circuits"][name] = {"method": method, "cost": cost, "devices": devices,
                                 "seconds": perf_counter() - began}
    return out


if __name__ == "__main__":
    import sys

    from src import data

    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    chosen = ["Battambang", "Siem Reap", "Kampot", "Kampong Cham"][:k]
    names = [data.START, *chosen]
    table, layers = data.distance_matrix().loc[names, names], 2
    gm = qaoa.run_gm_qaoa(table, k, layers)
    result = sweep(table, k, layers, gm["angles"],
                   progress=lambda text: print(" ", text, flush=True))
    print("random guessing:", result["baseline"])
    for name, c in result["circuits"].items():
        print(f"\n{name} ({c['method']}, {c['cost']['two_qubit']:,} two-qubit gates, "
              f"{c['seconds']:.0f} s)")
        for device, v in c["devices"].items():
            print(f"  {device_label(device):26s} P(valid) {v['p_valid']:6.1%}  "
                  f"P(optimal) {v['p_optimal']:6.1%}  top {v['top_km']:.0f} km  "
                  f"errors/run {v['expected_errors']:8.3g}  {v['method']}")
