"""Stage 3: run the quantum circuits on a fake IBM device (FakeFez) with noise.

Steps:
  1. Build the three circuits: Grover, GM-QAOA and standard QAOA.
  2. Fit each one to FakeFez (transpile): only its gates cz, rz, sx, x.
  3. Run it with more and more noise: p = 0 (perfect) ... p = 1 (random),
     and once with FakeFez's own measured noise.
  4. For each run, compute P(valid), P(optimal), approximation ratio and the
     distance from the perfect result.

Run from the project folder:  python -m src.quantum.noise
(add 3 to run 3 provinces: much slower)
"""
import json
import sys
from pathlib import Path

from qiskit import ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_ibm_runtime.fake_provider import FakeFez

from src.quantum import grover, qaoa

LEVELS = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.5, 1)  # error chance p per gate
SHOTS = 4000  # runs per circuit and noise level
SEED = 7  # fixed, so every run gives the same numbers
LAYERS = 2  # QAOA rounds (p), as in the web app
DEVICE = FakeFez()  # IBM Heron, 156 qubits
OUT_DIR = Path(__file__).resolve().parent.parent.parent / ".cache" / "noise"


# ---- 1. noise models ----------------------------------------------------------

def depolarizing_model(p):
    """Error chance p on every sx, x and cz gate. rz has no error (it is done in
    software on IBM hardware). None means no noise."""
    if p == 0:
        return None
    model = NoiseModel(basis_gates=["cz", "rz", "sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 1), ["sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cz"])
    return model


def device_model():
    """FakeFez's own measured noise: gate errors, T1/T2 and readout errors."""
    return NoiseModel.from_backend(DEVICE)


# ---- 2. fit a circuit to the device ---------------------------------------------

def compile_for_device(circuit):
    """Return the circuit in FakeFez's gates, measured in the right order.

    After transpiling, logical qubit i sits on some physical qubit of the 156.
    Measuring it into classical bit i keeps the route encoding of grover.py.
    """
    compiled = transpile(circuit, DEVICE, optimization_level=1, seed_transpiler=SEED)
    where = compiled.layout.final_index_layout()  # logical i -> physical where[i]
    result = ClassicalRegister(circuit.num_qubits, "result")
    compiled.add_register(result)
    for logical, physical in enumerate(where):
        compiled.measure(physical, result[logical])
    return compiled


def size(compiled):
    """Return (two-qubit gates, depth) of a compiled circuit."""
    two_qubit = sum(1 for step in compiled.data if step.operation.name == "cz")
    return two_qubit, compiled.depth()


def active_qubits(compiled):
    """How many physical qubits the gates use. Barriers and measurements are not
    counted, because they touch every qubit."""
    used = set()
    for step in compiled.data:
        if step.operation.name in ("cz", "rz", "sx", "x"):
            used.update(compiled.find_bit(q).index for q in step.qubits)
    return len(used)


# ---- 3. run -------------------------------------------------------------------

def run(compiled, model, shots=SHOTS):
    """Return {bitstring: probability} from shots.

    Few qubits: the density-matrix method computes the noisy state once and then
    samples the shots, which is much faster. Many qubits: it would not fit in
    memory, so each shot is simulated on its own.
    """
    method = "density_matrix" if active_qubits(compiled) <= 12 else "statevector"
    simulator = AerSimulator(method=method, noise_model=model, seed_simulator=SEED)
    counts = simulator.run(compiled, shots=shots).result().get_counts()
    return {bits: n / shots for bits, n in counts.items()}


# ---- 4. the numbers --------------------------------------------------------------

def numbers(probabilities, distances, k):
    """Return P(valid), P(optimal) and the approximation ratio."""
    lengths = qaoa.route_lengths(distances, k)  # {order: km}
    shortest = min(lengths.values())
    p_valid = p_optimal = mean_km = 0.0
    for bits, prob in probabilities.items():
        order = grover.decode(bits, k)
        if order is None:  # not a route
            continue
        p_valid += prob
        mean_km += prob * lengths[order]
        if lengths[order] - shortest <= qaoa.TIE_KM:
            p_optimal += prob
    ratio = shortest / (mean_km / p_valid) if p_valid else None
    return {"p_valid": p_valid, "p_optimal": p_optimal, "approximation_ratio": ratio}


def distance_from_ideal(probabilities, ideal):
    """Total variation distance: 0 = same as the perfect result, 1 = nothing alike."""
    bitstrings = set(probabilities) | set(ideal)
    return 0.5 * sum(abs(probabilities.get(b, 0) - ideal.get(b, 0)) for b in bitstrings)


def random_guess(distances, k):
    """The numbers for a random bitstring: where every curve should end at p = 1."""
    everything = 2 ** (k * k)
    uniform = {format(x, f"0{k * k}b"): 1 / everything for x in range(everything)}
    return numbers(uniform, distances, k)


# ---- 5. the sweep -------------------------------------------------------------------

def find_angles(distances, k, skip=(), layers=LAYERS):
    """Return {"GM-QAOA": angles, "Standard QAOA": angles}, the best angles from the
    noiseless run. They are not tuned again under noise."""
    angles = {}
    if "GM-QAOA" not in skip:
        angles["GM-QAOA"] = qaoa.run_gm_qaoa(distances, k, layers)["angles"]
    if "Standard QAOA" not in skip:
        angles["Standard QAOA"] = qaoa.run_standard_qaoa(distances, k, layers)["angles"]
    return angles


def build_circuits(distances, k, angles, layers=LAYERS):
    """Return {name: circuit}, not measured: Grover, plus each QAOA in `angles`."""
    U, _ = grover.grover_valid_routes(k)  # gate by gate, not qaoa.as_one_gate
    circuits = {"Grover": U}
    if "GM-QAOA" in angles:
        circuits["GM-QAOA"] = qaoa.gm_qaoa_circuit(angles["GM-QAOA"], layers, U, distances, k)
    if "Standard QAOA" in angles:
        circuits["Standard QAOA"] = qaoa.standard_qaoa_circuit(
            angles["Standard QAOA"], layers, distances, k)
    return circuits


def prepare(distances, k, angles, layers=LAYERS):
    """Return {name: prepared circuit}: everything that does not depend on the noise,
    done once. A prepared circuit is a dict: compiled, ideal (the perfect result),
    two_qubit_gates, depth."""
    prepared = {}
    for name, circuit in build_circuits(distances, k, angles, layers).items():
        compiled = compile_for_device(circuit)
        two_qubit, depth = size(compiled)
        prepared[name] = {"compiled": compiled,
                          "ideal": Statevector(circuit).probabilities_dict(),
                          "two_qubit_gates": two_qubit, "depth": depth}
    return prepared


def run_level(prepared, distances, k, level):
    """Run every prepared circuit at one noise level: a number p from 0 to 1, or
    "FakeFez" for the device's own noise. Returns one row (a dict) per circuit."""
    model = device_model() if level == "FakeFez" else depolarizing_model(level)
    rows = []
    for name, circuit in prepared.items():
        probabilities = run(circuit["compiled"], model)
        rows.append({"circuit": name, "noise": level, **numbers(probabilities, distances, k),
                     "distance_from_ideal": distance_from_ideal(probabilities, circuit["ideal"]),
                     "two_qubit_gates": circuit["two_qubit_gates"], "depth": circuit["depth"]})
    return rows


def sweep(distances, k, skip=(), levels=LEVELS, layers=LAYERS, angles=None):
    """Run every circuit at every noise level, plus FakeFez's own noise.

    angles: from find_angles; found here if not given. Returns (rows, angles), one
    row (a dict) per circuit and noise level.
    """
    if angles is None:
        angles = find_angles(distances, k, skip, layers)
    prepared = prepare(distances, k, angles, layers)
    for name, circuit in prepared.items():
        print(f"{name}: {circuit['two_qubit_gates']:,} two-qubit gates, "
              f"depth {circuit['depth']:,} on FakeFez", flush=True)
    rows = []
    for level in [*levels, "FakeFez"]:
        for row in run_level(prepared, distances, k, level):
            rows.append(row)
            print(f"  {row['circuit']:<13} noise {level!s:>7}: P(valid) {row['p_valid']:6.1%}  "
                  f"P(optimal) {row['p_optimal']:6.1%}  "
                  f"distance from ideal {row['distance_from_ideal']:.3f}", flush=True)
    return rows, angles


if __name__ == "__main__":
    from src import data

    k = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    chosen = [data.START, "Siem Reap", "Battambang", "Kampot"][: k + 1]  # as in the docs
    table = data.distance_matrix().loc[chosen, chosen]
    guess = random_guess(table, k)
    print(f"k = {k} ({', '.join(chosen[1:])}). Random guessing: "
          f"P(valid) {guess['p_valid']:.1%}, P(optimal) {guess['p_optimal']:.1%}", flush=True)

    rows, angles = sweep(table, k)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"k{k}.json"
    path.write_text(json.dumps({"provinces": chosen, "random_guess": guess, "rows": rows,
                                "angles": angles}, indent=1))
    print(f"Saved {path}")
