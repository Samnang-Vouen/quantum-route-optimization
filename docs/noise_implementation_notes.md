# Noise and fake device: implementation notes

A handover note for implementing the last stage: running the quantum circuits on a
**fake IBM device** with **noise**. The decisions below are already agreed; the numbers
were measured on this project's code. Read [grover.md](grover.md), [qaoa.md](qaoa.md)
and [grover_qaoa_connection.md](grover_qaoa_connection.md) first if you have not.

**Status: done.** The result is described in [noise.md](noise.md); this note is kept as
the record of the plan. Where the build differs from the plan:

- **k = 3 GM-QAOA is estimated, not simulated offline.** After the plan was written, the
  Grover oracle was changed to check rows and columns with 2k helper qubits
  ([grover.md §2.1](grover.md#21-the-oracle-mark-the-valid-routes)). Grover and GM-QAOA
  for k = 3 now have 15 qubits, too many for a density matrix, so both are estimated
  (f × ideal + (1 − f) × random, [noise.md §3](noise.md#3-simulated-or-estimated)). With
  f below 10⁻¹⁹ the answer is random guessing either way, and no offline file is needed.
- **The whole sweep runs in the web app's background job** (about 15 seconds), because
  the estimated circuits are instant.
- **Density matrix for every simulated circuit** (section 4 suggested checking it):
  4,000 shots are then cheap samples from one noisy state.
- **The circuit sizes in section 3 are for the old listing oracle.** The current sizes
  are in [noise.md §2](noise.md#2-from-circuit-to-chip): Grover k = 3 has 15,038
  two-qubit gates on FakeFez (was 26,398), GM-QAOA 78,432 (was about 135,000).
- **QAOA's training changed too** (fair cost scale, γ on a log scale, 1,000 shots per
  evaluation; [qaoa.md §4](qaoa.md#4-finding-the-angles)), so the ideal numbers in
  section 5 are now: Grover 94.5% / 99.68%, GM-QAOA 98.6% / 95.0% (k = 2 / k = 3, docs
  order).
- **Standard QAOA was later removed from the project.** The sweep runs Grover and GM-QAOA
  only. Every mention of standard QAOA below belongs to the original plan.

---

## 1. What to build, and the decisions already made

**Goal:** show how the quantum results degrade on realistic hardware, from ideal to
fully random, and compare the three circuits under noise.

| Decision | Value |
|---|---|
| Fake device | **`FakeFez`** (IBM Heron, 156 qubits, native gates `cz`, `rz`, `sx`, `x`) |
| Noise level p | **depolarizing error with probability p on every `sx`, `x` and `cz` gate**. `rz` stays noiseless, because on IBM hardware it is a frame change, not a pulse. p = 0 is ideal; p = 1 makes every gate fully random. |
| Sweep | **p = 0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.5, 1** |
| Realistic reference | one extra point: **FakeFez's own noise model** (`NoiseModel.from_backend(FakeFez())`: measured gate errors, T1/T2 and readout errors) |
| Province counts | **k = 2 and k = 3** |
| Circuits | **Grover alone**, **GM-QAOA**, **standard QAOA** (p = 2 layers) |
| QAOA angles | **fixed**: the best angles from the noiseless run. Do not re-optimise under noise: that would need about 2,000 noisy simulations per level. |
| Where it runs | the web app's background worker for k = 2 and for k = 3 Grover and standard QAOA; **the k = 3 GM-QAOA sweep once, offline**, saved to a file (section 3 explains why) |

---

## 2. What already exists

| File | What is there for you |
|---|---|
| [`src/quantum/grover.py`](../src/quantum/grover.py) | `grover_valid_routes(k)` returns `(circuit, frames)`. The circuit is U: no measurements, starts from `\|0…0⟩`. `circuit_cost(circuit, backend)` and `print_cost(k, backend)` transpile and count gates. **`python -m src.quantum.grover` still uses `FakeBrisbane`; switch it to `FakeFez`.** |
| [`src/quantum/qaoa.py`](../src/quantum/qaoa.py) | **Already changed for you:** `run_gm_qaoa` and `run_standard_qaoa` now return `result["angles"]`, the best `[γ₁..γₚ, β₁..βₚ]`. Rebuild the circuits with `gm_qaoa_circuit(angles, p, U, distances, k)` and `standard_qaoa_circuit(angles, p, distances, k)`. Also useful: `route_lengths`, `TIE_KM`, `MAX_K`. |
| [`src/quantum/noise.py`](../src/quantum/noise.py) | (was an empty placeholder; now holds the stage, see [noise.md](noise.md)) |
| [`src/quantum/figures.py`](../src/quantum/figures.py) | chart and circuit-drawing helpers, with the colour palette. Add the noise charts here. |
| [`web/quantum_job.py`](../web/quantum_job.py) | the background job (Grover then GM-QAOA) that runs in a worker **process**. **It does not save `angles` yet: add `"angles": result["angles"]` to the saved dict.** |
| [`web/app.py`](../web/app.py) | the page. `start_quantum`, `quantum_state` and `wait_for_quantum` run and poll the background job; results are saved in `.cache/quantum/`. |

Versions in `.venv`: qiskit 2.6.2, qiskit-aer 0.18.4, streamlit 1.67.0.

---

## 3. Measured numbers: why the plan looks like this

### Circuit size on FakeFez (`transpile(..., FakeFez(), optimization_level=1, seed_transpiler=7)`)

| Circuit | Two-qubit gates | One-qubit gates | Depth |
|---|---|---|---|
| Grover, k = 2 | 243 | 948 | 872 |
| Grover, k = 3 | **26,398** | 87,103 | 53,325 |
| GM-QAOA, k = 2 | 1,351 | – | – |
| Standard QAOA, k = 2 | 45 | – | – |
| GM-QAOA, k = 3 | ≈ 135,000 (it contains U five times) | – | – |

**What this means for the sweep:** the expected number of errors in one run is roughly
(number of gates) × p. For k = 3 Grover at p = 0.001 that is about **114 errors**, so
the output is already random at the smallest non-zero level. For k = 2 it is about **1**,
so the sweep shows the whole transition from "works" to "random". Both are useful
results; say so in the report.

### Simulation time (noise p = 0.001, `AerSimulator(method="statevector")`, 200 shots)

| Circuit | Time |
|---|---|
| Grover, k = 2 | 0.9 s |
| GM-QAOA, k = 2 | 4.9 s |
| Standard QAOA, k = 2 | 0.2 s |
| Grover, k = 3 | **80.6 s** |
| GM-QAOA, k = 3 | not finished: stopped after several minutes at **6.6 GB of RAM** |

With noise, the statevector method simulates every shot separately, so time grows with
shots × gates. For k = 3, 9 levels × the GM-QAOA circuit would take about an hour or more.
That is why it runs once, offline, and not in the web app.

---

## 4. Design of `noise.py`

Suggested functions. The code snippets were tested with this project's versions.

```python
LEVELS = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.5, 1)
SHOTS = 4000
SEED = 7  # transpiler and simulator, so every run gives the same numbers
```

**Noise models**

```python
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_ibm_runtime.fake_provider import FakeFez

def depolarizing_model(p):
    """Depolarizing error p on every sx, x and cz gate; rz stays noiseless. None for p = 0."""
    if p == 0:
        return None
    model = NoiseModel(basis_gates=["cz", "rz", "sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 1), ["sx", "x"])
    model.add_all_qubit_quantum_error(depolarizing_error(p, 2), ["cz"])
    return model

def device_model():
    """FakeFez's own noise: gate errors, T1/T2 and readout errors."""
    return NoiseModel.from_backend(FakeFez())
```

`depolarizing_error` accepts p = 1 for one and two qubits (tested).

**Fitting a circuit to the device, and measuring in the right order.** After
transpiling, each logical qubit sits on some physical qubit of the 156, and routing may
have moved it. Measure each logical qubit **into the classical bit with its own number**,
so the measured bitstrings use the same encoding as `grover.encode_route` / `decode`:

```python
from qiskit import ClassicalRegister, transpile

def compile_for_device(circuit):
    compiled = transpile(circuit, FakeFez(), optimization_level=1, seed_transpiler=SEED)
    where = compiled.layout.final_index_layout()  # logical qubit i -> physical qubit where[i]
    result = ClassicalRegister(circuit.num_qubits, "result")
    compiled.add_register(result)
    for logical, physical in enumerate(where):
        compiled.measure(physical, result[logical])
    return compiled
```

Tested: run without noise, this gives Grover k = 2 a P(valid) of 0.939 from 4,000 shots
against the exact 0.945, which is within shot noise. **Transpile each circuit once** and
reuse it for every noise level, so only the noise changes.

**Running**

```python
from qiskit_aer import AerSimulator

def run(compiled, model, shots=SHOTS):
    """Return {bitstring: probability}, bitstrings in logical-qubit order."""
    simulator = AerSimulator(method="statevector", noise_model=model, seed_simulator=SEED)
    counts = simulator.run(compiled, shots=shots).result().get_counts()
    return {bits: n / shots for bits, n in counts.items()}
```

Aer leaves out the physical qubits the circuit never uses, so a 9-qubit circuit is not
simulated as 156 qubits. Check whether `method="density_matrix"` is faster for k = 2: it
computes the noisy state once and then samples shots cheaply. It is only practical for
about 12 or fewer qubits (section 7, pitfall 1).

**The three circuits**

```python
U = grover.grover_valid_routes(k)[0]                          # gate by gate
circuits = {
    "Grover": U,
    "GM-QAOA": qaoa.gm_qaoa_circuit(gm_angles, p, U, distances, k),
    "Standard QAOA": qaoa.standard_qaoa_circuit(standard_angles, p, distances, k),
}
```

**Use the gate-by-gate U here, not `qaoa.as_one_gate(U)`.** The 512 × 512 matrix is only
a speed trick for the ideal simulation. A real device needs gates, and the transpiler
would turn a 9-qubit matrix into an enormous circuit.

**Numbers per circuit and noise level**

| Number | How |
|---|---|
| P(valid) | sum of the probabilities of bitstrings where `grover.decode(bits, k)` is not `None` |
| P(optimal) | sum over routes whose length is within `qaoa.TIE_KM` of the shortest (`qaoa.route_lengths`) |
| Approximation ratio | shortest km ÷ average km of the valid outcomes; read it together with P(valid) |
| Distance from ideal | total variation distance ½ Σ \|p(x) − q(x)\|, where q is the exact noiseless distribution (`Statevector(circuit).probabilities()` on the logical circuit) |
| Two-qubit gates, depth | from the compiled circuit: the cost of the circuit on the device |

Also store the **random-guessing baseline**, which is where every curve should end at
p = 1:

| | k = 2 | k = 3 |
|---|---|---|
| P(valid) = k! / 2^(k²) | 2/16 = 12.5% | 6/512 = 1.17% |
| P(optimal) = optimal routes / 2^(k²) | 2/16 = 12.5% (both routes are one tour) | 2/512 = 0.39% |

**Entry point.** `python -m src.quantum.noise` runs the sweep for the docs example and
saves the rows (circuit, noise level, the numbers above) to a file, for example
`.cache/noise/<example>.json`. Any script that uses a process pool needs
`if __name__ == "__main__":` around its main code (section 7, pitfall 4).

---

## 5. Sanity checks: what correct results look like

1. **p = 0 reproduces the ideal numbers** (within shot noise, about ±1% at 4,000 shots):

   | | k = 2 (Siem Reap, Battambang) | k = 3 (Siem Reap, Battambang, Kampot) |
   |---|---|---|
   | Grover P(valid) | 94.5% | 99.68% |
   | GM-QAOA P(optimal) | 96.8% | 96.93% |
   | Standard QAOA P(optimal) | 78.5% | 2.7% |

   If these are off, the measurement mapping (section 4) is the first suspect.
2. **p = 1 gives the random-guessing baseline** in the table above.
3. **Curves fall as p rises.** Small bumps are shot noise; a curve that rises clearly is
   a bug.
4. **Expect standard QAOA to hold up better than GM-QAOA under noise.** Its circuit is
   about 30× smaller (45 against 1,351 two-qubit gates for k = 2). This is the price of the
   Grover mixer's depth, and an honest, interesting result for the report: GM-QAOA wins
   without noise and may lose with it.

---

## 6. Web app integration

**Background job.** Follow the existing GM-QAOA pattern:

1. In `web/quantum_job.py`, save `"angles"` in the GM-QAOA result (section 2), and add a
   `compute_noise(chosen, layers, path)` that:
   - loads the saved GM-QAOA result for its angles,
   - runs `qaoa.run_standard_qaoa` for the standard angles (about 4 s),
   - runs the sweep and saves the rows.
   It runs in the worker **process**, so it must not call Streamlit.
2. In `web/app.py`, the job helpers (`start_quantum`, `quantum_state`,
   `wait_for_quantum`, `QUANTUM_CACHE`, `quantum_file`) are written for one kind of job.
   Generalise them to take a job kind (`"quantum"` or `"noise"`), or copy them for the
   noise job. The worker has one process, so the noise job waits until GM-QAOA has
   finished: submit it right after the GM-QAOA job when *Find routes* is pressed.
3. For **k = 3**, the background job runs only Grover and standard QAOA. Show the
   GM-QAOA k = 3 curve from the offline file, and say so on the page.
4. `code_fingerprint()` in `app.py` already includes every file in `src/`, so `noise.py`
   changes reset the saved results automatically. Add any new file in `web/` that shapes
   results to its list.

**The page.** A new **Noise** tab (or a section in "Grover then QAOA") with:

- **P(optimal) against noise level**, one line per circuit, with the random-guessing
  baseline as a dashed grey line;
- **P(valid) against noise level**, the same way;
- a **table** with every number, including the FakeFez row;
- **circuit size on FakeFez** (two-qubit gates, depth) per circuit.

**Charts.** Add a function to `figures.py`, in the same style as `probability_chart`:

- Use a symmetric-log x-axis (`ax.set_xscale("symlog", linthresh=0.001)`), so p = 0 can
  be shown alongside 0.001 … 1.
- Use the fixed series colours `SERIES[0..2]` for the three circuits.
- Add a legend plus a value label at the end of each line.

---

## 7. Pitfalls already hit

1. **Counting active qubits.** Counting every qubit that any instruction touches gave
   156, because barriers and measurements span the whole register. Count only qubits used
   by **gates** (`cz`, `sx`, `x`, `rz`) to decide whether `density_matrix` is practical.
2. **Memory.** The k = 3 GM-QAOA noisy simulation reached 6.6 GB of RAM. Run it on its
   own, in the background, and not while other heavy jobs run.
3. **Don't use the U matrix on the device** (section 4).
4. **Windows starts worker processes by importing the main script again.** This is why
   `web/app.py` ends with `if __name__ == "__main__": main()`, and why job functions live
   in `web/quantum_job.py` and not in `app.py`. Any new script that uses
   `ProcessPoolExecutor` needs the same guard.
5. **Never call Streamlit from the worker process or a thread.** Pass plain data in,
   return or save plain data.
6. **Seeds.** Fix `seed_transpiler` and `seed_simulator`. Without them, routing and shot
   noise change from run to run, and results will not match the docs.
7. **The province order matters.** The same provinces in a different order give each
   province different qubits and slightly different QAOA numbers
   ([qaoa.md §4](qaoa.md#4-finding-the-angles)). The web app sorts provinces into the
   table's order. Use the same order when comparing with the docs.

---

## 8. Docs to update when done

- [grover.md §5](grover.md#5-hardware-cost) and [qaoa.md §8](qaoa.md#8-hardware-cost):
  replace the "to be completed" placeholders with the FakeFez sizes and noise results.
- [grover_qaoa_connection.md §9](grover_qaoa_connection.md#9-what-the-connection-costs):
  replace the "≈ 140,000 two-qubit gates" estimate with the measured number.
- A new `docs/noise.md` in the same style as the other docs: what the noise model is, the
  sweep, the charts, the results, and why.

---

## 9. Checklist

- [x] `web/quantum_job.py` saves `"angles"` in the GM-QAOA result
- [x] `noise.py`: `depolarizing_model`, `device_model`, `compile_for_device`, `run`, the numbers, the sweep
- [x] `python -m src.quantum.noise` runs the docs example and saves the results
- [x] `python -m src.quantum.grover` uses `FakeFez` instead of `FakeBrisbane`
- [x] Sanity checks in section 5 pass (p = 0 ideal, p = 1 random)
- [x] ~~k = 3 GM-QAOA sweep run once offline and saved~~ not needed: estimated (see Status)
- [x] `figures.py`: noise charts
- [x] Web app: background noise job, Noise tab, device picker in the sidebar
- [x] Docs updated (section 8)
