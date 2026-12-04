# Stage 3: the quantum circuits on noisy hardware

Code: [`src/quantum/noise.py`](../src/quantum/noise.py)

[grover.md](grover.md) and [qaoa.md](qaoa.md) give the best the algorithms can do on a
**perfect** quantum computer. This stage asks what happens on **real** hardware, where
every gate has a small chance of going wrong. It runs the two circuits

| Circuit | What it is |
|---|---|
| **GM-QAOA** | Grover, then QAOA with the Grover mixer: the project's quantum algorithm and its answer |
| **Grover** | GM-QAOA's stage 1 measured on its own, to see how much of the damage comes from preparing the valid routes |

on a range of noisy devices, from ideal to fully random, and on a copy of a real IBM
chip. GM-QAOA is the only quantum algorithm the project compares with the classical ones
([compare.md](compare.md)); the Grover circuit is measured here only as a part of it.

The examples use **k = 2** (Siem Reap, Battambang) and **k = 3** (Siem Reap, Battambang,
Kampot), with **p = 2** QAOA layers, as in the web app. Every number comes from running
the code. The charts are drawn by [`make_noise_images.py`](make_noise_images.py); run
`python docs/make_noise_images.py` to redraw them (about 30 seconds).

---

## Contents

1. [The devices](#1-the-devices)
2. [From circuit to chip](#2-from-circuit-to-chip)
3. [Simulated or estimated](#3-simulated-or-estimated)
4. [What is measured](#4-what-is-measured)
5. [Results for k = 2](#5-results-for-k--2)
6. [Results for k = 3](#6-results-for-k--3) (and [k = 4](#6b-results-for-k--4))
7. [What the results show](#7-what-the-results-show)
8. [The noise in the web app](#8-the-noise-in-the-web-app)
9. [Why we built it this way](#9-why-we-built-it-this-way)
10. [Using the code](#10-using-the-code)
11. [References](#11-references)

---

## 1. The devices

| Device | Noise |
|---|---|
| **Ideal** | none: the exact probabilities (`Statevector`), no shots |
| **Depolarizing p** | after every `sx`, `x` and `cz` gate, the qubits it touched become completely random with probability p. `rz` has no error: on IBM hardware it is a change of reference frame, not a pulse. p = 1 makes every gate fully random. |
| **Two-qubit gate noise p** | the same as depolarizing p, but **only after `cz` gates**: one-qubit gates are perfect. On real chips the two-qubit gates cause most of the errors (about 10× more than one-qubit gates), so this shows the damage they do on their own. Device key `("cz", p)`, same p levels. |
| **FakeFez** | a copy of IBM's 156-qubit Heron chip (`qiskit_ibm_runtime.fake_provider.FakeFez`), with its own measured noise: an error rate for every gate on every qubit (median `cz` error **0.39%**), T1/T2 relaxation and readout errors |
| **FakeFez ÷ 10, ÷ 100** | future chips: every gate and readout error divided by 10 or 100, T1/T2 that much longer. Their gate errors are simulated as depolarizing noise of the same fidelity (§9, "Future chips as depolarizing noise"). In this document only: the web app offers today's FakeFez. |

The p levels, for both depolarizing and two-qubit noise, are **p = 10⁻⁶, 3·10⁻⁶, 10⁻⁵,
3·10⁻⁵, 10⁻⁴, 3·10⁻⁴, 0.001, 0.003, 0.01, 0.1 and 1** (`noise.LEVELS`). The best chips
today have two-qubit errors of about 0.001 to 0.005; the smaller values stand for future
chips, and are where 3 provinces still show a result.

How much of this noise can be undone afterwards, and with which method, is in
[mitigation.md](mitigation.md).

The QAOA angles are the ones trained **without** noise ([qaoa.md §4](qaoa.md#4-finding-the-angles)).
They are not trained again for each device (§9).

---

## 2. From circuit to chip

`compile_for_device(circuit, n)`:

1. **Transpile for FakeFez** (`optimization_level=1`, seed 7). Every gate becomes the
   chip's native gates (`cz`, `rz`, `sx`, `x`), and SWAPs are added where two qubits
   that are not neighbours on the chip must interact.
2. **Measure the route qubits in their own order.** After transpiling, logical qubit *i*
   sits on some physical qubit of the 156. Each **route** qubit is measured into the
   classical bit with its own number, so a measured bitstring reads exactly like
   [`grover.encode_route`](grover.md#1-how-a-route-becomes-qubits). Grover's helper
   qubits are not measured: they end in `|0⟩`.

Each circuit is compiled **once** and reused for every device, so only the noise
changes between devices.

**Size on FakeFez**, for this document's examples:

| k | Circuit | Qubits | Two-qubit gates | One-qubit gates | Depth | Expected errors per run at p = 0.001 |
|---|---|---|---|---|---|---|
| 2 | Grover | 8 | 587 | 2,062 | 1,297 | about 1.7 |
| 2 | GM-QAOA | 8 | 3,083 | 10,771 | 9,082 | about 9 |
| 3 | Grover | 15 | 15,038 | 49,778 | 24,103 | about 45 |
| 3 | GM-QAOA | 15 | **78,432** | 257,641 | 124,451 | about 235 |

The last column counts the noisy gates (`cz`, `sx`, `x`) times p. A run gives the right
answer only if (almost) no gate fails, so **when it is well above 1, the output is
random**. This one column predicts most of the results below.

---

## 3. Simulated or estimated

Every result says which method it used.

**Simulated.** The compiled circuit runs in Qiskit Aer (`method="density_matrix"`) with
the device's noise model, **4,000 shots**, and the outcomes are counted. This is a real
noisy simulation, gate by gate. It is used when the circuit has at most **10 qubits**
and at most **30,000** two-qubit gates.

**Trajectories.** Larger circuits are too expensive for a density matrix: 15 qubits need
$2^{15} \times 2^{15}$ entries, about **16 GB**, and every gate passes over all of it.
Grover and GM-QAOA for k = 3 have 15 qubits (9 route + 6 helpers). For them Aer runs the
circuit **80 times as a state vector** (`method="statevector"`), and on each run every
gate fails at random with its own error probability, as on the device. Each run saves the
probability of every route bitstring, and their average is the noisy result. This is
still a full, gate-by-gate noisy simulation; with 80 runs a number can be off by a few
percentage points. It is used while at most **12 gate errors** are expected per run
(`TRAJECTORY_MAX_ERRORS`). For FakeFez the readout errors are applied afterwards
(`noise.misread`), because saving probabilities skips the measurement.

**Estimated.** Above 12 expected errors per run the output is random anyway (f < 10⁻⁵),
and so are circuits too large to simulate at all (k = 4). A run survives only if no gate
fails and no qubit is misread, which happens with probability

$$
f = \prod_{\text{gates}} (1 - \text{error of that gate})
$$

(for depolarizing p: $f = (1 - p)^{\text{noisy gates}}$; for FakeFez: the measured error
of each gate on its own qubits). Otherwise the run gives a random bitstring:

$$
P(x) = f \cdot P_\text{ideal}(x) + (1 - f) \cdot \frac{1}{2^{k^2}}
$$

This is the global depolarizing approximation, the same estimate as in quantum_project.
It ignores T1/T2 relaxation, so for FakeFez it is, if anything, optimistic. For these
circuits it hardly matters: f is $2 \times 10^{-20}$ for k = 3 Grover at p = 0.001 and
$9 \times 10^{-24}$ on FakeFez, so the estimate is random guessing either way.

**k = 4: compiled part by part.** For 4 provinces the circuits are too large even to
compile whole: Grover has 41 iterations, and GM-QAOA contains Grover 5 times. So
`circuit_parts` compiles each repeated part once (the H layer, one Grover iteration, one
cost layer, the mixer's phase on `|0…0⟩`, the measurement) and counts it as often as it
appears; U† has the same gates as U. The survival chance f is the product over the parts.
The counts are approximate, because the compiler routes each part on its own, but
nowhere near enough to matter: f is 0 to machine precision on every noisy device.

---

## 4. What is measured

For each circuit on each device (`numbers`):

| Number | Meaning |
|---|---|
| **P(valid)** | chance of measuring a real route |
| **P(optimal)** | chance of measuring the shortest tour (the "shortest tour" in the charts) |
| **Approximation ratio** | shortest km ÷ average km of the valid routes measured (1 is perfect) |
| **Most likely tour** | the tour measured most often, and its km. If every tour is equally likely ("tie"), there is no favourite. |
| **Distance from ideal** | ½ Σ \|P(x) − P_ideal(x)\|: 0 = the ideal output, 1 = completely different |

**Random guessing** is where every curve should end at p = 1:

| | k = 2 | k = 3 |
|---|---|---|
| P(valid) = k! / 2^(k²) | 2/16 = 12.5% | 6/512 = 1.17% |
| P(optimal) | 2/16 = 12.5% (both routes are one tour) | 2/512 = 0.39% |

**Checks:** at p = 0 every circuit gives exactly its ideal numbers from
[grover.md](grover.md) and [qaoa.md](qaoa.md); at p = 1 every simulated curve lands on
random guessing (12.4–12.6% for k = 2, from 4,000 shots); and the curves fall as p
rises (small bumps are shot noise).

---

## 5. Results for k = 2

With 4 route qubits (8 with Grover's helpers), both circuits are small enough to simulate, so this example shows
the whole change from "works" to "random".

![Chance of a valid route against noise, k = 2](images/noise/k2_p_valid.png)

| Device (depolarizing p) | Grover: valid | GM-QAOA: shortest |
|---|---|---|
| Ideal | 94.5% | **98.6%** |
| p = 10⁻⁶ | 93.9% | 97.8% |
| p = 10⁻⁵ | 92.7% | 92.7% |
| p = 10⁻⁴ | 84.8% | 58.8% |
| p = 3·10⁻⁴ | 69.8% | 27.0% |
| p = 0.001 | 38.4% | 13.9% |
| p = 0.003 | 15.1% | 12.7% |
| p = 0.01 … 1 | 12.0 to 12.4% | 12.6% |
| **FakeFez** | 21.8% | 12.4% |
| random guessing | 12.5% | 12.5% |

(For k = 2 both routes are one tour, so "shortest" and "valid" are the same number.)

- **GM-QAOA is the best without noise and the first to fail.** At p = 0.001 its 3,083
  two-qubit gates (and 5,794 noisy one-qubit gates) already expect about 9 errors per run.
- **Grover alone holds on a little longer.** It has about a fifth of GM-QAOA's gates
  (about 1.7 errors per run at p = 0.001), so it keeps 38.4% there and 21.8% on FakeFez.
- **FakeFez sits between p = 0.001 and p = 0.003**, which matches its median `cz` error
  of 0.39%.

---

## 6. Results for k = 3

![Chance of the shortest tour against noise, k = 3](images/noise/k3_p_optimal.png)

| Device (depolarizing p) | Grover: valid | GM-QAOA: shortest | Method |
|---|---|---|---|
| Ideal | 99.7% | **95.0%** | exact |
| p = 10⁻⁶ | 99.7% | 83.2% | trajectories |
| p = 3·10⁻⁶ | 96.3% | 61.2% | trajectories |
| p = 10⁻⁵ | 86.8% | 23.8% | trajectories |
| p = 3·10⁻⁵ | 51.7% | 1.1% | trajectories |
| p = 10⁻⁴ | 10.6% | 0.39% | Grover: trajectories; GM-QAOA: estimated |
| p = 3·10⁻⁴ … 1 | 1.17% | 0.39% | estimated |
| **FakeFez** | 1.17% | 0.39% | estimated |
| random guessing | 1.17% | 0.39% | |

The trajectories rows are full gate-by-gate simulations (80 noisy runs each, §3); the
estimated rows expect more than 12 errors per run, where the output is random. Two-qubit
gate noise, and what mitigation recovers, are in §9 ("Two-qubit gate noise") and
[mitigation.md §5.1](mitigation.md#51-in-the-app-the-apply-noise-mitigation-checkbox).

![Chance of a valid route against noise, k = 3](images/noise/k3_p_valid.png)

- **At today's error rates both circuits are random.** With 15,038 and 78,432 two-qubit
  gates, they expect about 45 and 235 errors per run at p = 0.001. Their output equals
  random guessing, on FakeFez too.
- **GM-QAOA needs p of about 10⁻⁶ to 10⁻⁵**, 100 to 1,000 times better than today's chips:
  it keeps 83.2% at p = 10⁻⁶ (0.24 errors per run) and 23.8% at 10⁻⁵ (2.4 errors per run).

---

## 6b. Results for k = 4

Siem Reap, Battambang, Kampot, Kampong Cham, p = 2. Both circuits have 24 qubits (16
route + 8 helpers), counted from compiled parts (§3):

| Circuit | Two-qubit gates on FakeFez | Ideal | p = 0.001 … 1 and FakeFez | Random guessing |
|---|---|---|---|---|
| Grover (valid route) | about 266,000 | 99.97% | 0.037% | 24 / 65,536 = 0.037% |
| GM-QAOA (shortest tour) | about 1,340,000 | 27.9% | 0.003% | 2 / 65,536 = 0.003% |

Every noisy device gives random guessing. A run of GM-QAOA expects about 4,000 gate
errors at p = 0.001.

---

## 7. What the results show

- **A quantum answer survives only while the expected number of gate errors per run is
  below about 1.** The circuit size, not the algorithm's cleverness, decides what works
  on today's hardware.
- **GM-QAOA wins without noise and loses with it.** Grover's state is what makes it
  accurate, and Grover's circuit, applied 2p + 1 = 5 times, is what makes it large.
- **Grover-style algorithms need error-corrected quantum computers.** Already for 3
  provinces, Grover alone needs 15,038 two-qubit gates on FakeFez, and for 4 provinces
  about 266,000. Error-corrected
  machines would make each logical gate far more reliable, at the cost of many physical
  qubits per logical qubit.

---

## 8. The noise in the web app

- **Device box** (GM-QAOA and Compare pages): Ideal, **Depolarizing gate noise** (slider
  for p), **Two-qubit gate noise** (slider for p, default 10⁻⁵) or **FakeFez (IBM
  Heron)**, which is always today's chip: the ÷ 10 and ÷ 100 future chips of this
  document are in the docs only. A coloured badge shows the device (green ideal, orange
  depolarizing, violet two-qubit, red FakeFez), with "+ mitigation" when it is on.
- **Apply noise mitigation** checkbox (greyed out for Ideal): readout correction, ZNE and
  post-selection, each where it fits the device ([mitigation.md §5.1](mitigation.md#51-in-the-app-the-apply-noise-mitigation-checkbox)).
- **One background job per device.** After GM-QAOA, the worker process runs
  `quantum_job.compute_noise` for the chosen device only: `noise.context` compiles the
  circuits once and keeps them in the worker, and `noise.run_device` simulates them on
  that device. For 3 provinces that is about 20 to 90 s per device (1 s or less for
  FakeFez and Ideal, which are estimated or exact); with mitigation, the next noisier
  device runs too, for ZNE. Every result is saved, so choosing a device again is
  instant. `noise.sweep` (every device at once) is still used for the charts of this
  document.
- **GM-QAOA page:** with a noisy device, an "On <device>" section: GM-QAOA's chance of a
  valid route (with post-selection: the share of measurements kept) and of the shortest
  tour, each with its change against ideal; the most likely
  tour; a chart of each tour's probability, ideal next to the device; the expected gate
  errors per run; and, with mitigation, one line such as "Mitigation: ZNE,
  post-selection · shortest tour 51.5% → 91.4% · uses 71.5% of the measurements". A red
  box says when noise has erased the result: less than a tenth of the ideal's gain over
  random guessing is left.
- **Compare page:** a row "GM-QAOA on <device>" next to brute force and GM-QAOA (ideal),
  drawn in grey when noise made the answer random ([compare.md §8](compare.md#8-the-comparison-in-the-web-app)).
- **No separate noise page.** The full sweep over every noise level, with the charts and
  tables of this document, is in the docs only.

---

## 9. Why we built it this way

### One compiled circuit, many devices

The circuit is transpiled once and only the noise model changes, so every difference
between devices comes from the noise. Fixed seeds (transpiler and simulator) make every
run give the same numbers.

### Depolarizing noise with one p for every gate

One number is easy to read as "how good must the hardware be?". Using the same p for
one- and two-qubit gates is harsh (real one-qubit gates are about 10× better), but it
keeps the sweep simple, and FakeFez provides the realistic mixture of errors.

### Two-qubit gate noise

Depolarizing p charges one- and two-qubit gates the same, which is harsh: on real chips
a `cz` fails about 10 times as often as an `sx`. "Two-qubit gate noise" puts the error
on the `cz` gates only. Since the compiled circuits have about twice as many noisy
one-qubit gates as `cz` gates, the same p gives about a third of the errors per run.
For 3 provinces (Banteay Meanchey, Kampong Chhnang, Kep), GM-QAOA's chance of the
shortest tour (ideal 49.4%: the two shortest tours differ by only 21 m, 1,020.526 and
1,020.547 km, so GM-QAOA splits the probability almost evenly between them):

| p | Depolarizing (all gates) | Two-qubit gates only |
|---|---|---|
| 1e-6 | 43.1% | 47.6% |
| 1e-5 | 11.3% | 27.7% |
| 3e-5 | 0.7% | 7.0% |
| 1e-4 | 0.4% (random) | 1.3% |
| 1e-3 (today's chips) | 0.4% (random) | 0.4% (random) |

So the one-qubit gates are not what breaks the circuit: even with perfect one-qubit
gates, today's two-qubit error rate (about 0.001) leaves 78 errors per run.

### Future chips as depolarizing noise

`NoiseModel.from_backend` merges each gate's error with its T1/T2 relaxation. With the
errors divided by about 30 or more, a few of the merged `cz` errors are ones that Aer
cannot simulate: it fails with `QuantumError: Kraus is empty` on one thread and
**crashes the whole process** (segmentation fault or bus error) on several. In the web
app this broke the noise sweep for 3 provinces with `BrokenProcessPool`. The fault is
inside Aer's compiled code (Qiskit Aer 0.18.2), and which errors trigger it depends on the
whole circuit, so they cannot be picked out one by one.

So for FakeFez ÷ 10 and ÷ 100, `_depolarized` replaces every gate error by depolarizing
noise with the **same process fidelity**, the Pauli-twirled version of the error that
real experiments use. Each gate keeps its own error rate and readout errors are kept;
only the direction of T1 decay (towards |0⟩) is lost, which at about 1e-5 per gate does
not change the results. FakeFez "today" keeps its exact noise model.

### `rz` without error

On IBM hardware `rz` is done in software, by changing the reference frame of later
pulses, so it has no error of its own.

### Density matrix, not shots of state vectors

A density matrix includes the noise exactly and is computed once; the 4,000 shots are
then cheap samples from it. Simulating state vectors with random errors would need one
full run per shot. The density matrix limits the method to about 10 qubits (§3).

### Trajectories, then an estimate, for larger circuits

Grover's helper qubits make the k = 3 circuits 15 qubits wide, too large for a density
matrix on a laptop, so they are simulated with 80 noisy state-vector runs (§3). Only
where more than 12 errors per run are expected is the estimate used instead. There it is
not a weakness: f is below $10^{-5}$ (below $10^{-19}$ from p = 0.001 and on FakeFez), so
a full simulation would also give random guessing.

### QAOA angles not trained again under noise

Training under noise would need about 800 noisy simulations per device level, many hours
for k = 3. Using the noiseless angles answers the question that matters here: does the
circuit that works on a perfect machine still work on a noisy one? It is a known
limitation, but a small one here: no choice of angles can help a circuit whose output is
already random, and that is the case for GM-QAOA on every realistic device.

---

## 10. Using the code

```python
from src import data
from src.quantum import noise, qaoa

names = [data.START, "Siem Reap", "Battambang"]
table, k, p = data.distance_matrix().loc[names, names], 2, 2

gm = qaoa.run_gm_qaoa(table, k, p)
sweep = noise.sweep(table, k, p, gm["angles"])

sweep["baseline"]                                         # random guessing
c = sweep["circuits"]["GM-QAOA"]
c["method"], c["cost"]["two_qubit"]                       # ('simulated', 3083)
c["devices"][noise.IDEAL]["p_optimal"]                    # 0.986...
c["devices"][0.001]["p_optimal"]                          # 0.139...
c["devices"][noise.FEZ]["p_optimal"]                      # 0.124...
```

`python -m src.quantum.noise` runs the sweep for k = 2 (Battambang, Siem Reap) and
prints every number.

---

## 11. References

- IBM Quantum, *Qiskit Aer noise models* and *fake backends*
  (`qiskit_aer.noise`, `qiskit_ibm_runtime.fake_provider`).
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*,
  Cambridge University Press, chapter 8 (quantum noise and depolarizing channels).
- J. Preskill, "Quantum Computing in the NISQ era and beyond", *Quantum* 2:79, 2018.
