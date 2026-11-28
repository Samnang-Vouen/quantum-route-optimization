# Stage 1: Grover search for valid routes

Code: [`src/quantum/grover.py`](../src/quantum/grover.py)

This is the first quantum stage of the project. It builds a quantum state in which
**almost all of the probability sits on valid routes, shared equally between them**.
Stage 2, QAOA ([`src/quantum/qaoa.py`](../src/quantum/qaoa.py)), starts from this state and moves the
probability towards the *shortest* route.

Grover does **not** look at distances. Its only job is to remove bitstrings that
are not routes at all.

Every example in this document uses **k = 3** (three provinces to visit, nine
qubits), and every number comes from running the code. The circuit images are
drawn from the code by [`make_grover_images.py`](make_grover_images.py); run
`python docs/make_grover_images.py` to redraw them after changing `src/quantum/grover.py`.

---

## Contents

1. [How a route becomes qubits](#1-how-a-route-becomes-qubits)
2. [Grover's two building blocks](#2-grovers-two-building-blocks)
3. [How many iterations](#3-how-many-iterations)
4. [Building and simulating](#4-building-and-simulating)
5. [Hardware cost](#5-hardware-cost)
6. [Why we built it this way](#6-why-we-built-it-this-way)
7. [Number of provinces: what works](#7-number-of-provinces-what-works)
8. [Using the code](#8-using-the-code)
9. [References](#9-references)

---

## 1. How a route becomes qubits

### The encoding

A round trip always starts and ends in Phnom Penh, so only the order of the other
**k** provinces has to be decided. We use one qubit for each
(province, position) pair:

> qubit `i*k + t` = 1 means "province *i* is visited at position *t*"

That gives **k × k** qubits. For k = 3, say province 0 = Siem Reap, 1 = Battambang
and 2 = Kampot:

|                  | 1st stop (t=0) | 2nd stop (t=1) | 3rd stop (t=2) |
|------------------|:--------------:|:--------------:|:--------------:|
| **Siem Reap** (i=0)  | q0 | q1 | q2 |
| **Battambang** (i=1) | q3 | q4 | q5 |
| **Kampot** (i=2)     | q6 | q7 | q8 |

Phnom Penh has no qubits, because its place in the route never changes.

### Example

The route Phnom Penh → Siem Reap → Battambang → Kampot → Phnom Penh is the order
`(0, 1, 2)`: province 0 at position 0, province 1 at position 1, province 2 at
position 2. So q0, q4 and q8 are 1, and every other qubit is 0:

|                | t=0 | t=1 | t=2 |
|----------------|:---:|:---:|:---:|
| **Siem Reap**  | **1** | 0 | 0 |
| **Battambang** | 0 | **1** | 0 |
| **Kampot**     | 0 | 0 | **1** |

### Valid and invalid bitstrings

Nine qubits have 2⁹ = **512** possible bitstrings. A bitstring is a route only if
every **row** has exactly one 1 (each province is visited once) and every
**column** has exactly one 1 (each stop has one province). In other words, the grid
must be a permutation matrix. Only 3! = **6** of the 512 bitstrings pass this
test:

| Order | Route (after Phnom Penh) | Bitstring (q8 … q0) | Index |
|---|---|---|---|
| (0, 1, 2) | Siem Reap → Battambang → Kampot | `100010001` | 273 |
| (0, 2, 1) | Siem Reap → Kampot → Battambang | `010100001` | 161 |
| (1, 0, 2) | Battambang → Siem Reap → Kampot | `100001010` | 266 |
| (1, 2, 0) | Battambang → Kampot → Siem Reap | `010001100` | 140 |
| (2, 0, 1) | Kampot → Siem Reap → Battambang | `001100010` | 98 |
| (2, 1, 0) | Kampot → Battambang → Siem Reap | `001010100` | 84 |

The other 506 bitstrings are not routes. For example, `000000000` visits no
province, and a bitstring with q0 = q1 = 1 visits Siem Reap twice.

### Bit order

Bitstrings are written the way Qiskit prints them: **qubit 0 is the rightmost
character**. So `int(bitstring, 2)` is the state's index in a Qiskit
`Statevector`, which is the "Index" column above.

### Functions

| Function | Does |
|---|---|
| `encode_route(order, k)` | order → bitstring, e.g. `encode_route((0, 1, 2), 3)` → `"100010001"` |
| `decode(bitstring, k)` | bitstring → order, or `None` if it is not a valid route |
| `unique_tours(k)` | one order per tour. A route and its reverse have the same length because the distance matrix is symmetric, so they count as one tour. For k = 3 that is 3 tours. |

---

## 2. Grover's two building blocks

One Grover iteration is **oracle, then diffuser**. Both are reflections, and
together they act as a rotation (see [section 3](#3-how-many-iterations)).

### 2.1 The oracle: mark the valid routes

`validity_oracle(k)` flips the **sign** of the amplitude of every valid route and
leaves every other bitstring unchanged:

$$
O\,|x\rangle =
\begin{cases}
-|x\rangle & \text{if } x \text{ is a valid route}\\
\phantom{-}|x\rangle & \text{otherwise}
\end{cases}
$$

The sign is invisible to measurement, since $(-a)^2 = a^2$. The diffuser is what
turns it into a change in probability.

#### How one route is marked

There is one multi-controlled Z (MCZ) gate, which flips the sign of `|111111111⟩`
and nothing else. To mark any other bitstring, we first turn that bitstring into
all ones, apply the MCZ, and then undo the change.

For the route `(0, 1, 2)` = `100010001`, the qubits that are 0 are q1, q2, q3,
q5, q6 and q7:

1. **X** on q1, q2, q3, q5, q6, q7: `100010001` becomes `111111111`
2. **MCZ** on all nine qubits: `111111111` gets a minus sign
3. **X** on the same qubits again: back to `100010001`, still with the minus sign

Every other bitstring still has at least one 0 after step 1, so the MCZ leaves it
alone. The circuit for this block, drawn by Qiskit:

![Oracle block that marks the route (0, 1, 2)](images/grover/oracle_block_012.png)

The MCZ is written `mcp(π, controls=[q0..q7], target=q8)`, a multi-controlled phase
of π. A phase of $e^{i\pi} = -1$ on `|1…1⟩` is exactly a multi-controlled Z. It
treats all nine qubits the same way, so which one is called the "target" does not
matter.

#### The whole oracle

The oracle repeats this block once for each of the 3! = 6 valid routes. Each block
marks one route, and the blocks do not affect each other. In the image, the label above
each block is the route it marks: `012` is the order (0, 1, 2), and so on. The grey
barriers only separate the blocks in the picture; the real oracle has none.

![The whole oracle: six blocks, one per valid route](images/grover/oracle_full.png)

For k = 3 the oracle is **72 X gates + 6 MCZ gates**. It does not depend on the
distances, so the same oracle serves every set of three provinces.

### 2.2 The diffuser: reflect about the average

`diffuser(n)` applies the operator $2|s\rangle\langle s| - I$, where $|s\rangle$ is
the equal superposition of all $2^n$ bitstrings. It changes each amplitude $a_x$ to

$$
a_x \;\longmapsto\; 2\bar{a} - a_x, \qquad \bar{a} = \text{average of all amplitudes}
$$

This is called **inversion about the mean**. An amplitude below the average ends up
the same distance above it. The oracle has just pushed the valid routes below the
average by making them negative, so the diffuser sends them high above it.

#### How it is built

The trick is the same as in the oracle: move $|s\rangle$ to `|1…1⟩`, use an MCZ, and
move it back.

1. **H** on every qubit: $|s\rangle$ becomes `|000000000⟩`
2. **X** on every qubit: `|000000000⟩` becomes `|111111111⟩`
3. **MCZ**: flips the sign of `|111111111⟩`, which is $|s\rangle$ in disguise
4. **X**, then **H**, on every qubit: undo steps 2 and 1

![The diffuser](images/grover/diffuser.png)

Steps 1–4 give $I - 2|s\rangle\langle s|$, which is **minus** the operator we want.
The `global_phase=π` on the circuit multiplies by −1, so the circuit equals
$2|s\rangle\langle s| - I$ exactly. A global phase cannot be measured, but it keeps
the circuit identical to the textbook operator, so its statevector matches a
reference calculation exactly, including the sign.

For k = 3 the diffuser is **18 H + 18 X + 1 MCZ**.

### 2.3 One iteration, with real numbers

Start: H on all nine qubits gives every bitstring the amplitude
$1/\sqrt{512} \approx 0.0442$, so

> P(valid) = 6 × 0.0442² = 6/512 = **1.2%**

**Oracle.** The 6 valid routes become **−0.0442**, and the 506 others stay at
+0.0442.

**Diffuser.** The average amplitude is (506 − 6) × 0.0442 / 512 ≈ **0.0432**. Then:

| | Before | 2 × 0.0432 − before | After |
|---|---|---|---|
| Valid route | −0.0442 | 0.0863 + 0.0442 | **0.1305** (about 3× larger) |
| Invalid bitstring | +0.0442 | 0.0863 − 0.0442 | **0.0421** (slightly smaller) |

> P(valid) = 6 × 0.1305² = **10.2%**

This matches the simulator's result after one iteration (0.1022).

---

## 3. How many iterations

### Iterations are rotations

Every state in the algorithm stays in the plane spanned by two directions:

- **|good⟩**: the equal superposition of the valid routes
- **|bad⟩**: the equal superposition of all the other bitstrings

The starting state is almost |bad⟩. It is tilted towards |good⟩ by an angle θ with

$$
\sin\theta = \sqrt{\frac{\text{valid}}{\text{total}}} = \sqrt{\frac{6}{512}}
\quad\Rightarrow\quad \theta \approx 6.2^\circ
$$

Two reflections make a rotation, so each iteration turns the state by
**2θ ≈ 12.4°** towards |good⟩. After *r* iterations:

$$
P(\text{valid}) = \sin^2\big((2r + 1)\,\theta\big)
$$

The goal is to land as close to **90°** (100% valid) as possible.

### Why k = 3 uses 7 iterations

$(90^\circ - 6.2^\circ) / 12.4^\circ \approx 6.75$. Only whole iterations are
possible, so the choice is between 6 and 7:

| Iterations | Angle | P(valid) |
|---|---|---|
| 0 | 6.2° | 1.2% |
| 1 | 18.6° | 10.2% |
| 2 | 31.1° | 26.6% |
| 3 | 43.5° | 47.4% |
| 4 | 55.9° | 68.6% |
| 5 | 68.4° | 86.4% |
| 6 | 80.8° | 97.4% |
| **7** | **93.2°** | **99.7%** ← used |
| 8 | 105.6° | 92.8% |
| 10 | 130.5° | 57.8% |
| 14 | 180.2° | ≈ 0% |

Rows 0–7 are the simulator's output. Rows 8–14 come from the formula.

**More iterations are worse.** Past 90° the state rotates *away* from the valid
routes, and after about 14 iterations it is back where it started. Grover has to
stop at the right moment, so the number of iterations is fixed in advance.

### The formula in the code

`grover_iterations(k)` uses the standard choice

$$
r = \left\lfloor \frac{\pi}{4}\sqrt{\frac{2^{k^2}}{k!}} \right\rfloor
\qquad\text{for k = 3: } \left\lfloor 0.785 \times \sqrt{85.3} \right\rfloor = \lfloor 7.25 \rfloor = 7
$$

The count depends on k, because the number of bitstrings grows much faster than the
number of routes:

| k | Bitstrings | Valid routes | Iterations |
|---|---|---|---|
| 2 | 16 | 2 | 2 |
| 3 | 512 | 6 | 7 |
| 4 | 65,536 | 24 | 41 |
| 5 | 33,554,432 | 120 | 415 |

### Iterations are not shots

*Iterations* are how many oracle + diffuser blocks are **inside** the circuit, and
they change the probabilities. *Shots* are how many times a finished circuit is
**run and measured**, and they only change how precisely the probabilities are
estimated. This stage uses no shots, because it reads exact probabilities from the
simulator (see [section 4](#4-building-and-simulating)).

---

## 4. Building and simulating

`grover_valid_routes(k)` builds the circuit, simulates it and returns
`(circuit, frames)`.

### The circuit

![The whole Grover circuit for k = 3: H on every qubit, then 7 iterations](images/grover/grover_overview.png)

Each iteration box is the oracle followed by the diffuser:

![One Grover iteration: oracle, then diffuser](images/grover/grover_iteration.png)

In total, for k = 3: **9 qubits,
135 H, 630 X and 49 MCZ gates** (7 iterations × (6 oracle MCZ + 1 diffuser MCZ)).

The returned `circuit`:

- **starts from `|0…0⟩` and includes the first H layer**, so it is a complete
  state preparation on its own;
- **has no measurements and no simulator instructions**, so it is a pure unitary
  that QAOA can reuse as the operator *U* (see [section 6](#6-why-we-built-it-this-way)).

### The simulation

The code makes a copy of the circuit, `simulated`, and adds a snapshot after the H
layer and after every iteration:

```python
simulated.save_amplitudes_squared(valid_states, label=str(it))
```

- **Exact probabilities, not shots.** It uses `AerSimulator(method="statevector")`
  and reads $|a_x|^2$ directly. There is no sampling noise, and the result is the
  same on every run.
- **Only the valid routes are saved.** It saves the k! valid probabilities, not all
  $2^{k^2}$. The invalid probability is `1 − sum(valid)`.
- **One run, all snapshots.** One simulation records every iteration.
- **`transpile(..., optimization_level=0)`** turns the gates into what Aer accepts
  without optimising the circuit, so the simulated circuit is the one written in the
  code.

The copy keeps the snapshot instructions out of the returned `circuit`, which must
stay a pure unitary.

### The frames

There is one frame per snapshot (8 for k = 3), and each one is used to animate the
web app:

```python
{
    "stage": "grover",
    "label": "Grover iteration 7/7",
    "tour_prob": [0.3323, 0.3323, 0.3323],   # one per tour, in unique_tours(k) order
    "invalid_prob": 0.0032,
}
```

A route and its reverse are added together into one tour, because they have the
same length. Real values for k = 3:

| Frame | P(valid) | Each of the 3 tours |
|---|---|---|
| Start | 1.17% | 0.39% |
| Iteration 1 | 10.22% | 3.41% |
| Iteration 2 | 26.64% | 8.88% |
| Iteration 3 | 47.39% | 15.80% |
| Iteration 4 | 68.62% | 22.87% |
| Iteration 5 | 86.40% | 28.80% |
| Iteration 6 | 97.44% | 32.48% |
| **Iteration 7** | **99.68%** | **33.23%** |

**All tours are always equally likely.** The oracle treats every valid route the
same way, so Grover cannot prefer one over another. Grover finds *valid* routes, and
choosing the *shortest* one is left to QAOA.

### What the final percentages mean, and why they are not 100%

Every percentage is the **probability of measuring** that outcome: if the circuit
were run and measured many times, this is the share of runs that would give it. They
come from an **exact, noise-free simulator**, so they show the best Grover itself can
do. Noise is studied separately, in the noise stage.

| After 7 iterations | Value | What it means |
|---|---|---|
| P(valid) | **99.68%** | the chance that a measurement gives a real route |
| Each of the 3 tours | **33.23%** | 99.68% ÷ 3, since Grover treats every route the same; each tour is two routes (one each way), so each route has 16.6% |
| Invalid bitstrings | **0.32%** | the chance that a measurement gives one of the 506 bitstrings that are not routes |

**Why 0.32% is left on invalid bitstrings, with no noise at all.** Each Grover
iteration turns the state by the same angle, 12.4° for k = 3, and the target is
exactly 90° (100% valid). The number of iterations must be a whole number:

- 6 iterations reach 80.8° (9.2° short), giving 97.44%;
- 7 iterations reach 93.2° (3.2° past), giving **99.68%**, the closest possible.

The 3.2° overshoot leaves sin²(93.2°) = 99.68% on valid routes and 0.32% on the rest
(see [section 3](#3-how-many-iterations)). A perfect quantum computer would give the same
numbers. It is a property of the algorithm, not an error in the simulation.

---

## 5. Hardware cost

> **To be completed in the noise and fake-device stage.**

The code for this section already exists:

- `circuit_cost(circuit, backend=None)` transpiles the circuit and returns its
  **depth** and **two-qubit gate count**. Without a backend, any two qubits may
  interact (basis gates `cx, rz, sx, x`). With a backend, such as the fake IBM
  device `FakeBrisbane`, the circuit is fitted to that device's qubit layout and
  gates.
- `print_cost(k, backend=None)` prints these numbers for k provinces.
  `python -m src.quantum.grover` prints them for k = 3, both all-to-all and on
  `FakeBrisbane`.

Still to do in that stage: the cost figures, the effect of noise on P(valid), and
measurement with shots (needed because real hardware, and fake devices that imitate
it, only return measured samples).

---

## 6. Why we built it this way

### One qubit per (province, position)

- **Each route is exactly one basis state**, so a cost can be attached to each
  route. QAOA does this: its cost table is indexed by `encode_route`.
- **It is the standard encoding** for the Travelling Salesman Problem on quantum
  computers (Lucas, 2014), so the QAOA stage can follow the literature.
- **The alternative** is to number the k! routes in binary, which needs only
  ⌈log₂ k!⌉ qubits (3 for k = 3). We did not use it because turning a route number
  into distances would need a complicated circuit, and it does not match the
  standard QAOA formulations.

### Phnom Penh is fixed

Every trip starts and ends in Phnom Penh, so its position is known. Leaving it out
saves 2k + 1 qubits ((k+1)² → k²). It also stops the same tour from appearing in
several rotated forms.

### Grover before QAOA

Stage 2 uses **QAOA with the Grover mixer** (Bärtschi & Eidenbenz, 2020). Its mixer
needs a circuit *U* that prepares an equal superposition of the valid routes, and
uses it as U†, then a phase on `|0…0⟩`, then U. This stage provides that *U*:

- equal amplitude on every valid route (see section 4);
- 99.7% of the probability on valid routes for k = 3, so QAOA wastes almost
  nothing on bitstrings that are not routes. The QAOA cost function also gives
  invalid bitstrings a higher cost than the longest real route.

This is why the circuit starts from `|0…0⟩`, includes the H layer and has no
measurements.

### An oracle that lists the routes

The oracle has one block per valid route (k! blocks):

- **Simple and exactly correct.** Each block marks one known bitstring, so it is
  easy to check.
- **Independent of distances.** It is built once per k.
- **Trade-off.** The circuit grows with k!, and building it means listing every
  route classically first. An oracle that checks the row and column rules with
  extra (ancilla) qubits would avoid the list, but needs more qubits and a deeper
  circuit. We chose the listing oracle because this project only simulates small k
  (see section 7).

### Multi-controlled phase gates

`mcp(π, …)` is a single instruction. Qiskit breaks it into basic gates when the
circuit is transpiled for hardware, and Aer simulates it directly. Writing the
decomposition by hand would add code without changing the result.

### Exact probabilities instead of shots

At this stage the aim is to show how Grover moves probability, so the numbers
should be exact and the same on every run. Shots and noise are added in the
hardware stage.

### A fixed number of iterations

As shown in section 3, the probability rises and then falls again. The formula
picks the whole number of iterations nearest the peak.

---

## 7. Number of provinces: what works

**The code works for any k.** Every function takes the number of provinces as a
parameter, and the web app passes the real number (`k = len(chosen)`). The limit is
the cost of simulating k² qubits on a classical computer:

| k | Qubits | Valid routes | Iterations | P(valid) at the end | Time to simulate |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 50.0% | < 1 s |
| 2 | 4 | 2 | 2 | 94.5% | 0.2 s |
| 3 | 9 | 6 | 7 | 99.7% | 0.2 s |
| 4 | 16 | 24 | 41 | 99.97% | 2.1 s |
| 5 | 25 | 120 | 415 | — | ≈ 11 hours (one iteration took 96 s) |
| 6 | 36 | 720 | — | — | not possible: the state alone needs ≈ 1 TB of memory |

For every k that runs, all valid routes end with exactly the same probability.

**The whole pipeline is limited to k ≤ 3.** QAOA turns this circuit into one matrix
(`MAX_K = 3` in [`src/quantum/qaoa.py`](../src/quantum/qaoa.py)). At k = 4 that matrix would be
2¹⁶ × 2¹⁶, about 64 GB. The web app only runs the quantum stages for k ≤ 3.

### Small-k behaviour

Both of these come from the maths in section 3, not from bugs:

- **k = 1 stays at 50%.** With one qubit, 1 of the 2 states is valid, so θ = 45°
  and each iteration turns the state by 90°. The angle goes 45° → 135° → 225° …,
  never 90°, and every one of these angles gives 50%.
  There is only one possible route, so a simple fix would be to prepare it directly
  without Grover. This is **not implemented**.
- **k = 2 reaches 94.5%.** θ ≈ 20.7°, and the steps are too large to land close to
  90°. One iteration reaches 62° (78%), and two reach 103.5° (94.5%). "Exact Grover"
  adjusts the angle of the last iteration to land exactly on 90°. This is
  **not implemented**.

For k ≥ 3 the steps are small enough to land within a few degrees of 90°.

---

## 8. Using the code

```python
from src.quantum import grover

k = 3
circuit, frames = grover.grover_valid_routes(k)

circuit.num_qubits                     # 9
grover.grover_iterations(k)            # 7
1 - frames[-1]["invalid_prob"]         # 0.9968... (P(valid) at the end)

grover.encode_route((0, 1, 2), k)      # "100010001"
grover.decode("100010001", k)          # (0, 1, 2)
grover.decode("000000000", k)          # None (not a route)
grover.unique_tours(k)                 # [(0, 1, 2), (0, 2, 1), (1, 0, 2)]
```

To print the circuit cost (see [section 5](#5-hardware-cost)):

```
python -m src.quantum.grover
```

---

## 9. References

- L. K. Grover, "A fast quantum mechanical algorithm for database search",
  *Proceedings of the 28th ACM Symposium on Theory of Computing*, 1996.
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*,
  Cambridge University Press, chapter 6 (quantum search algorithms).
- A. Bärtschi and S. Eidenbenz, "Grover Mixers for QAOA: Shifting Complexity from
  Mixer Design to State Preparation", *IEEE International Conference on Quantum
  Computing and Engineering (QCE)*, 2020. arXiv:2006.00354.
- A. Lucas, "Ising formulations of many NP problems", *Frontiers in Physics* 2:5,
  2014.
