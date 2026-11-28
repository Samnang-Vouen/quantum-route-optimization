# Stage 2: QAOA with the Grover mixer

Code: [`src/quantum/qaoa.py`](../src/quantum/qaoa.py)

Stage 1 ([Grover](grover.md)) gives a state in which every valid route is equally
likely. This stage, the **Quantum Approximate Optimisation Algorithm (QAOA)**, moves
that probability onto the **shortest** route. It is the first quantum stage that uses
the distances.

The file has two versions:

| | Start state | Mixer | Role |
|---|---|---|---|
| **GM-QAOA** (QAOA with the Grover mixer) | Grover's state | Grover mixer | the method used by the project and the web app |
| **Standard QAOA** | all bitstrings equally likely | RX on every qubit | the textbook version, kept for comparison |

Both use the **same cost function, optimiser, number of layers and random seed**, so
any difference between them comes from the start state and the mixer.

Every example uses **k = 3**: Phnom Penh → {Siem Reap, Battambang, Kampot} → Phnom
Penh, nine qubits, **p = 2** layers (as in the web app). Every number comes from
running the code. The circuit images are drawn from the code by
[`make_qaoa_images.py`](make_qaoa_images.py); run `python docs/make_qaoa_images.py`
to redraw them after changing `src/quantum/qaoa.py` or `src/quantum/grover.py`.

---

## Contents

1. [The example](#1-the-example)
2. [The cost function](#2-the-cost-function)
3. [The circuits](#3-the-circuits)
4. [Finding the angles](#4-finding-the-angles)
5. [Measuring the result](#5-measuring-the-result)
6. [Results for k = 3](#6-results-for-k--3)
7. [Number of provinces: what works](#7-number-of-provinces-what-works)
8. [Hardware cost](#8-hardware-cost)
9. [Why we built it this way](#9-why-we-built-it-this-way)
10. [Using the code](#10-using-the-code)
11. [References](#11-references)

---

## 1. The example

Road distances (km) from [`data.py`](../src/data.py):

| | Phnom Penh | Siem Reap | Battambang | Kampot |
|---|---|---|---|---|
| **Phnom Penh** | 0 | 315.5 | 289.2 | 147.8 |
| **Siem Reap** | 315.5 | 0 | 172.5 | 444.9 |
| **Battambang** | 289.2 | 172.5 | 0 | 403.2 |
| **Kampot** | 147.8 | 444.9 | 403.2 | 0 |

The 3! = 6 routes form 3 tours, because a route and its reverse have the same length:

| Tour | Routes (order, see [grover.md §1](grover.md#1-how-a-route-becomes-qubits)) | Length | Scaled cost |
|---|---|---|---|
| **A, shortest** | Siem Reap → Battambang → Kampot, (0,1,2), and its reverse (2,1,0) | **1039.1 km** | **0** |
| B | Battambang → Siem Reap → Kampot, (1,0,2), and its reverse (2,0,1) | 1054.5 km | 1 |
| C | Siem Reap → Kampot → Battambang, (0,2,1), and its reverse (1,2,0) | 1452.9 km | 26.9 |

The "scaled cost" column is explained in the next section. After Grover, each tour has
probability 33.2% (and 0.3% sits on invalid bitstrings). QAOA's job is to push tour A
towards 100%.

---

## 2. The cost function

### 2.1 Scaling: best = 0, next = 1

All costs are rescaled so that **the shortest tour costs 0 and the next-longer tour
costs 1** (`_scale`):

$$
\text{scaled cost} = \frac{\text{km} - \text{best}}{\text{gap}}
\qquad \text{best} = 1039.1 \text{ km}, \quad \text{gap} = 1054.5 - 1039.1 = 15.4 \text{ km}
$$

"Next-longer" means more than `TIE_KM` = 0.01 km longer. A route and its reverse can
differ by about 10⁻¹³ km from rounding, and without this tolerance the gap would be that
rounding error.

### 2.2 The cost as a formula over the qubits (QUBO)

A circuit cannot look up a route's length in a table. It needs the cost written as a
formula of the qubit values $x_q \in \{0, 1\}$. `cost_terms` writes it as a
**QUBO** (quadratic unconstrained binary optimisation):

$$
C(x) = \text{constant} + \sum_q a_q\, x_q + \sum_{q<r} b_{qr}\, x_q x_r
$$

It has two parts. Below, $x_{i,t}$ is qubit `i*k + t` ("province *i* at position *t*")
and $D$ is the distance table.

**Route length.** Each distance appears once for each way it could be driven:

| Leg | Term |
|---|---|
| Phnom Penh → first stop | $D_{0,i}\; x_{i,0}$ |
| last stop → Phnom Penh | $D_{i,0}\; x_{i,k-1}$ |
| stop *t* → stop *t*+1 | $D_{i,j}\; x_{i,t}\, x_{j,t+1}$ for every $i \ne j$ |

For a valid route exactly one term of each kind is "on", so the sum is the route length.

**Penalty.** For every row (province) and every column (position) of the grid:

$$
\text{penalty} \times \Big(1 - \sum_{\text{qubits in the line}} x_q\Big)^2
$$

This is 0 when the line holds exactly one 1, and at least `penalty` otherwise. Expanding
it with $x^2 = x$ gives $\text{penalty}\,(1 - \sum x_q + 2\sum_{q<r} x_q x_r)$, which is
what the code adds.

**How large is the penalty?** `penalty = worst / 2 + gap` (741.8 km here). A bitstring
that is not a route breaks at least two lines. If one row has the wrong number of 1s,
the total count of 1s is wrong, so a column (or another row) must be wrong too. So any
invalid bitstring costs at least $2 \times \text{penalty} = \text{worst} + 2\,\text{gap}$,
which is more than every real route. Finally, everything is shifted by `best` and
divided by `gap`, as in 2.1.

**Checked on all 512 bitstrings:**

- for the 6 valid routes, the QUBO equals the scaled cost from the table in §1 (largest
  difference 7 × 10⁻¹⁴);
- the cheapest invalid bitstring costs **57.3**, above the most expensive route
  (**26.9**).

For k = 3 the QUBO has **9 linear terms** (one per qubit) and **30 quadratic terms**
(12 for distances, 18 for penalties).

### 2.3 Two cost functions, for two jobs

| Function | Used by | Valid route | Invalid bitstring |
|---|---|---|---|
| `cost_terms` (the QUBO) | the **circuit** (cost layer) | scaled length | 57.3 or more, via the penalties |
| `outcome_costs` | the **optimiser** (expected cost) | scaled length | always **27.9** (worst route + 1) |

The circuit needs a formula over the qubits, so it uses the QUBO. The optimiser only
needs one number per bitstring. If it used the large penalties, the 0.3% of probability
on invalid bitstrings would add more to the expected cost than the differences between
tours (0, 1 and 26.9), and the optimiser would chase the penalties instead of the
shortest tour.

---

## 3. The circuits

QAOA alternates two kinds of layer, **p** times:

```
start state  →  cost(γ₁) → mixer(β₁)  →  cost(γ₂) → mixer(β₂)  →  …  →  measure
```

The angles γ (gamma) and β (beta) are chosen by the optimiser (§4).

### 3.1 The cost layer: a phase per bitstring

`cost_layer(gamma, distances, k)` multiplies the amplitude of every bitstring $x$ by
$e^{-i\gamma C(x)}$. Each part of the QUBO becomes one gate:

| QUBO part | Gate | Why it works |
|---|---|---|
| constant | global phase $-\gamma \cdot \text{constant}$ | the same phase for every bitstring |
| $a_q\, x_q$ | `P(−γ·a_q)` on qubit *q* | P(λ) adds $e^{i\lambda}$ only when $x_q = 1$ |
| $b_{qr}\, x_q x_r$ | `CP(−γ·b_qr)` on qubits *q*, *r* | CP(λ) adds $e^{i\lambda}$ only when both are 1 |

For k = 3 that is **9 P + 30 CP** gates. The pictures below show the real gates, split
into three groups so they stay readable. The angles are rounded to one decimal place in
the pictures only.

**Single-qubit gates** (route-length terms for the first and last stop, plus the
penalties' linear part) and the global phase:

![Cost layer: single-qubit P gates](images/qaoa/cost_layer_single.png)

For example, q0 is "Siem Reap first". Its coefficient is the 315.5 km from Phnom Penh,
scaled (315.5 / 15.4 = 20.5), minus two penalties (2 × 48.2 = 96.4): 20.5 − 96.4 =
−75.9. The gate angle is −γ × (−75.9) = **75.9γ**.

**Distance gates** link two provinces at consecutive positions. Their angle is the
scaled distance: Siem Reap–Battambang 172.5 / 15.4 = **11.2**, Siem Reap–Kampot
**28.9**, Battambang–Kampot **26.2**.

![Cost layer: CP gates for distances](images/qaoa/cost_layer_distance.png)

**Penalty gates** link two qubits in the same row (q0–q1, q0–q2, …) or the same column
(q0–q3, q0–q6, …). Their angle is 2 × penalty = **96.4**.

![Cost layer: CP gates for penalties](images/qaoa/cost_layer_penalty.png)

The cost layer **does not change any probability**. A phase changes the sign or angle of
an amplitude, not its size. The mixer turns these phase differences into probability
differences, just as Grover's diffuser does with the oracle's sign flips.

### 3.2 The Grover mixer

`grover_mixer(beta, U)` applies

$$
M(\beta) = I - \left(1 - e^{-i\beta}\right) |\psi_0\rangle\langle\psi_0|,
\qquad |\psi_0\rangle = U|0\ldots0\rangle = \text{Grover's state}
$$

It is built in three steps:

1. **U†** turns $|\psi_0\rangle$ back into `|000000000⟩`;
2. **a phase $e^{-i\beta}$ on `|000000000⟩` only**: X on every qubit makes it
   `|111111111⟩`, a multi-controlled phase `mcp(−β)` acts on that state alone, and X
   turns it back (the same trick as the Grover oracle);
3. **U** turns `|000000000⟩` into $|\psi_0\rangle$ again.

![The Grover mixer](images/qaoa/grover_mixer.png)

**What it does.** $M(\beta)$ changes only the part of the state that lies along
$|\psi_0\rangle$, and never adds anything that is not in $|\psi_0\rangle$. Since
$|\psi_0\rangle$ is 99.7% valid routes, the mixer moves probability **between valid
routes** and leaks almost nothing to invalid bitstrings. With β = π it becomes
$I - 2|\psi_0\rangle\langle\psi_0|$, a reflection about Grover's state: up to an overall
sign, this is the Grover diffuser with $|\psi_0\rangle$ in place of the uniform state.

**Checked:** for k = 1, 2, 3 and β ∈ {0, 0.3, 1.7, π, 5}, the circuit's matrix equals
the formula above. The largest difference was 3 × 10⁻¹⁴ (rounding).

### 3.3 The whole GM-QAOA circuit

`gm_qaoa_circuit(params, p, U, distances, k)`: Grover's state, then p rounds of cost
layer and Grover mixer.

![GM-QAOA with p = 2](images/qaoa/gm_qaoa_overview.png)

U appears **2p + 1 = 5 times** (once at the start, and U† and U in each mixer).
Simulating Grover's 7 iterations 5 times for every evaluation would be slow, so
`run_gm_qaoa` first turns the Grover circuit into **one 512 × 512 matrix**
(`as_one_gate`) and reuses that.

### 3.4 Standard QAOA, for comparison

`standard_qaoa_circuit(params, p, distances, k)`: H on every qubit (all 512 bitstrings
equally likely), then p rounds of the **same cost layer** and the standard mixer,
`RX(2β)` on every qubit ($e^{-i\beta X}$ per qubit).

![Standard QAOA with p = 2](images/qaoa/standard_qaoa_overview.png)

The RX mixer flips single qubits, so it moves probability between **any** bitstrings,
valid or not. Only the cost layer's penalties discourage invalid ones.

---

## 4. Finding the angles

`_optimise` searches for the angles $(\gamma_1, \ldots, \gamma_p, \beta_1, \ldots,
\beta_p)$ that minimise the **expected cost**:

$$
\langle C \rangle = \sum_x P(x) \cdot \text{outcome\_cost}(x)
$$

| Setting | Value |
|---|---|
| Probabilities | exact, from `Statevector` (no shots) |
| Optimiser | **COBYLA** (SciPy), at most 300 steps per start |
| Starts | **10**, with angles drawn uniformly from [0, π] |
| Random seed | 7, so the same input always gives exactly the same result |
| Circuit | built **once** with symbolic angles (`ParameterVector`); each evaluation only fills in numbers |

`evaluations` counts every expected-cost evaluation over all 10 starts.

**Repeatable, but the order of the provinces matters.** Every step is deterministic: the
matrix U, the probabilities and the expected cost are identical, bit for bit, across
separate runs. Listing the same provinces in a different order gives each province
different qubits. The problem is equivalent, but the optimiser takes a different path,
so the evaluation count and the last digits of the probabilities change:

| Same 3 provinces, in the order | Evaluations | P(optimal) |
|---|---|---|
| Siem Reap, Battambang, Kampot (this document) | 1,885 | 96.93% |
| Battambang, Kampot, Siem Reap (the web app, which uses the table's order) | 1,861 | 96.91% |

**Frames.** Every time the best start improves the expected cost, a frame is saved for
the web app's animation:

```python
{
    "stage": "qaoa",
    "label": "QAOA improvement 195/195 (p=2)",
    "tour_prob": [0.9693, 0.0005, 0.0256],   # tours A, C, B, in unique_tours(k) order
    "invalid_prob": 0.0046,
    "expected_cost": 0.167,
    "p_optimal": 0.9693,
    "p_valid": 0.9954,
    "approximation_ratio": 0.9994,
}
```

The web app shows Grover's 8 frames first, then these.

**The answer** is the most likely valid route in the final state. It is returned as the
shared `RouteResult` (see [`frames.py`](../src/frames.py)).

---

## 5. Measuring the result

`measure` gives three numbers for a probability distribution:

| Number | Meaning | Perfect |
|---|---|---|
| **P(optimal)** | probability of measuring a shortest route (both directions count) | 1 |
| **P(valid)** | probability of measuring any real route | 1 |
| **Approximation ratio** | shortest km ÷ average km of the *valid* outcomes | 1 |

The approximation ratio **ignores invalid outcomes**, so it must be read together with
P(valid). For example, standard QAOA at p = 2 has a ratio of 0.98, but only 5.4% of its
outcomes are routes at all.

---

## 6. Results for k = 3

All rows use the example from §1. "Grover alone" is the starting state before QAOA.

| Method | p | P(optimal) | P(valid) | Approx. ratio | Evaluations | Time |
|---|---|---|---|---|---|---|
| Grover alone | – | 33.2% | 99.7% | – | – | – |
| **GM-QAOA** | 1 | 92.8% | 99.4% | 0.9988 | 2,744 | 80 s |
| **GM-QAOA** | **2** | **96.9%** | **99.5%** | **0.9994** | 1,885 | 95 s |
| Standard QAOA | 1 | 4.1% | 11.0% | 0.9002 | 810 | 4 s |
| Standard QAOA | 2 | 2.7% | 5.4% | 0.9833 | 553 | 4 s |

Times are from one run on the development laptop and vary between runs; the other
numbers do not (see §4). Every run returned the shortest tour (1039.1 km) as its most
likely route.

**Final tour probabilities, GM-QAOA, p = 2:**

| Tour | Length | After Grover | After GM-QAOA |
|---|---|---|---|
| A | 1039.1 km | 33.23% | **96.93%** |
| B | 1054.5 km | 33.23% | 2.56% |
| C | 1452.9 km | 33.23% | 0.05% |
| invalid | – | 0.32% | 0.46% |

### What these percentages mean, and why they are not 100%

Each percentage is the **probability of measuring** that tour (a route and its reverse
together) or an invalid bitstring. They come from an **exact, noise-free simulator**, so
they are the best GM-QAOA itself reaches with these settings. Noise is studied separately,
in the noise stage. The reasons are different for each row:

**Tour A, 96.93%: QAOA is an approximate algorithm.** With p layers, QAOA can only move
the probability so far: p = 1 reached **92.8%** and p = 2 reaches **96.9%**. More layers
come closer to 100% but add angles to optimise and time. The angles are the best that
COBYLA found from 10 random starts, not a proven optimum.

**Tour B, 2.56%: it is almost as short as A.** B is 1054.5 km and A is 1039.1 km, only
15.4 km (1.5%) apart. In the scaled cost, A costs 0 and B costs 1, while C costs 26.9.
The cost layer marks tours by this cost (phase = γ × cost), so A and B get almost the same
phase, and the mixer can hardly separate them. So B keeps most of the leftover
probability.

**Tour C, 0.05%: it is much longer.** C is 414 km longer than A (scaled cost 26.9), so
its phase differs strongly and QAOA pushes it out almost entirely.

**Invalid bitstrings, 0.46%: inherited from Grover.** The mixer is built around Grover's
state, which already holds 0.32% invalid ([grover.md §4](grover.md#4-building-and-simulating)).
QAOA can only move probability through that state, so the invalid part stays close to
Grover's 0.32%. Here it grows slightly, to 0.46%, while QAOA reshuffles the tours.

**The optimiser's view.** COBYLA minimises the expected cost, and each leftover adds
probability × cost to it. The final expected cost of **0.167** splits exactly as:

| Leftover | Probability | × cost | = share of the expected cost |
|---|---|---|---|
| Tour B | 2.56% | 1 | 0.026 |
| Tour C | 0.05% | 26.9 | 0.013 |
| Invalid | 0.46% | 27.9 | **0.128** |
| **Total** | | | **0.167** |

Most of what remains is the invalid part, which comes from Grover's state and which
QAOA can barely change. Tour B weighs little in the cost, because each percent of B costs only 1, so the
optimiser has little pressure to push it lower.

**What the numbers show:**

- **GM-QAOA keeps almost all probability on valid routes** (99.4–99.5%), as the mixer is
  designed to do, and moves it onto the shortest tour.
- **Standard QAOA spreads most probability over invalid bitstrings** (89–95% of
  outcomes are not routes), because its mixer moves probability between all 512
  bitstrings.
- **Standard QAOA is less valid at p = 2 than at p = 1.** The optimiser minimises
  `outcome_costs`, in which an invalid bitstring (27.9) costs only slightly more than the
  worst route (26.9), so it has little reason to avoid invalid outcomes.
- **GM-QAOA needs more time per evaluation**, because it applies the 512 × 512 matrix U
  five times, and more evaluations, because COBYLA keeps finding small improvements.

---

## 7. Number of provinces: what works

**The code works for any k.** Every function takes the number of provinces as a
parameter, and the web app passes the real number. Both versions are limited to
**k ≤ 3** by `MAX_K = 3`.

Runs with p = 2 (Siem Reap, then Battambang, then Kampot added):

| k | Qubits | Standard: P(optimal) | Standard: P(valid) | GM-QAOA: P(optimal) | GM-QAOA: P(valid) |
|---|---|---|---|---|---|
| 1 | 1 | 100% | 100% | 100% | 100% |
| 2 | 4 | 78.5% | 78.5% | 96.8% | 96.8% |
| 3 | 9 | 2.7% | 5.4% | 96.9% | 99.5% |

(For k = 2 both routes are the same tour driven both ways, so every valid route is
optimal.)

**Why k ≤ 3:**

- **GM-QAOA, k = 4:** U as one matrix would be 2¹⁶ × 2¹⁶ entries, about **64 GB**.
- **Standard QAOA, k = 4:** would take about 5 minutes (one evaluation took 0.39 s, and a
  run needs about 800). It is kept at k ≤ 3 so that it can always be compared with
  GM-QAOA on the same k.

The web app lets the user choose any provinces. It runs GM-QAOA when at most 3 are
chosen, and otherwise explains how many qubits it would need.

---

## 8. Hardware cost

> **To be completed in the noise and fake-device stage.**

Points to handle in that stage:

- `run_gm_qaoa` uses U as **one 512 × 512 matrix** (`as_one_gate`). That is fast to
  simulate, but real hardware needs gates, so the hardware version must use the Grover
  circuit gate by gate (see [grover.md §5](grover.md#5-hardware-cost)).
- The cost layer's 30 CP gates connect qubits that are far apart on a real chip, so the
  transpiler will add SWAP gates.
- Real devices only return measured samples, so the expected cost must be estimated from
  **shots** instead of the exact `Statevector`.

---

## 9. Why we built it this way

### GM-QAOA as the main method

The route rules (each province once, one province per stop) are hard constraints.
Standard QAOA only discourages breaking them through penalties, and §6 shows most of
its probability ends up on invalid bitstrings. The Grover mixer (Bärtschi & Eidenbenz,
2020) builds the constraints into the mixer, so the search stays among valid routes.
Grover's stage provides the state preparation U that this mixer needs.

### Keeping standard QAOA

It is the control experiment. Both versions share the cost layer, optimiser, p and seed,
so the comparison in §6 isolates the effect of the start state and mixer.

### Scaling the cost to best = 0, gap = 1

The angles multiply the cost (phase = γ × cost). With raw kilometres, a useful γ would
depend on whether a scenario's tours are 100 km or 1000 km apart. After scaling, the same
starting range [0, π] works for every scenario.

### The smallest penalty that works

The penalty is `worst / 2 + gap`, just large enough to put every invalid bitstring above
every route (§2.2). Larger penalties give larger phase angles in the cost layer. The
phases then wrap around 2π for smaller changes in γ, which tends to make the expected
cost more uneven and the optimisation harder.

### Separate costs for the circuit and the optimiser

See §2.3. The circuit needs a qubit formula (the QUBO). The optimiser works best with
costs on the same scale as the differences between tours.

### Exact probabilities

As in the Grover stage, the aim here is to show how the algorithm moves probability, so
the numbers should be exact and the same on every run. Shots belong to the hardware
stage (§8).

### COBYLA with 10 random starts

COBYLA needs no gradients and works well with a handful of parameters (2p = 4 here).
QAOA's expected cost has several local minima, so several random starts make it more
likely to find a good one. The seed makes the result repeatable.

### U as one matrix

U is applied 2p + 1 times in every one of about 2,000 evaluations. Computing its matrix
once is much faster than simulating Grover's circuit each time. The cost is memory,
which is what limits GM-QAOA to k ≤ 3 (§7).

### p = 2 in the web app

p = 2 reached 96.9% against 92.8% for p = 1, in a similar time. More layers mean more
angles to optimise and a longer wait on the web page.

---

## 10. Using the code

```python
from src import data
from src.quantum import qaoa

chosen = [data.START, "Siem Reap", "Battambang", "Kampot"]
table = data.distance_matrix().loc[chosen, chosen]   # (k+1) x (k+1), start first
k, p = 3, 2

result = qaoa.run_gm_qaoa(table, k, p)        # or qaoa.run_standard_qaoa(table, k, p)
result["best_route"]                          # ['Phnom Penh', 'Siem Reap', 'Battambang', 'Kampot', 'Phnom Penh']
result["best_cost_km"]                        # 1039.055
result["frames"][-1]["p_optimal"]             # 0.9693...
qaoa.print_report(result)                     # one-line summary
```

`python -m src.quantum.qaoa` runs both versions on this example and prints their reports.

---

## 11. References

- E. Farhi, J. Goldstone and S. Gutmann, "A Quantum Approximate Optimization Algorithm",
  2014. arXiv:1411.4028.
- A. Bärtschi and S. Eidenbenz, "Grover Mixers for QAOA: Shifting Complexity from Mixer
  Design to State Preparation", *IEEE International Conference on Quantum Computing and
  Engineering (QCE)*, 2020. arXiv:2006.00354.
- S. Hadfield et al., "From the Quantum Approximate Optimization Algorithm to a Quantum
  Alternating Operator Ansatz", *Algorithms* 12(2):34, 2019.
- A. Lucas, "Ising formulations of many NP problems", *Frontiers in Physics* 2:5, 2014.
- M. J. D. Powell, "A direct search optimization method that models the objective and
  constraint functions by linear interpolation", *Advances in Optimization and Numerical
  Analysis*, 1994 (COBYLA).
