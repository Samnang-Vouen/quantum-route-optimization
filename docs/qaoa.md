# Stage 2: QAOA with the Grover mixer

Code: [`src/quantum/qaoa.py`](../src/quantum/qaoa.py)

Stage 1 ([Grover](grover.md)) gives a state in which every valid route is equally
likely. This stage, the **Quantum Approximate Optimisation Algorithm (QAOA)**, moves
that probability onto the **shortest** route. It is the first quantum stage that uses
the distances.

The method is **GM-QAOA**, QAOA with the Grover mixer (Bärtschi & Eidenbenz, 2020): it
starts from Grover's state and mixes with a reflection about that state, so the search
stays (almost) among valid routes. It is the method used by the project and the web app.

Every example uses **k = 3**: Phnom Penh → {Siem Reap, Battambang, Kampot} → Phnom
Penh, nine route qubits, **p = 2** layers (as in the web app). Every number comes from
running the code. The circuit images are drawn from the code by
[`make_qaoa_images.py`](make_qaoa_images.py); run `python docs/make_qaoa_images.py`
to redraw them after changing `src/quantum/qaoa.py` or `src/quantum/grover.py`.

**Nothing in this stage uses the answer.** The cost is scaled by a number taken from
the distance table alone (§2.1), and the optimiser only sees measured shots (§4). The
shortest tour is used only afterwards, to *report* how well QAOA did (§5).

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

Road distances (km) from [`data.py`](../src/data.py), including the short straight gap
between each capital and its nearest main road:

| | Phnom Penh | Siem Reap | Battambang | Kampot |
|---|---|---|---|---|
| **Phnom Penh** | 0 | 315.6 | 289.9 | 147.9 |
| **Siem Reap** | 315.6 | 0 | 173.1 | 444.9 |
| **Battambang** | 289.9 | 173.1 | 0 | 403.9 |
| **Kampot** | 147.9 | 444.9 | 403.9 | 0 |

The 3! = 6 routes form 3 tours, because a route and its reverse have the same length:

| Tour | Routes (order, see [grover.md §1](grover.md#1-how-a-route-becomes-qubits)) | Length | Scaled cost |
|---|---|---|---|
| **A, shortest** | Siem Reap → Battambang → Kampot, (0,1,2), and its reverse (2,1,0) | **1040.4 km** | **2.338** |
| B | Battambang → Siem Reap → Kampot, (1,0,2), and its reverse (2,0,1) | 1055.8 km | 2.373 |
| C | Siem Reap → Kampot → Battambang, (0,2,1), and its reverse (1,2,0) | 1454.2 km | 3.269 |

The "scaled cost" column is explained in the next section. After Grover, each tour has
probability 33.2% (and 0.3% sits on invalid bitstrings). QAOA's job is to push tour A
towards 100%. A and B are only 15.4 km (1.5%) apart, which makes this a hard example.

---

## 2. The cost function

### 2.1 Scaling: units of the longest leg

All costs are in units of the **longest single leg** in the distance table (`_scale`):

$$
\text{scaled cost} = \frac{\text{km}}{\text{unit}}
\qquad \text{unit} = \max_{a,b} D_{a,b} = 444.9 \text{ km (Siem Reap–Kampot)}
$$

The unit comes from the table alone, so it is known before any route is. (An earlier
version scaled so that the best tour cost 0 and the next one 1. That needed the best and
second-best tour lengths, which only brute force gives, so it was replaced.)

The price of a fair unit is that the right size of the angle γ now depends on the trip:
here tours A and B differ by only 0.035 units. The optimiser finds the right size by
searching γ on a log scale (§4).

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

**How large is the penalty?** No round trip can be longer than k + 1 legs of the
longest length, so `bound = (k + 1) × unit` (1779.7 km here) is more than any route.
`penalty = bound / 2 + unit` (1334.8 km, **3.0 units**). A bitstring that is not a route
breaks at least two lines: if one row has the wrong number of 1s, the total count of 1s
is wrong, so a column (or another row) must be wrong too. The distance terms are never
negative, so any invalid bitstring costs at least $2 \times \text{penalty} =
\text{bound} + 2\,\text{unit}$: more than every real route. Again, nothing here needs
the routes.

**Checked on all 512 bitstrings:**

- for the 6 valid routes, the QUBO equals km ÷ unit (largest difference 2 × 10⁻¹⁵);
- the cheapest invalid bitstring costs **6.98**, above the most expensive route
  (**3.27**).

For k = 3 the QUBO has **9 linear terms** (one per qubit), **30 quadratic terms** (12 for
distances, 18 for penalties) and a constant of 18.0 (6 lines × 3.0).

### 2.3 Two cost functions, for two jobs

| Function | Used by | Valid route | Invalid bitstring |
|---|---|---|---|
| `cost_terms` (the QUBO) | the **circuit** (cost layer) | km ÷ unit | 6.98 or more, via the penalties |
| `outcome_costs` | the **optimiser** (scores each shot) | km ÷ unit | always **5.0** (bound ÷ unit + 1) |

The circuit needs a formula over the qubits, so it uses the QUBO. The optimiser scores
each measured bitstring on its own, as a real device's software would: it evaluates the
QUBO for a valid route, and gives every invalid bitstring one fixed cost. If it used the
large penalties, the few shots on invalid bitstrings would add more to the expected
cost than the differences between tours, and the optimiser would chase the penalties
instead of the shortest tour. `outcome_costs` checks validity with the same row/column
rule as the oracle (`grover.valid_mask`), so it does not list the routes either.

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

For k = 3 that is **9 P + 30 CP** gates, on the nine route qubits only. The pictures
below show the real gates, split into three groups so they stay readable. The angles are
rounded to one decimal place in the pictures only.

**Single-qubit gates** (route-length terms for the first and last stop, plus the
penalties' linear part) and the global phase:

![Cost layer: single-qubit P gates](images/qaoa/cost_layer_single.png)

For example, q0 is "Siem Reap first". Its coefficient is the 315.6 km from Phnom Penh in
units (315.6 / 444.9 = 0.709), minus two penalties (2 × 3.0 = 6.0): 0.709 − 6.0 =
−5.29. The gate angle is −γ × (−5.29) = **5.29γ**.

**Distance gates** link two provinces at consecutive positions. Their angle is the
distance in units: Siem Reap–Battambang 173.1 / 444.9 = **0.39**, Siem Reap–Kampot
**1.0**, Battambang–Kampot **0.91**.

![Cost layer: CP gates for distances](images/qaoa/cost_layer_distance.png)

**Penalty gates** link two qubits in the same row (q0–q1, q0–q2, …) or the same column
(q0–q3, q0–q6, …). Their angle is 2 × penalty = **6.0**.

![Cost layer: CP gates for penalties](images/qaoa/cost_layer_penalty.png)

The cost layer **does not change any probability**. A phase changes the sign or angle of
an amplitude, not its size. The mixer turns these phase differences into probability
differences, just as Grover's diffuser does with the oracle's sign flips.

### 3.2 The Grover mixer

`grover_mixer(beta, U, k)` applies

$$
M(\beta) = I - \left(1 - e^{-i\beta}\right) |\psi_0\rangle\langle\psi_0|,
\qquad |\psi_0\rangle = U|0\ldots0\rangle = \text{Grover's state}
$$

It is built in three steps:

1. **U†** turns $|\psi_0\rangle$ back into `|0…0⟩` (route qubits and helpers);
2. **a phase $e^{-i\beta}$ on `|000000000⟩` only**: X on every route qubit makes it
   `|111111111⟩`, a multi-controlled phase `mcp(−β)` acts on that state alone, and X
   turns it back. The helpers are `|0⟩` at this point anyway, so the phase only needs
   to look at the nine route qubits;
3. **U** turns `|0…0⟩` into $|\psi_0\rangle$ again.

![The Grover mixer](images/qaoa/grover_mixer.png)

**What it does.** $M(\beta)$ changes only the part of the state that lies along
$|\psi_0\rangle$: it only ever adds a multiple of $|\psi_0\rangle$. Grover's state is
**almost** all valid routes (99.7% for k = 3, 94.5% for k = 2), so the mixer moves
probability between valid routes, and the small invalid part of $|\psi_0\rangle$ comes
along with it. With β = π it becomes $I - 2|\psi_0\rangle\langle\psi_0|$, a reflection
about Grover's state: up to an overall sign, this is the Grover diffuser with
$|\psi_0\rangle$ in place of the uniform state.

**Checked:** for k = 1, 2, 3 and β ∈ {0, 0.3, 1.7, π, 5}, the mixer circuit (helpers
included) acts on a random state exactly as the formula above, and leaves the helpers
in `|0⟩`. The largest difference was 1.7 × 10⁻¹⁴ (rounding).

### 3.3 The whole GM-QAOA circuit

`gm_qaoa_circuit(params, p, U, distances, k)`: Grover's state, then p rounds of cost
layer and Grover mixer. It has as many qubits as U: 15 for the real Grover circuit.

![GM-QAOA with p = 2](images/qaoa/gm_qaoa_overview.png)

U appears **2p + 1 = 5 times** (once at the start, and U† and U in each mixer).
Simulating Grover's 15-qubit circuit 5 times for every evaluation would be slow, so
`run_gm_qaoa` uses `route_gate(k)`: Grover's action on the nine route qubits as **one
512 × 512 matrix**. `grover.route_unitary` builds it with NumPy from the same
row/column rule as the oracle, and it is checked against the real circuit: same state,
helpers back to `|0⟩`. A real device runs the full circuit instead ([noise.md](noise.md)).

**For k = 4, no matrix at all.** U on 16 route qubits would be a 65,536 × 65,536
matrix, about 64 GB. But GM-QAOA never needs U itself, only Grover's **state**
$|\psi_0\rangle$: it is the start, and the mixer is $I - (1 - e^{-i\beta})
|\psi_0\rangle\langle\psi_0|$. So for k = 4, `state_simulator` works on vectors of 65,536
numbers: $|\psi_0\rangle$ from `grover.grover_state` (no matrix), the cost layer as a
phase $e^{-i\gamma C(x)}$ on each amplitude, and the mixer with the formula above. For
k = 3 it gives the same probabilities as the circuit (largest difference 3 × 10⁻¹⁵); the
code keeps the circuit simulation for k ≤ 3 (`MATRIX_MAX_K = 3`).

### 3.4 Helper qubits in QAOA

**QAOA's own layers need no helpers.**

- **Cost layer.** The cost is a QUBO: every term involves at most **two** qubits
  (§2.2). A phase that depends on two qubits is one `CP` gate, and on one qubit one `P`
  gate, acting directly on the route qubits. There is no yes/no test whose answer has to
  be stored, so nothing needs a helper. (Grover's oracle is different: its rule joins
  six tests of three qubits each with AND, and those answers must be stored somewhere;
  see [grover.md §2.1](grover.md#21-the-oracle-mark-the-valid-routes).)
- **The mixer's own phase.** The phase $e^{-i\beta}$ on `|000000000⟩` is one
  multi-controlled phase on the nine route qubits.

**GM-QAOA still has the 6 helpers, because it reuses Grover's circuit.** U is used 2p + 1
= 5 times: at the start, and as U† and U inside every mixer (§3.2). U contains Grover's
oracle, and the oracle uses the helpers, so wherever U goes, the helpers go too. That is
why the whole circuit has 15 qubits, not 9
([grover_qaoa_connection.md §3](grover_qaoa_connection.md#3-the-circuit-where-u-appears)).

**What the mixer relies on: U leaves the helpers clean.** Grover's oracle resets every
helper to `|0⟩`, so after U, and after U†, the helpers are `|0⟩` again. That gives two
things:

- **The mixer formula holds.** U really prepares $|\psi_0\rangle$ on the route qubits with
  the helpers in `|0⟩`, so $U\,P_0(\beta)\,U^\dagger = I - (1 - e^{-i\beta})
  |\psi_0\rangle\langle\psi_0|$ (checked to 1.7 × 10⁻¹⁴, §3.2). If U left results in the
  helpers, they would be entangled with the routes, and the mixer would no longer be a
  clean rotation about Grover's state.
- **The phase only needs the route qubits.** Between U† and U the helpers are known to be
  `|0⟩`, so the phase on "all zero" does not need to check them: a smaller gate.

The helpers are never measured: they end in `|0⟩`, and only the nine route qubits carry
the answer.

**What they cost.** On a device, 15 qubits instead of 9. In the simulation, nothing:
`route_gate` applies U's effect on the route qubits as a matrix, which is exactly right
*because* the helpers always come back to `|0⟩`. Under noise they do cost something:
a 15-qubit noisy state is too large to simulate, so [noise.md](noise.md) estimates
GM-QAOA for k = 3 instead.

---

## 4. Finding the angles

`_optimise` searches for the angles $(\gamma_1, \ldots, \gamma_p, \beta_1, \ldots,
\beta_p)$ that minimise the **expected cost**:

$$
\langle C \rangle = \sum_x P(x) \cdot \text{outcome\_cost}(x)
$$

| Setting | Value |
|---|---|
| What the optimiser sees | **1,000 measured shots per evaluation** (`TRAIN_SHOTS`), sampled from the circuit's probabilities, as on a real device |
| Optimiser | **COBYLA** (SciPy), at most 300 steps per start |
| Starts | **20** (`STARTS`) |
| γ | optimised as log γ; starts spread from **0.3 to 300** on a log scale (`GAMMA_RANGE`) |
| β | starts drawn uniformly from [0, π] |
| Random seeds | 7 for the starts, 8 for the shots, so the same input always gives exactly the same result |
| Circuit | built **once** with symbolic angles (`ParameterVector`); each evaluation only fills in numbers |

`evaluations` counts every expected-cost evaluation over all 20 starts.

**Why γ on a log scale.** With the cost in units of the longest leg, the γ that
separates the tours depends on how far apart they are, from about 1 (tours hundreds of
km apart) to several hundred (tours a few km apart). For this example the optimiser
ended at γ₁ ≈ **638**, γ₂ ≈ 1.29: a very large first angle to separate A from B (0.035
units apart), and a small second one. A search on a straight [0, π] range would never
reach 638.

**Repeatable, but the order of the provinces matters.** Every step is deterministic
(the shots come from a seeded generator). Listing the same provinces in a different
order gives each province different qubits. The problem is equivalent, but the
optimiser takes a different path:

| Same 3 provinces, in the order | Evaluations | P(optimal) |
|---|---|---|
| Siem Reap, Battambang, Kampot (this document) | 818 | 94.96% |
| Battambang, Kampot, Siem Reap (the web app, which uses the table's order) | 799 | 93.48% |

**Frames.** Every time the best start improves the expected cost (as measured from its
shots), a frame is saved for the web app's animation. Its probabilities are exact, for
the charts:

```python
{
    "stage": "qaoa",
    "label": "QAOA improvement 8/8 (p=2)",
    "tour_prob": [0.9496, 0.0075, 0.0380],   # tours A, C, B, in unique_tours(k) order
    "invalid_prob": 0.0050,
    "expected_cost": 2.346,                  # from the 1,000 shots, as the optimiser saw it
    "p_optimal": 0.9496,
    "p_valid": 0.9950,
    "approximation_ratio": 0.9965,
}
```

The web app shows Grover's 8 frames first, then these.

**The answer** is the most likely valid route in the final state. It is returned as the
shared `RouteResult` (see [`frames.py`](../src/frames.py)), together with `angles`, the
best $[\gamma_1, \ldots, \gamma_p, \beta_1, \ldots, \beta_p]$, so the same circuit can be
rebuilt and run with noise ([noise.md](noise.md)).

---

## 5. Measuring the result

`measure` gives three numbers for a probability distribution:

| Number | Meaning | Perfect |
|---|---|---|
| **P(optimal)** | probability of measuring a shortest route (both directions count) | 1 |
| **P(valid)** | probability of measuring any real route | 1 |
| **Approximation ratio** | shortest km ÷ average km of the *valid* outcomes | 1 |

These are for reporting only: they use the shortest tour, which the algorithm itself
never sees. The approximation ratio **ignores invalid outcomes**, so it must be read
together with P(valid): a method that rarely measures a route at all could still have
a ratio close to 1. GM-QAOA's P(valid) stays above 99%, so here the two agree.

---

## 6. Results for k = 3

All rows use the example from §1. "Grover alone" is the starting state before QAOA.

| Method | p | P(optimal) | P(valid) | Approx. ratio | Evaluations | Time |
|---|---|---|---|---|---|---|
| Grover alone | – | 33.2% | 99.7% | – | – | – |
| **GM-QAOA** | 1 | 51.2% | 99.4% | 0.9923 | 615 | 5 s |
| **GM-QAOA** | **2** | **95.0%** | **99.5%** | **0.9965** | 818 | 15 s |

Times are from one run on the development laptop and vary between runs; the other
numbers do not (see §4). Every run returned the shortest tour (1040.4 km) as its most
likely route.

**Final tour probabilities, GM-QAOA, p = 2:**

| Tour | Length | After Grover | After GM-QAOA |
|---|---|---|---|
| A | 1040.4 km | 33.23% | **94.96%** |
| B | 1055.8 km | 33.23% | 3.80% |
| C | 1454.2 km | 33.23% | 0.75% |
| invalid | – | 0.32% | 0.50% |

### What these percentages mean, and why they are not 100%

Each percentage is the **probability of measuring** that tour (a route and its reverse
together) or an invalid bitstring. They come from an **exact, noise-free simulator**
(the optimiser was trained on shots, but the final probabilities are read exactly), so
they are the best GM-QAOA itself reaches with these settings. Noise is studied
separately, in [noise.md](noise.md). The reasons are different for each row:

**Tour A, 94.96%: QAOA is an approximate algorithm.** With p layers, QAOA can only move
the probability so far: p = 1 reached **51.2%** and p = 2 reaches **95.0%**. More layers
come closer to 100% but add angles to optimise and time. The angles are the best that
COBYLA found from 20 random starts, each scored with only 1,000 shots, not a proven
optimum.

**Tour B, 3.80%: it is almost as short as A.** B is 1055.8 km and A is 1040.4 km, only
15.4 km (1.5%) apart: 2.373 against 2.338 units. The cost layer marks tours by this cost
(phase = γ × cost), so A and B only get different phases when γ is very large, and the
mixer can hardly separate them. So B keeps most of the leftover probability.

**Tour C, 0.75%: it is much longer.** C is 414 km longer than A (0.93 units), so its
phase differs strongly and QAOA pushes it out almost entirely.

**Invalid bitstrings, 0.50%: inherited from Grover.** The mixer is built around Grover's
state, which already holds 0.32% invalid ([grover.md §4](grover.md#4-building-and-simulating)).
QAOA can only move probability through that state, so the invalid part stays close to
Grover's 0.32%. Here it grows slightly, to 0.50%, while QAOA reshuffles the tours.

**The optimiser's view.** COBYLA minimises the expected cost. Even a perfect answer
costs 2.338 (tour A's length in units), so what matters is the **excess** above that.
With the exact final probabilities the expected cost is 2.360, an excess of **0.0216**:

| Leftover | Probability | × extra cost over A | = share of the excess |
|---|---|---|---|
| Tour B | 3.80% | 0.035 | 0.0013 |
| Tour C | 0.75% | 0.931 | 0.0070 |
| Invalid | 0.50% | 2.662 | **0.0133** |
| **Total** | | | **0.0216** |

Most of what remains is the invalid part, which comes from Grover's state and which
QAOA can barely change. Tour B weighs very little, because each percent of B costs only
0.035 more than A. Its pull is also smaller than the noise of 1,000 shots, so the
optimiser has little pressure to push it lower.

**What the numbers show:**

- **GM-QAOA keeps almost all probability on valid routes** (99.4–99.5%), as the mixer is
  designed to do, and moves it onto the shortest tour.
- **p = 2 matters a lot here.** With A and B so close, one layer cannot both separate
  them (a large γ) and keep the longer tour C down; two layers can (γ₁ ≈ 638,
  γ₂ ≈ 1.29).
- **GM-QAOA needs more time per evaluation**, because it applies the 512 × 512 matrix U
  five times.

**Over many trips.** On 10 random sets of 3 provinces (a separate test), GM-QAOA with
p = 2 put on average **90.1%** on the shortest tour when trained on shots (94.5% with
exact training). The weakest trips are the ones whose two best tours are only a few km
apart, as in this example.

---

## 7. Number of provinces: what works

**The code works for any k.** Every function takes the number of provinces as a
parameter, and the web app passes the real number. GM-QAOA is limited to **k ≤ 4** by
`MAX_K = 4`, and the web app lets users choose at most that many provinces
(`MAX_PROVINCES`), so GM-QAOA, and brute force as its classical reference, run on every
trip.

**Why not 5 or more.** k provinces need k² route qubits plus 2k helper qubits, and a
simulator stores 2ⁿ numbers for n qubits: 24 qubits (0.27 GB) for k = 4, 35 qubits
(550 GB) for k = 5, 48 qubits (4.5 million GB) for k = 6. Simulating only the route
qubits, k = 5 would fit in memory (2²⁵ numbers) but one training run of about 800 cost
evaluations would take hours to days. A real chip has enough qubits, but its noise
already erases k = 3 ([noise.md](noise.md)).

Runs with p = 2 (Siem Reap, then Battambang, then Kampot, then Kampong Cham added):

| k | Route qubits | Tours | GM-QAOA: P(optimal) | Random choice of a tour | GM-QAOA: P(valid) | Time |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | 99.8% | 100% | 99.8% | < 1 s |
| 2 | 4 | 1 | 98.6% | 100% | 98.6% | 2 s |
| 3 | 9 | 3 | **95.0%** | 33.3% | 99.5% | 15 s |
| 4 | 16 | 12 | **27.9%** | 8.3% | 99.9% | 2 s |

For k ≤ 2 there is only one tour (k = 2: the same route driven both ways), so every
valid route is optimal and there is **nothing to optimise**; the web app says so. Use
k = 3 or 4 to see QAOA choose between tours.

### k = 4: QAOA still finds the shortest route, with less confidence

With 4 provinces there are 24 routes, 12 tours. Two example trips, p = 2:

| Trip | Shortest tour | P(shortest) | Next tours | Most likely answer |
|---|---|---|---|---|
| Siem Reap, Battambang, Kampot, Kampong Cham | 1106.1 km | **27.9%** | 1121.5 km: 27.0%; 1237.2 km: 11.4% (×2) | 1106.1 km, the shortest ✅ |
| Kandal, Takeo, Prey Veng, Kampong Speu | 410.9 km | **39.7%** | another 410.9 km tour: 39.6%; 418.4 km: 1.9% | 410.9 km, the shortest ✅ |

- **The answer is right, but much less certain than for k = 3** (95.0%). QAOA moves the
  probability onto the **few shortest tours** and away from the long ones, but it cannot
  separate tours that are almost as short: 1106.1 and 1121.5 km get 27.9% and 27.0%.
  In the second trip two tours of 410.9 km together hold 79%.
- **More layers did not help here.** With p = 3 or 4, the first trip reached 26–37% on
  the shortest tour, but its most likely answer became the 1121.5 km tour. Each layer adds
  two angles, and with only 1,000 shots per evaluation the optimiser finds it harder to
  tune them. The web app keeps p = 2.
- **It is fast**, about 2 s, because the state-vector simulation (§3.3) works on 65,536
  numbers.

**Why k ≤ 4:** for k = 5 the state has 2²⁵ = 33.5 million amplitudes. Grover still takes
only 11 s and 2.4 GB ([grover.md §7](grover.md#7-number-of-provinces-what-works)), but
each QAOA cost evaluation takes 1.4 s, so one run of about 800 evaluations would take
about 18 minutes. That is too slow for the web app, so `MAX_K = 4`.

The web app lets the user choose any provinces. It runs GM-QAOA when at most 4 are
chosen, and otherwise explains how many qubits it would need.

---

## 8. Hardware cost

The matrix U is only a simulation shortcut. On a device, the circuit must use Grover's
circuit gate by gate, helpers included. Compiled for IBM's FakeFez chip
(`optimization_level=1`, seed 7), for this example:

| Circuit | Qubits | Two-qubit gates | One-qubit gates | Depth |
|---|---|---|---|---|
| Grover (U) | 15 | 15,038 | 49,778 | 24,103 |
| GM-QAOA, p = 2 | 15 | **78,432** | 257,641 | 124,451 |

GM-QAOA contains U five times, so it is about 5 × Grover's 15,038 two-qubit gates. The
cost layer's 30 CP gates connect qubits that are far apart on the chip, so the
transpiler adds SWAP gates.

With noise, GM-QAOA's output is random on any realistic device: on FakeFez, 0.39% on the
shortest tour, the same as random guessing. [noise.md](noise.md) has the full sweep.

---

## 9. Why we built it this way

### GM-QAOA as the main method

The route rules (each province once, one province per stop) are hard constraints. The
textbook QAOA mixer (RX on every qubit) moves probability between all 512 bitstrings and
only discourages invalid ones through the cost penalties, so most of its measurements
would not be routes at all. The Grover mixer (Bärtschi & Eidenbenz, 2020) builds the
constraints into the mixer, so the search stays (almost) among valid routes. Grover's
stage provides the state preparation U that this mixer needs.

### A unit from the distance table, and γ on a log scale

The angles multiply the cost (phase = γ × cost), so the cost needs a scale. The scale
must not come from the answer: the earlier version used the best and second-best tour
lengths, which only brute force gives. The longest leg is known from the table alone.
The cost of this fairness is that the useful γ now changes from trip to trip, so the
optimiser searches γ on a log scale with more starts.

On 10 random sets of 3 provinces, the average P(optimal) was:

| Scaling | Exact training | Training on 1,000 shots |
|---|---|---|
| best = 0, gap = 1 (uses the answer, removed) | 98.1% | 92.7% |
| longest leg, γ in [0, π], 10 starts | 64.4% | 57.8% |
| **longest leg, log γ from 0.3 to 300, 20 starts (used)** | **94.5%** | **90.1%** |

### The smallest penalty that works

The penalty is `bound / 2 + unit`, just large enough to put every invalid bitstring
above every route (§2.2). Larger penalties give larger phase angles in the cost layer.
The phases then wrap around 2π for smaller changes in γ, which tends to make the
expected cost more uneven and the optimisation harder.

### Separate costs for the circuit and the optimiser

See §2.3. The circuit needs a qubit formula (the QUBO). The optimiser works best with
costs on the same scale as the differences between tours.

### Shots in the training

A real device only returns measured bitstrings, so the optimiser only gets the expected
cost estimated from shots, never the exact one. Training on 1,000 sampled shots per
evaluation shows this honestly: the result is slightly worse (§9 table) and the
optimiser stops earlier, because it cannot see improvements smaller than the shot
noise. The charts still show exact probabilities, so the animation is not blurred by
sampling.

### COBYLA with 20 random starts

COBYLA needs no gradients, works well with a handful of parameters (2p = 4 here) and
copes with the noise of shot estimates. QAOA's expected cost has several local minima,
and the right γ can be anywhere from 0.3 to several hundred, so 20 random starts make
it much more likely to find a good one. The seeds make the result repeatable.

### U as one matrix

U is applied 2p + 1 times in every one of about 800 evaluations. A 512 × 512 matrix
built once with NumPy is much faster than simulating the 15-qubit circuit each time.
For k = 4 the matrix would need 64 GB, so the state-vector simulation takes over (§3.3).
What limits GM-QAOA to k ≤ 4 is time, not memory (§7).

### p = 2 in the web app

p = 2 reached 95.0% against 51.2% for p = 1 on this example, in about 15 s. More layers
mean more angles to optimise and a longer wait on the web page.

---

## 10. Using the code

```python
from src import data
from src.quantum import qaoa

chosen = [data.START, "Siem Reap", "Battambang", "Kampot"]
table = data.distance_matrix().loc[chosen, chosen]   # (k+1) x (k+1), start first
k, p = 3, 2

result = qaoa.run_gm_qaoa(table, k, p)
result["best_route"]                          # ['Phnom Penh', 'Siem Reap', 'Battambang', 'Kampot', 'Phnom Penh']
result["best_cost_km"]                        # 1040.4...
result["frames"][-1]["p_optimal"]             # 0.9495...
result["angles"]                              # [gamma_1, gamma_2, beta_1, beta_2]
qaoa.print_report(result)                     # one-line summary
```

`python -m src.quantum.qaoa` runs GM-QAOA on this example and prints its report.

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
