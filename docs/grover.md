# Stage 1: Grover search for valid routes

Code: [`src/quantum/grover.py`](../src/quantum/grover.py)

This is the first quantum stage of the project. It builds a quantum state in which
**almost all of the probability sits on valid routes, shared equally between them**.
Stage 2, QAOA ([`src/quantum/qaoa.py`](../src/quantum/qaoa.py)), starts from this state and moves the
probability towards the *shortest* route.

Grover does **not** look at distances. Its only job is to remove bitstrings that
are not routes at all.

**Grover is a part of GM-QAOA, not a separate algorithm in this project.** On its own it
does not solve the round-trip problem, because it ignores distances. GM-QAOA uses it
twice: to prepare its starting state, and inside every mixer
([grover_qaoa_connection.md](grover_qaoa_connection.md)). The web app therefore shows
only GM-QAOA as the quantum algorithm, with Grover as its stage 1, and compares only
GM-QAOA with the classical algorithms ([compare.md](compare.md)).

Every example in this document uses **k = 3** (three provinces to visit, nine
route qubits plus six helper qubits), and every number comes from running the code. The circuit images are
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

### How many routes and tours

**Routes: k!** Phnom Penh is fixed as the start and the end, so a route is only the
**order** of the k provinces: k choices for the 1st stop, k − 1 for the 2nd (one is
already used), …, 1 for the last:

$$
\text{routes} = k \times (k-1) \times \dots \times 1 = k!
$$

For k = 3: 3 × 2 × 1 = **6** (the table above). For k = 4: **24**.

**Tours: k! / 2.** The road distance from A to B equals the distance from B to A
(`distances.csv` is symmetric), so a route and the same route driven backwards have the
same length:

> Phnom Penh → Siem Reap → Battambang → Kampot → Phnom Penh, order (0, 1, 2)
> Phnom Penh → Kampot → Battambang → Siem Reap → Phnom Penh, order (2, 1, 0): the same tour, backwards

So the routes come in pairs, and each pair is one **tour**:

$$
\text{tours} = \frac{k!}{2} \qquad (k \ge 2)
$$

For k = 3: 6 ÷ 2 = **3**. For k = 4: 24 ÷ 2 = **12**. The two routes of a pair are
always different: a route equals its reverse only if it reads the same both ways, which
needs the first and last stop to be the same province, impossible with two or more
different provinces. (With k = 1 there is one route, so one tour.)

This is the standard count for the Travelling Salesman Problem: with **n** cities in
total, a symmetric problem has $(n-1)!/2$ different tours. Here n = k + 1 (Phnom Penh and
the k provinces), so $(n-1)!/2 = k!/2$.

| Provinces k | Routes k! | Tours k!/2 | Qubits k² | Bitstrings $2^{k^2}$ | Share of bitstrings that are routes |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 1 | 2 | 50% |
| 2 | 2 | 1 | 4 | 16 | 12.5% |
| 3 | 6 | **3** | 9 | 512 | 1.2% |
| 4 | 24 | **12** | 16 | 65,536 | 0.037% |
| 5 | 120 | 60 | 25 | 33,554,432 | 0.00036% |
| 6 | 720 | 360 | 36 | 68,719,476,736 | 0.000001% |

The last column is why Grover is needed: the routes (k!) are a tiny and quickly shrinking
fraction of all the qubit patterns ($2^{k^2}$).

**In the code**, `unique_tours(k)` lists them:

```python
[order for order in permutations(range(k)) if order <= order[::-1]]
```

`permutations(range(k))` gives all k! routes, and `order <= order[::-1]` keeps a route
only if it comes before its reverse in dictionary order: exactly one route of each
pair, so k!/2 tours. For k = 3 these are (0, 1, 2), (0, 2, 1) and (1, 0, 2).

**From the selected provinces to named tours.** The web app sorts the chosen provinces
into the distance table's order, so the same set always gets the same numbers (for
Battambang, Kampot and Siem Reap: 0, 1 and 2). `convert.tour_names` turns each order from
`unique_tours` into names, with Phnom Penh at both ends, and `qaoa.route_lengths` adds up
the legs of each route from the distance table. This list is only used to **label and
report** the results (the map, the tables, the chance of the shortest tour). The quantum
algorithm never uses it: the oracle checks the row/column rule (§2.1), and QAOA takes
each route's length from its cost formula ([qaoa.md §2.2](qaoa.md#22-the-cost-as-a-formula-over-the-qubits-qubo)).

### Bit order

Bitstrings are written the way Qiskit prints them: **qubit 0 is the rightmost
character**. So `int(bitstring, 2)` is the state's index in a Qiskit
`Statevector`, which is the "Index" column above.

### Functions

| Function | Does |
|---|---|
| `encode_route(order, k)` | order → bitstring, e.g. `encode_route((0, 1, 2), 3)` → `"100010001"` |
| `decode(bitstring, k)` | bitstring → order, or `None` if it is not a valid route |
| `unique_tours(k)` | one order per tour. A route and its reverse have the same length because the distance matrix is symmetric, so they count as one tour: k!/2 tours, 3 for k = 3 (see above). |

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

The oracle **checks the rule** from §1 instead of knowing the routes: a bitstring is
a route exactly when each of the 2k **lines** of the grid (k rows, k columns) holds
exactly one 1. It never lists the routes, so it can be built for any k without first
solving the problem classically.

#### Helper qubits

The circuit has **2k helper qubits** after the k² route qubits, one per line. For
k = 3 that is q9–q14:

| Helper | Line it checks | Qubits in the line |
|---|---|---|
| q9 | row 1: Siem Reap at each stop | q0, q1, q2 |
| q10 | row 2: Battambang | q3, q4, q5 |
| q11 | row 3: Kampot | q6, q7, q8 |
| q12 | stop 1: every province at t = 0 | q0, q3, q6 |
| q13 | stop 2 | q1, q4, q7 |
| q14 | stop 3 | q2, q5, q8 |

Helpers start in `|0⟩` and the oracle always returns them to `|0⟩`, so they never
need to be measured and the route qubits keep their meaning.

#### Why the oracle needs helper qubits

The rule "this bitstring is a route" is **six small tests joined by AND**: row 1 has
exactly one 1, **and** row 2 does, … **and** stop 3 does. The oracle must flip the sign
only when all six pass. There are two ways to build that:

1. **Without helpers: list the answers.** A multi-controlled Z can only ask "are these
   qubits exactly this pattern?". To flip every route, you need one such gate per route,
   so you must know all k! routes in advance. That is the same work as solving the
   problem by brute force, and the circuit grows like k! (24 blocks for k = 4, 120 for
   k = 5).
2. **With helpers: test the rule.** Each test only looks at the k qubits of one line,
   so it is small. But a quantum circuit cannot keep a test's yes/no answer "in
   memory": every result has to be stored in a qubit. The helper qubit is that memory.
   Once the six answers sit in six helpers, **one** multi-controlled Z on the helpers
   computes the AND and flips the sign.

So the helpers are what let the oracle check the **rule** instead of knowing the
**answers**. This is the usual way to build an oracle for a problem with constraints:
compute each constraint into its own helper (also called an *ancilla* qubit), act on
the helpers, then clean up.

#### Why the helpers must be reset

After the sign flip, the helpers still hold the six test results, and those results
depend on the route qubits: the two are **entangled**. If the helpers stayed like that,
the diffuser, which only acts on the route qubits, could no longer make the valid
routes interfere, and Grover would stop working. Running the six checks a second time
flips every helper back to `|0⟩` (each check is its own inverse), which removes the
entanglement and leaves only the sign flip. This is called **uncomputing**.

Measured for k = 3, P(valid) after each iteration:

| Iteration | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Helpers reset (the real oracle) | 10.2% | 26.6% | 47.4% | 68.6% | 86.4% | 97.4% | **99.7%** |
| Helpers **not** reset | 1.2% | 9.5% | 10.2% | 24.6% | 25.6% | 40.2% | **42.4%** |

Without the reset, the first iteration gains nothing at all (1.2% is where it started),
and after 7 iterations only 42.4% of the measurements are routes.

> **Note: what the original papers say about helper qubits**
>
> Grover's oracle and his diffusion step both need a gate conditioned on all n qubits:
> a multi-controlled Z (or NOT). In Grover's paper the diffusion step is $D = WRW$,
> where $R$ changes the phase of one single state; acting on one state out of $2^n$ means
> a gate that looks at all n qubits. In this project those are the `mcp` gates in the
> oracle and the diffuser (§2.1, §2.2).
>
> **Barenco et al. (1995)** show that one helper qubit makes such a gate much cheaper:
> "the time required for our implementation can be reduced from Θ(m²) to Θ(m) merely by
> the introduction of one bit for workspace" (Section 2). The linear construction is
> Corollary 7.4 in Section 7.1: on an n-bit network, an (n−2)-controlled NOT, that is,
> with one extra bit beyond the gate's own, takes 8(n − 5) Toffoli gates. Without the
> extra bit, the general n-bit gate needs Θ(n²) basic operations (Corollary 7.6,
> Section 7.2). Section 7.1 also requires the helper bits to be returned to their
> starting state: "they are reset to their initial values after the operations of the
> gate".
>
> That is the same condition as in **Grover (1996), Section 3**: the phase rotation must
> be done "so that no trace of the state of the system be left after this operation (so
> as to ensure that paths leading to the same final state were indistinguishable and
> could interfere)". Section 7 repeats it: the algorithm "must be arranged so as not to
> leave any trace of the path followed … or else the system would not undergo quantum
> mechanical interference". The table above shows exactly this: when the helpers keep a
> trace of the route (no reset), the routes stop interfering and Grover fails.
>
> Two precise points, so the note is not over-read:
>
> - **Two reasons for helpers.** Barenco's reason is *cost*: a helper makes a
>   multi-controlled gate cheaper. This project's main reason is *what the oracle can
>   express*: the helpers store the six row and column tests, so the oracle checks the
>   rule instead of listing the routes. Both rely on the same condition: every helper
>   ends in its starting state.
> - **Who uses the helpers for the multi-controlled gates.** The code writes `mcp` and
>   `mcx` as single instructions, and Qiskit's transpiler chooses how to break them into
>   one- and two-qubit gates (§6, "Multi-controlled gates"). Barenco's result explains
>   why a helper *can* make them cheaper; this code does not hand the helpers to those
>   decompositions explicitly.

#### One check: "exactly one 1 in this line"

`line_check(line, flag, …)` flips the helper when exactly one qubit of its line is 1.
It uses one multi-controlled X per qubit of the line, "this one is 1 **and** the others
are 0":

![One check: helper q9 becomes 1 when exactly one of q0, q1, q2 is 1](images/grover/oracle_line_check.png)

A filled dot means "is 1", an open dot means "is 0". At most one of the three gates can
fire (they ask for different qubits to be the 1), so together they compute "exactly
one". Running the same gates a second time flips the helper back.

#### The whole oracle

`validity_oracle(k)` has three steps:

1. **Check** all 2k lines, each into its own helper;
2. **Flip the sign** with one multi-controlled Z on the 2k helpers. It acts only when
   all of them are 1, that is, when every line is fine and the bitstring is a route;
3. **Reset** the helpers by running the checks again.

![The whole oracle: six checks, the sign flip, then the checks again to reset the helpers](images/grover/oracle_full.png)

The grey barriers and their labels only mark the parts in the picture; the real oracle
has none. The multi-controlled Z is written `mcp(π, controls, target)`, a
multi-controlled phase of π: a phase of $e^{i\pi} = -1$ on `|1…1⟩` is exactly a
multi-controlled Z, and it treats all its qubits the same way.

For k = 3 the oracle is **36 multi-controlled X gates** (6 lines × 3 gates × 2) **+ 1
multi-controlled Z**. It does not depend on the distances, so the same oracle serves
every set of three provinces.

**Checked:** for k = 1, 2 and 3, the oracle flips the sign of exactly the k! routes
(every one of the $2^{k^2}$ bitstrings was tested), and the helpers always end in
`|0⟩`.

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

1. **H** on every route qubit: $|s\rangle$ becomes `|000000000⟩`
2. **X** on every route qubit: `|000000000⟩` becomes `|111111111⟩`
3. **MCZ**: flips the sign of `|111111111⟩`, which is $|s\rangle$ in disguise
4. **X**, then **H**, on every route qubit: undo steps 2 and 1

![The diffuser](images/grover/diffuser.png)

Steps 1–4 give $I - 2|s\rangle\langle s|$, which is **minus** the operator we want.
The `global_phase=π` on the circuit multiplies by −1, so the circuit equals
$2|s\rangle\langle s| - I$ exactly. A global phase cannot be measured, but it keeps
the circuit identical to the textbook operator, so its statevector matches a
reference calculation exactly, including the sign.

The diffuser acts on the nine route qubits only; the helpers are not involved. For
k = 3 it is **18 H + 18 X + 1 MCZ**.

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

![The whole Grover circuit for k = 3: H on the route qubits, then 7 iterations](images/grover/grover_overview.png)

Each iteration box is the oracle (all 15 qubits) followed by the diffuser (the nine
route qubits):

![One Grover iteration: oracle, then diffuser](images/grover/grover_iteration.png)

In total, for k = 3: **15 qubits** (9 route + 6 helpers), **135 H, 126 X, 252
multi-controlled X and 14 multi-controlled Z** (7 iterations × (36 MCX + 1 MCZ in the
oracle, 1 MCZ in the diffuser)).

The returned `circuit`:

- **has the route qubits first and the helpers last**, so a route keeps the index from
  §1 (the helpers are 0, the high bits);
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
  on the whole 15-qubit circuit, helpers included, and reads $|a_x|^2$ directly. There
  is no sampling noise, and the result is the same on every run.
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
web app (how to read that animation, its step counter and its legend, including the
dashed yellow oracle step, is explained in
[grover_qaoa_connection.md §7](grover_qaoa_connection.md#reading-the-animation)):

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
do. Noise is studied separately, in [noise.md](noise.md).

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

A real chip only has one- and two-qubit gates, so every multi-controlled gate is broken
into many of them. `circuit_cost(circuit, backend=None)` transpiles the circuit
(`optimization_level=1`, seed 7) and returns its **depth** and **two-qubit gate
count**:

- **all-to-all**: any two qubits may interact (basis gates `cx, rz, sx, x`);
- **FakeFez**: IBM's 156-qubit Heron chip (native gates `cz, rz, sx, x`). Qubits only
  talk to their neighbours, so the transpiler also adds SWAPs.

| k | Circuit | Qubits | All-to-all: two-qubit gates | FakeFez: two-qubit gates | FakeFez: depth |
|---|---|---|---|---|---|
| 2 | oracle | 8 | 116 | 242 | 635 |
| 2 | whole Grover (2 iterations) | 8 | 272 | 587 | 1,296 |
| 3 | oracle | 15 | 556 | 1,378 | 2,866 |
| 3 | whole Grover (7 iterations) | 15 | 5,654 | **15,038** | 24,102 |

`python -m src.quantum.grover` prints the k = 3 numbers, all-to-all and on FakeFez.

**What this means on today's hardware.** A run gives the right answer only if (almost)
no gate fails. With 15,038 two-qubit gates and a typical error of 0.1–0.5% per gate,
a run expects 15–75 errors, so the output is random. [noise.md](noise.md) measures
this: on FakeFez, P(valid) falls from 99.68% to 1.17%, which is random guessing.

**Against the earlier oracle that listed the routes** (one marking block per route,
§6), the checking oracle is about half the size for k = 3, and larger for k = 2:

| k | Oracle | Qubits | Oracle, FakeFez | Whole Grover, FakeFez |
|---|---|---|---|---|
| 2 | listing | 4 | 79 | 243 |
| 2 | **checking** | 8 | 242 | 587 |
| 3 | listing | 9 | 3,204 | 26,398 |
| 3 | **checking** | 15 | **1,378** | **15,038** |

With only 2 routes, listing them is cheaper than six helper checks. From k = 3 on, the
checking oracle wins, and the gap grows quickly: the listing oracle needs k! blocks
(24 for k = 4, 120 for k = 5), the checking oracle 4k² gates.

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

### An oracle that checks the rules

The first version of the oracle had one block per valid route: X gates turned that
route into `|1…1⟩`, an MCZ marked it, and X gates undid the change. It was simple, but
**building it meant listing all k! routes first**, which is the same work as solving the
problem by brute force, and its size grew like k!. The current oracle checks the row and
column rules instead (§2.1):

- **No answer needed.** It encodes only the rule "exactly one 1 per row and per
  column", which is known before any route is.
- **It grows like k³, not k!.** 2k lines × k gates × 2 (check and reset), each gate
  with k controls.
- **Independent of distances.** It is built once per k.
- **Trade-off: more qubits.** 2k helpers (6 for k = 3), and for k = 2 a larger circuit
  than the listing oracle (§5). The extra qubits also make noisy simulation much more
  expensive: a 15-qubit density matrix needs 16 GB, so [noise.md](noise.md) estimates
  Grover's noisy output for k = 3 instead of simulating it.

The fast simulation in QAOA (`route_unitary`, §8) applies the same rule to all
$2^{k^2}$ bitstrings at once with NumPy; it does not list routes either.

### Multi-controlled gates

`mcp(π, …)` and `mcx(…, ctrl_state=…)` are single instructions. Qiskit breaks it into basic gates when the
circuit is transpiled for hardware, and Aer simulates it directly. Writing the
decomposition by hand would add code without changing the result.

### Exact probabilities instead of shots

At this stage the aim is to show how Grover moves probability, so the numbers
should be exact and the same on every run. Shots and noise are added in
[noise.md](noise.md).

### A fixed number of iterations

As shown in section 3, the probability rises and then falls again. The formula
picks the whole number of iterations nearest the peak.

---

## 7. Number of provinces: what works

**The code works for any k.** Every function takes the number of provinces as a
parameter, and the web app passes the real number (`k = len(chosen)`). The limit is
the cost of simulating k² + 2k qubits (route qubits and helpers) on a classical
computer:

| k | Qubits (route + helpers) | Valid routes | Iterations | P(valid) at the end | Time to simulate |
|---|---|---|---|---|---|
| 1 | 3 (1 + 2) | 1 | 1 | 50.0% | < 0.1 s |
| 2 | 8 (4 + 4) | 2 | 2 | 94.5% | < 0.1 s |
| 3 | 15 (9 + 6) | 6 | 7 | 99.7% | 0.1 s |
| 4 | 24 (16 + 8) | 24 | 41 | 99.97% | 96 s as a circuit; **0.02 s** as a state vector |
| 5 | 35 (25 + 10) | 120 | 415 | 100.0% | as a circuit: not possible (the state alone needs ≈ 512 GB); as a state vector: 11 s |

For every k that runs, all valid routes end with exactly the same probability. The
helpers make the circuit simulation of k = 4 slow (96 s, against 2 s for the old
16-qubit listing oracle), even though the circuit has fewer gates: each extra qubit
doubles the size of the simulated state.

**State-vector simulation for k ≥ 4.** Because the helpers always return to `|0⟩`,
Grover's effect on the route qubits can be simulated without them: start from the
equal superposition of the $2^{k^2}$ route bitstrings, then repeat "flip the sign of the
valid routes" (`valid_mask`, the same row/column rule as the oracle) and "reflect every
amplitude about the mean" (the diffuser). That is `grover_states(k)`: 65,536 numbers for
k = 4, instead of the 2²⁴ amplitudes of the circuit with its helpers. It is checked
against the circuit for k = 1, 2, 3 (same state). `grover_valid_routes` simulates the
circuit itself up to 15 qubits (k ≤ 3) and uses `grover_states` above that.

**The whole pipeline is limited to k ≤ 4** (`MAX_K = 4` in
[`src/quantum/qaoa.py`](../src/quantum/qaoa.py)). For k = 4, QAOA also works on state
vectors ([qaoa.md §7](qaoa.md#7-number-of-provinces-what-works)). For k = 5, Grover takes
11 s and 2.4 GB, but each QAOA cost evaluation takes 1.4 s, so one QAOA run would take
about 18 minutes: too slow for the web app.

### Does Grover give a speedup here?

**No, not with this encoding.** Grover needs about √(N/M) oracle calls, with N the number
of patterns it searches and M the number of marked ones. Here N = $2^{k^2}$ (every
pattern of the k² route qubits) and M = k! (the routes), so

$$
\text{oracle calls} \approx \frac{\pi}{4}\sqrt{\frac{2^{k^2}}{k!}}
$$

and $2^{k^2}$ grows so much faster than k! that Grover needs **more** steps than brute
force, which simply tries the k! routes:

| Provinces k | Brute force: routes tried (k!) | **Grover, this project: oracle calls** | Grover, ideal encoding (theory): π/4 · √(k!) |
|---|---|---|---|
| 3 | 6 | 7 | 1 |
| 4 | 24 | 41 | 3 |
| 6 | 720 | 7,672 | 21 |
| 8 | 40,320 | 16.8 million | 157 |
| 10 | 3.6 million | **464 billion** | 1,496 |

![How the work grows with the number of provinces, on a log scale](images/grover/scaling.png)

The chart (`src/scaling.py`, drawn by `figures.scaling_chart`; the web app's Compare tab
shows it for the chosen trip) counts work in each algorithm's own basic step, not in
seconds, because the quantum times here are simulation times on a laptop. Brute force
and both Grover lines come from their exact formulas; nearest neighbour and 2-opt were
run on trips that start with the docs' three provinces and add the nearest others.

- **The textbook quadratic speedup needs a better encoding.** If every route were one
  qubit pattern (N = k!, for example by numbering the routes in binary, see
  [§6](#6-why-we-built-it-this-way)), Grover would need only about π/4 · √(k!) oracle
  calls, the dashed line. That is the familiar "quantum advantage" picture: a curve that
  ends up below the classical one. This project uses the one-hot encoding instead,
  because QAOA's cost layer needs it, and pays for it in Grover's step count.
- **Even with the ideal encoding,** each oracle call is a large circuit, and noise erases
  the result on today's hardware ([noise.md](noise.md)).
- **Smart classical methods stay far cheaper.** Nearest neighbour and 2-opt grow only
  like k², at the price of not always finding the shortest route.

The full comparison of every algorithm, accuracy and scaling, is in
[compare.md](compare.md).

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
circuit, frames = grover.grover_valid_routes(k)    # or grover.grover_circuit(k): the circuit only

circuit.num_qubits                     # 15 (9 route qubits, then 6 helpers)
grover.helper_qubits(k)                # 6
grover.grover_iterations(k)            # 7
1 - frames[-1]["invalid_prob"]         # 0.9968... (P(valid) at the end)

grover.encode_route((0, 1, 2), k)      # "100010001"
grover.decode("100010001", k)          # (0, 1, 2)
grover.decode("000000000", k)          # None (not a route)
grover.unique_tours(k)                 # [(0, 1, 2), (0, 2, 1), (1, 0, 2)]

grover.lines(k)                        # the 6 lines: [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], ...]
grover.validity_oracle(k)              # the checking oracle (15 qubits)
grover.valid_mask(k)                   # 512 booleans, True for the 6 routes (same rule, NumPy)
grover.route_unitary(k)                # Grover's action on the 9 route qubits, 512 x 512 (for QAOA, k <= 3)
grover.grover_state(k)                 # Grover's final state on the route qubits, as a vector (any k)
```

To print the circuit cost (see [section 5](#5-hardware-cost)):

```
python -m src.quantum.grover
```

---

## 9. References

- L. K. Grover, "A fast quantum mechanical algorithm for database search",
  *Proceedings of the 28th ACM Symposium on Theory of Computing*, 1996.
  arXiv:quant-ph/9605043. Section 3 (the algorithm, and "no trace of the state of the
  system be left") and Section 7 (implementation considerations).
- A. Barenco, C. H. Bennett, R. Cleve, D. P. DiVincenzo, N. Margolus, P. Shor,
  T. Sleator, J. Smolin and H. Weinfurter, "Elementary gates for quantum computation",
  *Physical Review A* 52, 3457, 1995. arXiv:quant-ph/9503016. Section 7.1 (linear
  construction with one extra bit, Corollary 7.4; bits "reset to their initial values")
  and Section 7.2 (quadratic construction, Corollary 7.6). Section numbers are from the
  arXiv version.
- C. H. Bennett, "Logical reversibility of computation", *IBM Journal of Research and
  Development* 17(6), 1973 (computing a result, using it, then uncomputing it).
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*,
  Cambridge University Press, chapter 6 (quantum search algorithms).
- A. Bärtschi and S. Eidenbenz, "Grover Mixers for QAOA: Shifting Complexity from
  Mixer Design to State Preparation", *IEEE International Conference on Quantum
  Computing and Engineering (QCE)*, 2020. arXiv:2006.00354.
- A. Lucas, "Ising formulations of many NP problems", *Frontiers in Physics* 2:5,
  2014.
