# How Grover and QAOA connect

Code: [`src/quantum/grover.py`](../src/quantum/grover.py) (stage 1) and
[`src/quantum/qaoa.py`](../src/quantum/qaoa.py) (stage 2)

The two quantum stages form one algorithm, **GM-QAOA** (QAOA with the Grover mixer).
[grover.md](grover.md) and [qaoa.md](qaoa.md) describe each stage on its own. This
document is about the connection between them: what Grover hands to QAOA, where it is
used, how the probability moves from one stage to the next, and what the connection
costs.

The example is the same as in the other two documents: **k = 3**, Phnom Penh →
{Siem Reap, Battambang, Kampot} → Phnom Penh, 9 route qubits (plus 6 helper qubits in
Grover's circuit), **p = 2** QAOA layers. Every number comes from running the code.

---

## Contents

1. [The connection in one picture](#1-the-connection-in-one-picture)
2. [What Grover hands to QAOA](#2-what-grover-hands-to-qaoa)
3. [The circuit: where U appears](#3-the-circuit-where-u-appears)
4. [The maths of the connection](#4-the-maths-of-the-connection)
5. [How the probability moves](#5-how-the-probability-moves)
6. [The connection in the code](#6-the-connection-in-the-code)
7. [The connection in the web app](#7-the-connection-in-the-web-app)
8. [What the connection costs](#8-what-the-connection-costs)
9. [References](#9-references)

---

## 1. The connection in one picture

```
            Stage 1: Grover                              Stage 2: QAOA
 ┌──────────────────────────────────┐       ┌──────────────────────────────────────┐
 │ |0…0⟩                            │       │ start from |ψ₀⟩                      │
 │ → H on every route qubit         │   U   │ → cost(γ₁) → mixer(β₁)               │
 │ → 7 × (oracle → diffuser)        │──────▶│ → cost(γ₂) → mixer(β₂)               │
 │ = |ψ₀⟩: every valid route        │       │ = most probability on the shortest   │
 │   equally likely (99.7% valid)   │       │   route         (mixer = U† phase U) │
 └──────────────────────────────────┘       └──────────────────────────────────────┘
   knows nothing about distances              uses the distances (cost layer)
   decides which bitstrings are routes        decides which route is shortest
```

Grover's circuit is called **U**. QAOA uses it in two places:

1. **As the start state.** QAOA begins from $|\psi_0\rangle = U|0\ldots0\rangle$, the
   state Grover produces.
2. **Inside every mixer.** Each mixer is U†, then a phase on `|0…0⟩`, then U. This is
   what keeps QAOA among the valid routes.

So U appears **2p + 1 = 5 times** in the full circuit for p = 2.

---

## 2. What Grover hands to QAOA

| What | Made by (stage 1) | Used by (stage 2) |
|---|---|---|
| **The circuit U** | `grover.grover_valid_routes(k)` returns it (15 qubits for k = 3) | the device circuit uses it as the start and inside `grover_mixer` |
| **U as a matrix** on the route qubits | `grover.route_unitary(k)` | `run_gm_qaoa` simulates with it (`qaoa.route_gate`), because it is much faster |
| **The validity rule**: exactly one 1 per row and column | `grover.lines`, `grover.valid_mask` | the QUBO's penalties and `qaoa.outcome_costs` use the same lines |
| **The encoding**: qubit `i*k + t` means "province *i* at stop *t*" | `grover.encode_route` / `decode` | `qaoa.measure` finds each route's probability with `grover.encode_route` |
| **The tour order**: one entry per route-and-its-reverse | `grover.unique_tours(k)` | QAOA's frames list the tours in the same order |
| **The frame format**: `tour_prob`, `invalid_prob` | `grover._frame` | `qaoa._optimise` builds its frames with `grover._frame`, so one animation shows both stages |

U must meet four conditions to work in both places. `grover_valid_routes` is written
to meet them ([grover.md §4](grover.md#4-building-and-simulating)):

- **It starts from `|0…0⟩` and includes the first H layer**, so $U|0\ldots0\rangle$ is
  the whole Grover state, with nothing else needed before it.
- **It has no measurements**, because a measurement cannot be undone, and the mixer
  needs U† (U run backwards).
- **It has no simulator instructions** (the probability snapshots are taken on a copy),
  so it is a pure unitary that can be turned into a gate or a matrix.
- **Its helper qubits end in `|0⟩`**, so U† returns them to `|0⟩` too, and the mixer's
  phase only has to look at the route qubits.

---

## 3. The circuit: where U appears

### The whole process as one circuit

![GM-QAOA as one circuit: stage 1, 7 Grover iterations; stage 2, two rounds of cost and mixer; then measure](images/connection/whole_circuit.png)

This is the complete algorithm, from `|0…0⟩` to the measurement:

1. **Stage 1, Grover: find all possible routes.** H on the nine route qubits, then 7
   iterations (oracle + diffuser). The six helper qubits are used by the oracle and end
   in `|0⟩`. After this stage every valid route is equally likely.
2. **Stage 2, QAOA: find the shortest route.** p = 2 rounds of **Cost(γ)** (a phase
   by route length, on the route qubits) and **Mixer(β)** (U†, a phase on `|0…0⟩`, U, on
   all qubits). The optimiser chooses γ₁, γ₂, β₁, β₂.
3. **Measure** the nine route qubits. The most likely outcome is the shortest route.

It is the same circuit as `qaoa.gm_qaoa_circuit(angles, p, U, distances, k)` with
Grover's circuit as U, which is the circuit the noise stage runs on FakeFez
([noise.md](noise.md)). Here Grover's iterations are drawn one by one; the sections below
open up each box. `figures.whole_circuit` draws it, and the web app shows it in the
"GM-QAOA" tab, under the probabilities.

### Why the 6 helper qubits run through the whole circuit

| Part | Needs helpers? | Why |
|---|---|---|
| Grover's oracle | **yes** | The rule "is a route" is six tests (3 rows, 3 stops) joined by AND. Each test's answer is stored in a helper, one multi-controlled Z on the helpers computes the AND, and the tests are run again to reset the helpers. Without helpers the oracle would have to list all k! routes ([grover.md §2.1](grover.md#21-the-oracle-mark-the-valid-routes)). |
| Grover's diffuser | no | it acts on the route qubits only |
| QAOA's cost layer | no | every cost term involves at most two qubits, so it is one P or CP gate on the route qubits |
| QAOA's mixer | **yes, through U** | the mixer is U†, a phase, U: it reuses Grover's whole circuit, oracle and helpers included ([qaoa.md §3.4](qaoa.md#34-helper-qubits-in-qaoa)) |

The helpers always return to `|0⟩` after each oracle. That is what makes everything fit
together: Grover's iterations interfere correctly (without the reset, P(valid) reaches
only 42.4% instead of 99.7%), the mixer is an exact rotation about Grover's state, and
only the nine route qubits are measured.

### U itself: the whole Grover circuit

![The Grover circuit U: H on the route qubits, then 7 iterations](images/grover/grover_overview.png)

Each iteration box is an oracle and a diffuser (see [grover.md §2](grover.md#2-grovers-two-building-blocks)).

### GM-QAOA: U at the start, and inside each mixer

![GM-QAOA with p = 2: U, then cost and mixer twice](images/qaoa/gm_qaoa_overview.png)

### Inside one mixer: U†, a phase on |0…0⟩, then U

![The Grover mixer](images/qaoa/grover_mixer.png)

1. **U†** turns $|\psi_0\rangle$ back into `|0…0⟩` (route qubits and helpers).
2. **X on every route qubit, `mcp(−β)`, X again** multiplies the amplitude of
   `|000000000⟩` (and of nothing else) by $e^{-i\beta}$. It uses the same
   X-then-multi-controlled-gate trick as Grover's diffuser.
3. **U** turns `|000000000⟩` back into $|\psi_0\rangle$.

### Written out

$$
\underbrace{U}_{\text{start}}
\;\to\; C(\gamma_1) \;\to\; \underbrace{U\,P_0(\beta_1)\,U^\dagger}_{\text{mixer}}
\;\to\; C(\gamma_2) \;\to\; \underbrace{U\,P_0(\beta_2)\,U^\dagger}_{\text{mixer}}
$$

$C(\gamma)$ is the cost layer and $P_0(\beta)$ is the phase $e^{-i\beta}$ on
`|0…0⟩`. The two U's that meet between rounds do **not** cancel, because the cost layer
sits between them.

---

## 4. The maths of the connection

### The mixer in one line

With $|\psi_0\rangle = U|0\ldots0\rangle$:

$$
M(\beta) = U\,P_0(\beta)\,U^\dagger = I - \left(1 - e^{-i\beta}\right)|\psi_0\rangle\langle\psi_0|
$$

The mixer changes only the part of the state that lies along Grover's state
$|\psi_0\rangle$. It adds or removes multiples of $|\psi_0\rangle$ and never adds
anything else.

### Why the search stays among valid routes

- The **cost layer** multiplies each bitstring's amplitude by a phase. It never moves
  probability from one bitstring to another.
- The **mixer** only adds multiples of $|\psi_0\rangle$, which is 99.7% valid routes.

Starting from $|\psi_0\rangle$, neither step can put much probability on bitstrings that
are not routes. The only way in is through the 0.3% that Grover leaves there (§5). So
the search stays **almost** entirely among valid routes, not perfectly.

### GM-QAOA is a generalised Grover search

Grover's iteration and a GM-QAOA round have the same shape: a **phase** step that marks,
then a **reflection-like** step that turns phase differences into probability
differences.

| | Grover iteration | GM-QAOA round |
|---|---|---|
| Phase step | **oracle**: phase π on valid routes, 0 on the rest | **cost layer**: phase γ × cost on every bitstring |
| What the phase encodes | valid or not (yes/no) | how long the route is (a number) |
| Mixing step | **diffuser** about the uniform state $\|s\rangle$ | **mixer** about Grover's state $\|\psi_0\rangle$ |
| Mixing angle | fixed: π | chosen by the optimiser: β |
| Number of rounds | fixed by a formula: 7 | chosen: p = 2 |

With β = π the mixer is $I - 2|\psi_0\rangle\langle\psi_0|$, a reflection about
$|\psi_0\rangle$: up to an overall sign, Grover's diffuser with $|\psi_0\rangle$ in
place of $|s\rangle$. So stage 2 does what stage 1 does, with two changes: it marks by
**route length** instead of by validity, and it **tunes** the angles instead of fixing
them.

---

## 5. How the probability moves

![Each tour's probability through both stages](images/connection/stages.png)

- **Stage 1 (left):** all three tours rise **together**, because the oracle treats every
  valid route the same way. After 7 iterations each has 33.2%, and 0.3% remains on
  invalid bitstrings.
- **Stage 2 (right):** each point is one improvement found by the optimiser's best start.
  The shortest tour **A** rises and the others fall. Invalid bitstrings stay below 1%
  throughout.

![Before and after QAOA](images/connection/before_after.png)

| Tour | Route | Length | After Grover | After GM-QAOA |
|---|---|---|---|---|
| **A** | Siem Reap → Battambang → Kampot (and reverse) | **1040.4 km** | 33.23% | **94.96%** |
| B | Battambang → Siem Reap → Kampot (and reverse) | 1055.8 km | 33.23% | 3.80% |
| C | Siem Reap → Kampot → Battambang (and reverse) | 1454.2 km | 33.23% | 0.75% |
| invalid | – | – | 0.32% | 0.50% |

**The invalid share grows slightly, from 0.32% to 0.50%.** The mixer reflects about
$|\psi_0\rangle$, and $|\psi_0\rangle$ itself holds 0.32% invalid. When QAOA moves
probability between tours, a little moves through that 0.32% too. The QAOA cost function
gives every invalid bitstring a cost above the longest route
([qaoa.md §2.3](qaoa.md#23-two-cost-functions-for-two-jobs)), so the optimiser keeps it
small.

**None of these percentages come from noise.** They are exact probabilities of
measuring each outcome, from a noise-free simulator, and show the best the algorithms
reach on their own. Why they are not 100%:

- **0.32% invalid after Grover:** a whole number of iterations cannot land exactly on
  100%; 7 iterations overshoot by 3.2° ([grover.md §4](grover.md#4-building-and-simulating),
  "What the final percentages mean").
- **94.96% for tour A:** QAOA is approximate with p = 2 layers (p = 1 gave 51.2%), and
  its optimiser was trained on 1,000 shots per step, not exact probabilities.
- **3.80% for tour B:** B is only 15.4 km longer than A, so QAOA can hardly tell them
  apart. C is 414 km longer and is pushed down to 0.75%.
- **0.50% invalid after QAOA:** inherited from Grover's 0.32%, which QAOA can only
  change through Grover's state, so it stays close.

The details are in [qaoa.md §6](qaoa.md#6-results-for-k--3), "What these percentages
mean". The noise stage ([noise.md](noise.md)) starts from these numbers: at noise level
0 it reproduces them exactly.

---

## 6. The connection in the code

`run_gm_qaoa` in [qaoa.py:295](../src/quantum/qaoa.py#L295) joins the stages:

```python
U = route_gate(k)                             # stage 1: Grover's action on the route qubits, as one matrix
return _optimise("gm_qaoa",
                 lambda angles: gm_qaoa_circuit(angles, p, U, distances, k),  # stage 2
                 distances, k, p, seed)
```

`route_gate` ([qaoa.py:283](../src/quantum/qaoa.py#L283)) wraps `grover.route_unitary(k)`,
the 512 × 512 matrix of Grover's circuit on the nine route qubits. It is checked against
the real 15-qubit circuit from `grover.grover_valid_routes(k)`: the same state, with the
helpers back in `|0⟩`. The noise stage uses that real circuit instead, gate by gate
([noise.md](noise.md)).

`gm_qaoa_circuit` ([qaoa.py:168](../src/quantum/qaoa.py#L168)) puts U first, then p
rounds of `cost_layer` (on the route qubits) and `grover_mixer(beta, U, k)`.
`grover_mixer` ([qaoa.py:145](../src/quantum/qaoa.py#L145)) builds U†, the phase on
`|0…0⟩`, and U. Both work with either form of U.

The other places where stage 2 relies on stage 1:

| Line | What it uses from grover.py | Why |
|---|---|---|
| [qaoa.py:97](../src/quantum/qaoa.py#L97) | `lines` | the QUBO's penalties use the same rows and columns as the oracle's checks |
| [qaoa.py:128](../src/quantum/qaoa.py#L128) | `valid_mask` | the optimiser gives every invalid bitstring one fixed cost |
| [qaoa.py:203](../src/quantum/qaoa.py#L203) | `encode_route` | to read each route's probability |
| [qaoa.py:271](../src/quantum/qaoa.py#L271) | `_frame` | so QAOA's frames have the same format as Grover's |

**Why U is a matrix in the simulation.** Every one of the ~800 expected-cost evaluations
applies U five times. Simulating Grover's 15-qubit circuit (7 iterations, 266
multi-controlled gates) five times per evaluation would be much slower than multiplying
by a 512 × 512 matrix that is computed once.

---

## 7. The connection in the web app

The **GM-QAOA** tab shows both stages as one story:

- **Background run.** Pressing *Find routes* starts Grover and GM-QAOA in a separate
  worker process ([`web/quantum_job.py`](../web/quantum_job.py)). The rest of the page
  is usable meanwhile, and the result is saved, so each set of provinces is computed
  only once.
- **One animation.** The job joins Grover's frames and QAOA's frames into one list.
  Because both stages use the same frame format (§2), the map animates stage 1 (all
  tours grow together) straight into stage 2 (the long tours shrink).
- **Probabilities.** A chart and a table compare each tour at **GM-QAOA's start (stage 1,
  after Grover)** and in the **GM-QAOA result** (after the QAOA rounds), like the
  before-and-after chart in §5.
- **The whole circuit.** GM-QAOA as one circuit, for the provinces the user
  chose (§3). The detailed pictures of the oracle, diffuser, cost layer and mixer are in
  [grover.md](grover.md) and [qaoa.md](qaoa.md), not in the app.
- **Compare tab.** Only GM-QAOA is compared, because Grover is a part of it, not a
  separate answer: first the classical algorithms, with brute force as the reference,
  then brute force against GM-QAOA (route, chance of the shortest, time, growth). The
  growth chart counts GM-QAOA's oracle calls per run, 2p + 1 = 5 times Grover's, and
  shows that with this encoding they grow faster than brute force's routes
  ([grover.md §7](grover.md#does-grover-give-a-speedup-here); the whole comparison is in
  [compare.md](compare.md)).

### Reading the animation

**The step counter.** Under the map, a counter such as **40/40** shows which step of the
animation is on screen (step 40 of 40 is the last one). The slider and the ⏮ ▶ ⏭ buttons
move through the steps, so the algorithm can be paused and followed one step at a time.
The steps are built by `convert.quantum` ([`web/convert.py`](../web/convert.py)):

| Part | Steps |
|---|---|
| Grover's start | 1: every bitstring equally likely |
| Each Grover iteration | 1 oracle step, then 5 "in between" steps of the diffuser (`GROVER_STEPS`), so that the growth looks smooth |
| Each QAOA improvement | 2 steps (`QAOA_STEPS`): one in between, then the improvement itself |
| The answer | 1: the most likely route |

So the number of steps is

$$
\text{steps} = \underbrace{1 + 6r}_{\text{Grover}} + \underbrace{2q}_{\text{QAOA}} + \underbrace{1}_{\text{answer}}
$$

where r is the number of Grover iterations and q the number of QAOA improvements shown.
The Grover part is fixed by the number of provinces: 2 provinces have r = 2, so
1 + 2 × 6 = **13** steps (step 1 the start; steps 2 and 8 the two oracle steps; steps 7
and 13 the real states after each iteration; the rest in between). The QAOA part is not
fixed: q is how many times the optimiser's best start improved, which depends on the trip
and on the training run. For example, a 2-province run with q = 13 improvements has
13 + 26 + 1 = **40** steps, and the saved run for Battambang and Kampot, with q = 6, has
13 + 12 + 1 = **26**. To keep the animation short, at most 12 Grover
iterations (`MAX_GROVER_FRAMES`; 4 provinces have 41) and 20 QAOA improvements
(`MAX_QAOA_FRAMES`) are shown, evenly spaced. The "in between" steps are marked as such
in their caption; only the other steps are real states of the algorithm.

**The legend.** Under the map, each kind of line is explained (`LEGENDS` in
`web/convert.py`):

| Line | Legend label | What it shows |
|---|---|---|
| light blue | Grover: probability of each tour | after each diffuser step: all tours grow together, because Grover treats every valid route the same |
| **dashed yellow** | **Oracle: valid routes marked (sign flipped to −)** | the oracle step of each iteration (below) |
| dark blue | QAOA: probability of each tour | the long tours shrink and the short ones stay |
| grey | Grover's result (grey trace) | where Grover had reached, kept faintly during QAOA |
| green | Most likely answer | the route a measurement gives most often |

A tour's drawn length and width show its probability, not an order of visiting: every
tour grows out of Phnom Penh at the same time, because the quantum state holds all of
them at once.

**Why the oracle step is drawn separately.** The oracle only flips the **sign** of every
valid route's amplitude (the side panel's "amplitude of a valid route" turns from + to
−). A sign is invisible to a measurement, $(-a)^2 = a^2$, so in this step **no
probability changes**: the routes are only *marked*. The diffuser then turns that sign
difference into higher probability ([grover.md §2.2](grover.md#22-the-diffuser-reflect-about-the-average)).
The dashed yellow step makes this two-part idea visible: first mark, then amplify. (In
the code this line style is called `"frontier"`, its name in the map player's style
list, [`web/player.py`](../web/player.py); the legend shows the label above instead.)

The other animations label their lines the same way: brute force ("Route being tried",
"Shortest so far"), nearest neighbour ("Route so far", "Answer"), 2-opt ("Current route",
"Before the swap", "Answer") and the Compare tab's map ("Shortest route").

---

## 8. What the connection costs

**Memory and time: why the quantum stages stop at k = 4.** Up to k = 3, QAOA uses U as
one matrix on the route qubits. For k = 4 that matrix would be $2^{16} \times 2^{16}$
entries, about **64 GB**, so k = 4 uses the connection in its purest form: it only needs
Grover's **state** $|\psi_0\rangle$ (65,536 numbers), as the start and inside the
mixer formula ([qaoa.md §3.3](qaoa.md#33-the-whole-gm-qaoa-circuit)). For k = 5 the state
has 33.5 million numbers and one QAOA run would take about 18 minutes, so `MAX_K = 4`
([qaoa.py:23](../src/quantum/qaoa.py#L23)).

**Circuit size on hardware.** On real hardware U cannot be a matrix: it has to be the
Grover circuit, gate by gate, and GM-QAOA needs it 2p + 1 = 5 times. Compiled for IBM's
156-qubit FakeFez chip, for k = 3:

| Circuit | Qubits | Two-qubit gates | Depth |
|---|---|---|---|
| Grover (U) | 15 | 15,038 | 24,102 |
| GM-QAOA, p = 2 (U five times, plus the cost layers) | 15 | **78,432** | 124,451 |

So the connection that makes GM-QAOA work so well without noise also makes it about five
times larger than Grover alone. On today's hardware that size makes its output random
([noise.md](noise.md)).

**Time.** GM-QAOA takes about 15 s for k = 3, because every one of its ~800 evaluations
applies the 512 × 512 matrix U five times.

---

## 9. References

- A. Bärtschi and S. Eidenbenz, "Grover Mixers for QAOA: Shifting Complexity from Mixer
  Design to State Preparation", *IEEE International Conference on Quantum Computing and
  Engineering (QCE)*, 2020. arXiv:2006.00354.
- L. K. Grover, "A fast quantum mechanical algorithm for database search", *Proceedings
  of the 28th ACM Symposium on Theory of Computing*, 1996.
- E. Farhi, J. Goldstone and S. Gutmann, "A Quantum Approximate Optimization Algorithm",
  2014. arXiv:1411.4028.
