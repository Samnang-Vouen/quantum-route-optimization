# How Grover and QAOA connect

Code: [`src/quantum/grover.py`](../src/quantum/grover.py) (stage 1) and
[`src/quantum/qaoa.py`](../src/quantum/qaoa.py) (stage 2)

The two quantum stages form one algorithm, **GM-QAOA** (QAOA with the Grover mixer).
[grover.md](grover.md) and [qaoa.md](qaoa.md) describe each stage on its own. This
document is about the connection between them: what Grover hands to QAOA, where it is
used, how the probability moves from one stage to the next, and what the connection
costs.

The example is the same as in the other two documents: **k = 3**, Phnom Penh →
{Siem Reap, Battambang, Kampot} → Phnom Penh, 9 qubits, **p = 2** QAOA layers. Every
number comes from running the code.

---

## Contents

1. [The connection in one picture](#1-the-connection-in-one-picture)
2. [What Grover hands to QAOA](#2-what-grover-hands-to-qaoa)
3. [The circuit: where U appears](#3-the-circuit-where-u-appears)
4. [The maths of the connection](#4-the-maths-of-the-connection)
5. [How the probability moves](#5-how-the-probability-moves)
6. [What the connection buys: GM-QAOA against standard QAOA](#6-what-the-connection-buys-gm-qaoa-against-standard-qaoa)
7. [The connection in the code](#7-the-connection-in-the-code)
8. [The connection in the web app](#8-the-connection-in-the-web-app)
9. [What the connection costs](#9-what-the-connection-costs)
10. [References](#10-references)

---

## 1. The connection in one picture

```
            Stage 1: Grover                              Stage 2: QAOA
 ┌──────────────────────────────────┐       ┌──────────────────────────────────────┐
 │ |0…0⟩                            │       │ start from |ψ₀⟩                      │
 │ → H on every qubit               │   U   │ → cost(γ₁) → mixer(β₁)               │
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
| **The circuit U** | `grover.grover_valid_routes(k)` returns it | `run_gm_qaoa` uses it as the start and inside `grover_mixer` |
| **The encoding**: qubit `i*k + t` means "province *i* at stop *t*" | `grover.encode_route` / `decode` | `qaoa.outcome_costs` and `qaoa.measure` find each route's probability with `grover.encode_route` |
| **The tour order**: one entry per route-and-its-reverse | `grover.unique_tours(k)` | QAOA's frames list the tours in the same order |
| **The frame format**: `tour_prob`, `invalid_prob` | `grover._frame` | `qaoa._optimise` builds its frames with `grover._frame`, so one animation shows both stages |

U must meet three conditions to work in both places. `grover_valid_routes` is written
to meet them ([grover.md §4](grover.md#4-building-and-simulating)):

- **It starts from `|0…0⟩` and includes the first H layer**, so $U|0\ldots0\rangle$ is
  the whole Grover state, with nothing else needed before it.
- **It has no measurements**, because a measurement cannot be undone, and the mixer
  needs U† (U run backwards).
- **It has no simulator instructions** (the probability snapshots are taken on a copy),
  so it is a pure unitary that can be turned into a gate or a matrix.

---

## 3. The circuit: where U appears

### U itself: the whole Grover circuit

![The Grover circuit U: H on every qubit, then 7 iterations](images/grover/grover_overview.png)

Each iteration box is an oracle and a diffuser (see [grover.md §2](grover.md#2-grovers-two-building-blocks)).

### GM-QAOA: U at the start, and inside each mixer

![GM-QAOA with p = 2: U, then cost and mixer twice](images/qaoa/gm_qaoa_overview.png)

### Inside one mixer: U†, a phase on |0…0⟩, then U

![The Grover mixer](images/qaoa/grover_mixer.png)

1. **U†** turns $|\psi_0\rangle$ back into `|000000000⟩`.
2. **X on every qubit, `mcp(−β)`, X again** multiplies the amplitude of `|000000000⟩`
   (and of nothing else) by $e^{-i\beta}$. It uses the same X-then-multi-controlled-gate
   trick as Grover's oracle.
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
are not routes. The only way in is through the 0.3% that Grover leaves there (§5).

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
| **A** | Siem Reap → Battambang → Kampot (and reverse) | **1039.1 km** | 33.23% | **96.93%** |
| B | Battambang → Siem Reap → Kampot (and reverse) | 1054.5 km | 33.23% | 2.56% |
| C | Siem Reap → Kampot → Battambang (and reverse) | 1452.9 km | 33.23% | 0.05% |
| invalid | – | – | 0.32% | 0.46% |

**The invalid share grows slightly, from 0.32% to 0.46%.** The mixer reflects about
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
- **96.93% for tour A:** QAOA is approximate with p = 2 layers (p = 1 gave 92.8%).
- **2.56% for tour B:** B is only 15.4 km longer than A, so QAOA can hardly tell them
  apart. C is 414 km longer and is pushed down to 0.05%.
- **0.46% invalid after QAOA:** inherited from Grover's 0.32%, which QAOA can only
  change through Grover's state, so it stays close.

The details are in [qaoa.md §6](qaoa.md#6-results-for-k--3), "What these percentages
mean". The noise stage starts from these numbers: at noise level 0 it should reproduce
them exactly.

---

## 6. What the connection buys: GM-QAOA against standard QAOA

Standard QAOA is the same algorithm **without** the connection: it starts from all 512
bitstrings equally likely and mixes with RX on every qubit. Everything else is shared:
the cost layer, the optimiser, p = 2 and the random seed ([qaoa.md §6](qaoa.md#6-results-for-k--3)).

| | Start state | Mixer | P(valid) | P(optimal) |
|---|---|---|---|---|
| **GM-QAOA** (with Grover) | Grover's state, 99.7% valid | Grover mixer | **99.5%** | **96.9%** |
| Standard QAOA (without) | uniform, 1.2% valid | RX on every qubit | 5.4% | 2.7% |

Without Grover, about 95% of the measured bitstrings are not routes at all, because the
RX mixer moves probability between all 512 bitstrings, valid or not. Of the 96.9 − 2.7 =
94.2 points of extra P(optimal) that GM-QAOA reaches, all come from these two changes
(the start and the mixer), since nothing else differs.

---

## 7. The connection in the code

`run_gm_qaoa` in [qaoa.py:255](../src/quantum/qaoa.py#L255) joins the stages:

```python
circuit, _ = grover.grover_valid_routes(k)    # stage 1: the circuit U (the frames are not needed here)
U = as_one_gate(circuit)                      # U as one 512 x 512 matrix, because it is used 2p+1 times
return _optimise("gm_qaoa",
                 lambda angles: gm_qaoa_circuit(angles, p, U, distances, k),  # stage 2
                 distances, k, p, seed)
```

`gm_qaoa_circuit` ([qaoa.py:157](../src/quantum/qaoa.py#L157)) puts U first, then p
rounds of `cost_layer` and `grover_mixer(beta, U)`.
`grover_mixer` ([qaoa.py:137](../src/quantum/qaoa.py#L137)) builds U†, the phase on
`|0…0⟩`, and U.

The other places where stage 2 relies on stage 1:

| Line | What it uses from grover.py | Why |
|---|---|---|
| [qaoa.py:119](../src/quantum/qaoa.py#L119) | `encode_route` | to put each route's cost at the right bitstring |
| [qaoa.py:188](../src/quantum/qaoa.py#L188) | `encode_route` | to read each route's probability |
| [qaoa.py:234](../src/quantum/qaoa.py#L234) | `_frame` | so QAOA's frames have the same format as Grover's |

**Why U is turned into a matrix.** Every one of the ~1,900 expected-cost evaluations
applies U five times. Simulating Grover's 7 iterations (49 multi-controlled gates) five
times per evaluation would be much slower than multiplying by a 512 × 512 matrix that is
computed once (`as_one_gate`, [qaoa.py:244](../src/quantum/qaoa.py#L244)).

---

## 8. The connection in the web app

The **Grover then QAOA** tab shows both stages as one story:

- **Background run.** Pressing *Find routes* starts Grover and GM-QAOA in a separate
  worker process ([`web/quantum_job.py`](../web/quantum_job.py)). The rest of the page
  is usable meanwhile, and the result is saved, so each set of provinces is computed
  only once.
- **One animation.** The job joins Grover's frames and QAOA's frames into one list.
  Because both stages use the same frame format (§2), the map animates stage 1 (all
  tours grow together) straight into stage 2 (the long tours shrink).
- **Probabilities.** A chart and a table compare each tour **after Grover** and **after
  GM-QAOA**, like the before-and-after chart in §5.
- **Circuits.** The Grover circuit (U) and the QAOA circuits, including the mixer with
  U† and U, for the provinces the user chose.

---

## 9. What the connection costs

**Memory: why the quantum stages stop at k = 3.** Grover alone runs for k = 4 (16
qubits) in about 2 seconds. But QAOA turns U into one matrix, and for k = 4 that matrix
is $2^{16} \times 2^{16}$ entries, about **64 GB**. That is why `MAX_K = 3`
([qaoa.py:24](../src/quantum/qaoa.py#L24)).

**Circuit size on hardware.** On real hardware U cannot be a matrix: it has to be the
Grover circuit, gate by gate, and GM-QAOA needs it 2p + 1 = 5 times. For k = 3, Grover's
circuit alone, fitted to IBM's 127-qubit `FakeBrisbane` device, has **28,126 two-qubit
gates and depth 62,959** (`python -m src.quantum.grover`). Five copies would be roughly
**140,000 two-qubit gates** before counting the cost layers (an estimate: 5 × the
measured circuit). The noise and fake-device stage will measure this properly.

**Time.** GM-QAOA takes about 95 s for k = 3, against about 4 s for standard QAOA,
because every evaluation applies the 512 × 512 matrix U five times, and the optimiser
needs more evaluations (1,885 against 553).

---

## 10. References

- A. Bärtschi and S. Eidenbenz, "Grover Mixers for QAOA: Shifting Complexity from Mixer
  Design to State Preparation", *IEEE International Conference on Quantum Computing and
  Engineering (QCE)*, 2020. arXiv:2006.00354.
- L. K. Grover, "A fast quantum mechanical algorithm for database search", *Proceedings
  of the 28th ACM Symposium on Theory of Computing*, 1996.
- E. Farhi, J. Goldstone and S. Gutmann, "A Quantum Approximate Optimization Algorithm",
  2014. arXiv:1411.4028.
