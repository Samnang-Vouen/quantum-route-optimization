# Comparing the algorithms: accuracy and scaling

Code: [`web/app.py`](../web/app.py) (the Compare tab), [`src/scaling.py`](../src/scaling.py)
(how the work grows), [`src/quantum/figures.py`](../src/quantum/figures.py) (the charts)

This document compares every algorithm in the project on the same problem, the shortest
round trip from Phnom Penh through the chosen provinces, in two ways:

1. **Accuracy:** how likely each algorithm is to give the shortest route;
2. **Scaling:** how its work grows as more provinces are added.

The example is the same as in the other documents: Phnom Penh → {Siem Reap, Battambang,
Kampot} → Phnom Penh (k = 3 provinces), with p = 2 QAOA layers. Every number comes from
running the code. The charts are drawn by
[`make_compare_images.py`](make_compare_images.py); run
`python docs/make_compare_images.py` to redraw them (about 20 seconds).

---

## Contents

1. [The algorithms](#1-the-algorithms)
2. [The comparison table](#2-the-comparison-table)
3. [Chance of getting the shortest route](#3-chance-of-getting-the-shortest-route)
4. [How good are the fast classical methods?](#4-how-good-are-the-fast-classical-methods)
5. [How the work grows](#5-how-the-work-grows)
6. [Measured times](#6-measured-times)
7. [What a quantum advantage would need](#7-what-a-quantum-advantage-would-need)
8. [The comparison in the web app](#8-the-comparison-in-the-web-app)
9. [Using the code](#9-using-the-code)
10. [References](#10-references)

---

## 1. The algorithms

| Algorithm | Type | How it works | Always the shortest? |
|---|---|---|---|
| **Brute force** | classical | tries every order of the k provinces (k! routes) and keeps the shortest | **yes** (exact) |
| **Nearest neighbour** | classical | always drives to the nearest unvisited province, then back to Phnom Penh | no (greedy heuristic) |
| **2-opt** | classical | starts from the provinces in the order given, then reverses a stretch of the route whenever that makes it shorter, until no reversal helps | no (local search) |
| **Grover** | quantum | makes every valid route equally likely; it does not look at distances ([grover.md](grover.md)) | – (it finds valid routes, not the shortest) |
| **Grover then QAOA** | quantum | starts from Grover's state and moves the probability onto the shortest route ([qaoa.md](qaoa.md)) | no (probabilistic: each measurement can give a different route) |

The classical algorithms are **deterministic**: run them twice and they give the same
answer. The quantum algorithms are **probabilistic**: each run ends with a measurement,
and different runs can give different routes.

---

## 2. The comparison table

The Compare tab shows every algorithm in one table. For the example:

| Algorithm | Answer | Shortest? | How sure | Work done | Time |
|---|---|---|---|---|---|
| Brute force | 1,040.4 km | yes | always (exact) | 6 routes tried | 0.01 ms |
| Nearest neighbour | 1,040.4 km | yes | not always (fast heuristic) | 6 distances compared | < 0.01 ms |
| 2-opt | 1,040.4 km | yes | not always (heuristic) | 7 routes scored | 0.01 ms |
| Grover | all 3 tours equally likely (99.7% valid) | – (ignores distances) | finds valid routes, not the shortest | 7 iterations | 0.4 s (simulated) |
| Grover then QAOA | 1,040.4 km | yes | 93.5% of measurements give this tour | 799 cost evaluations | 8.4 s (simulated) |

(These are the web app's numbers, which list the same provinces in the distance table's
order, Battambang, Kampot, Siem Reap; that order gives QAOA 93.5% instead of the 95.0% of
the docs order, see [qaoa.md §4](qaoa.md#4-finding-the-angles).)

The table also shows how each algorithm's work grows (§5), the qubits (15 for both
quantum algorithms: 9 route qubits and 6 helpers) and the two-qubit gates on IBM's
FakeFez chip (15,038 for Grover, 78,432 for Grover then QAOA). With a noisy device chosen
in the sidebar, it adds a row for Grover then QAOA on that device.

**Two cautions when reading it:**

- **"Work done" is not one scale.** Each algorithm counts its own basic step: a route
  tried, a distance compared, a route scored, an iteration, a cost evaluation.
- **Quantum times are simulation times** on a laptop: how long it takes to *simulate* the
  circuit classically, not how long a quantum computer would take. They cannot be compared
  with the classical times as a race.

---

## 3. Chance of getting the shortest route

![Each algorithm's chance of getting the shortest route](images/compare/chance_of_shortest.png)

| Algorithm | Chance | Why |
|---|---|---|
| Brute force | **100%** | deterministic and exact |
| Nearest neighbour | **100%** here (0% on trips where its one answer is longer) | deterministic: always the same answer |
| 2-opt | **100%** here (0% on trips where its one answer is longer) | deterministic |
| Grover | **33.2%** | it ignores distances, so the shortest of the 3 tours gets an equal share: 99.7% ÷ 3 |
| Grover then QAOA | **95.0%** | the chance that one measurement is the shortest tour (in either direction) |
| … on FakeFez | **0.39%** | noise erases the result ([noise.md](noise.md)) |
| random guessing (dashed line) | **0.39%** | 2 of the 512 bitstrings are the shortest route (one per direction) |

**Deterministic against probabilistic.** For a classical algorithm the chance is all or
nothing: it gives the same answer every time, right or wrong. For a quantum algorithm it is
a probability per measurement, so in practice the circuit is run many times and the
answer that comes up most often is kept. With 95% per measurement, a handful of runs is
enough; with 0.39% (FakeFez), the shortest route comes up no more often than any other
bitstring pattern.

**The formulas behind the bars.**

- Grover: every valid route has the same probability, so the shortest tour (2 of the k!
  routes) gets $P(\text{valid}) \times 2 / k!$, here 99.7% × 2/6 = 33.2%.
- Random guessing: a random bitstring of the k² route qubits is the shortest route with
  probability $2 / 2^{k^2}$, here 2/512 = 0.39%. For 4 provinces it is 2/65,536 = 0.003%.

With 4 provinces (12 tours) the picture changes: Grover gives each tour 8.3%, and Grover
then QAOA puts only 22–40% on the shortest tour, though that is still its most likely
answer ([qaoa.md §7](qaoa.md#7-number-of-provinces-what-works)).

---

## 4. How good are the fast classical methods?

On one trip a heuristic is simply right or wrong. Over many trips it has a success rate.
On **500 random trips of 3 to 8 provinces**, each compared with brute force:

| Algorithm | Not the shortest | When wrong, longer by (average) | Worst case |
|---|---|---|---|
| Nearest neighbour | **74.6%** of trips | +8.3% | +26.8% |
| 2-opt | **7.4%** of trips | +3.1% | +15.0% |

- **Nearest neighbour is fast but usually not the shortest.** An early cheap leg can
  force a long one later, typically the drive back to Phnom Penh.
- **2-opt is much better.** Reversing a stretch removes routes that cross themselves,
  which fixes most of nearest neighbour's mistakes. It still stops at a *local* best: a
  route that no single reversal improves, which is not always the shortest overall.

---

## 5. How the work grows

![How the work grows with the number of provinces, on a log scale](images/compare/scaling.png)

The chart counts **work in each algorithm's own basic step**, from 2 to 10 provinces, on a
**log scale** (each grid line is 100 times the one below). The ring marks the example
(k = 3); the shaded region (k ≤ 4) is where the quantum algorithms are simulated in this
project.

| Provinces k | Brute force: routes tried | Nearest neighbour: distances compared | 2-opt: routes scored | **Grover, this project: oracle calls** | Grover, ideal encoding (theory) |
|---|---|---|---|---|---|
| 2 | 2 | 3 | 2 | 2 | 1 |
| 3 | 6 | 6 | 4 | 7 | 1 |
| 4 | 24 | 10 | 7 | 41 | 3 |
| 5 | 120 | 15 | 31 | 415 | 8 |
| 6 | 720 | 21 | 46 | 7,672 | 21 |
| 7 | 5,040 | 28 | 85 | 262,488 | 55 |
| 8 | 40,320 | 36 | 57 | 16.8 million | 157 |
| 9 | 362,880 | 45 | 109 | 2.0 billion | 473 |
| 10 | 3.6 million | 55 | 91 | **464 billion** | 1,496 |

**Where the numbers come from.**

| Series | Formula | Source |
|---|---|---|
| Brute force | k! | exact: the count `brute_force` reports |
| Nearest neighbour | k(k + 1)/2 | measured: it compares the distance to every unvisited province, k + (k − 1) + … + 1 |
| 2-opt | 1 + passes × k(k − 1)/2 | measured: each pass scores every possible reversal; the number of passes depends on the trip, so this line is not smooth |
| Grover, this project | ⌊π/4 · √(2^(k²) / k!)⌋ | exact: `grover.grover_iterations(k)` |
| Grover, ideal encoding | ⌊π/4 · √(k!)⌋ | theory only (§7) |

Nearest neighbour and 2-opt were run on trips that start with the example's provinces and
then add the provinces nearest to Phnom Penh (`scaling.growing_trips`). In the web app the
trips start with the user's provinces, so the user's own trip is one of the points.

**Why steps, not seconds.** The quantum times in this project are simulation times on a
laptop. A step count is the same on any computer, and for the quantum algorithms it is the
number that would matter on a real quantum computer: how many times the oracle (the
circuit) has to run.

**What one step costs.** The steps are not equally expensive:

| Step | Cost of one step |
|---|---|
| Brute force: one route | k + 1 additions |
| Nearest neighbour: one distance | one comparison |
| 2-opt: one route | k + 1 additions |
| Grover: one oracle call (iteration) | a circuit of 4k² multi-controlled gates plus the diffuser: on FakeFez about 2,100 two-qubit gates for k = 3 and 6,500 for k = 4 |

So in basic operations the classical methods are even cheaper relative to Grover than the
chart shows.

### What the growth shows

- **Grover in this project grows faster than brute force.** From 4 provinces on, it needs
  more oracle calls (41) than brute force tries routes (24), and by 10 provinces it is
  464 billion against 3.6 million. The reason is the encoding: Grover searches all
  $2^{k^2}$ patterns of the k² route qubits, and only k! of them are routes, so
  $\sqrt{2^{k^2}/k!}$ grows faster than k!.
- **Brute force grows like k!**, which is why it stops at 9 provinces in the app (362,880
  routes; 10 would be 3.6 million).
- **Nearest neighbour and 2-opt grow only like k²** (steps) or k³ (operations), so they run
  for all 24 provinces in milliseconds, at the price of not always being right (§4).

---

## 6. Measured times

Measured on the development laptop, best of three runs, without recording the animation
(`record_frames=False`). For small trips the times are dominated by setting up the
distance table (about 0.2 ms), not by the algorithm.

| Provinces k | Brute force | Nearest neighbour | 2-opt |
|---|---|---|---|
| 3 | 0.2 ms | 0.2 ms | 0.2 ms |
| 5 | 0.3 ms | 0.2 ms | 0.2 ms |
| 7 | 4.4 ms | 0.2 ms | 0.3 ms |
| 9 | **363 ms** | 0.6 ms | 0.4 ms |
| 12 | not run (479 million routes) | 0.3 ms | 0.5 ms |
| 16 | not run | 0.3 ms | 0.9 ms |
| 20 | not run | 0.3 ms | 1.7 ms |
| 24 | not run | 0.4 ms | 3.3 ms |

The quantum algorithms, **simulated** on the same laptop:

| Provinces k | Grover (simulation) | Grover then QAOA (simulation and training) | Chance of the shortest tour |
|---|---|---|---|
| 2 | 0.25 s | 1.5 s | 98.6% (only one tour) |
| 3 | 0.07 s | 8.2 s | 95.0% |
| 4 | 0.03 s | 2.2 s | 27.9% |

These times measure the simulation method, not the algorithm. For k ≤ 3 the code simulates
the circuit with a 512 × 512 matrix; for k = 4 it switches to a faster state-vector method
([qaoa.md §3.3](qaoa.md#33-the-whole-gm-qaoa-circuit)), which is why 4 provinces is faster
than 3. On a quantum computer the relevant cost would be the number of circuit runs: about
800 cost evaluations × 1,000 shots for QAOA's training.

---

## 7. What a quantum advantage would need

The usual picture of quantum advantage shows a classical curve that grows very fast and a
quantum curve that grows more slowly, crossing at some problem size. For Grover's search
the promised gain is **quadratic**: √N oracle calls instead of N tries. Whether a project
gets that gain depends on what N is.

| Encoding | Patterns searched (N) | Valid routes (M) | Grover's oracle calls ≈ π/4 · √(N/M) | Against brute force (k!) |
|---|---|---|---|---|
| **One-hot** (this project: qubit i·k + t = "province i at stop t") | $2^{k^2}$ | k! | $\sqrt{2^{k^2}/k!}$ | **more** steps from k = 4 on |
| **Ideal** (one pattern per route, e.g. routes numbered in binary) | k! | marked routes only | about √(k!) | quadratically fewer |

- **This project uses one-hot on purpose.** QAOA's cost layer needs each qubit to mean
  "province i at stop t", so that the route length becomes a formula over the qubits
  ([qaoa.md §2.2](qaoa.md#22-the-cost-as-a-formula-over-the-qubits-qubo)). The price is a
  search space of $2^{k^2}$ patterns, almost all of them invalid, and that is what Grover
  pays for.
- **Even the ideal encoding** gives only a quadratic gain over brute force, not over the
  best classical methods: dynamic programming solves the problem exactly in about k² · 2^k
  steps, and heuristics like 2-opt are far cheaper still.
- **Each oracle call is a large circuit,** so a step count is not the whole cost.
- **On today's hardware the result is lost to noise:** the k = 3 circuit needs 78,432
  two-qubit gates on FakeFez, and its output is random ([noise.md](noise.md)). An advantage
  would need error-corrected quantum computers.

**In short:** this project does not show a quantum advantage, and its comparison explains
why. It shows what the quantum algorithms do correctly (Grover finds the valid routes,
QAOA picks the shortest with high probability on a perfect machine), and what stands
between them and an advantage: the encoding, the cost of each step, and noise.

---

## 8. The comparison in the web app

The **Compare** tab shows, from top to bottom:

1. **The shortest route** on the map (from brute force; with more than 9 provinces, the
   better of nearest neighbour and 2-opt).
2. **All algorithms compared**: the table of §2, with a row for the noisy device chosen in
   the sidebar.
3. **Chance of getting the shortest route**: the chart of §3. With more than 9 provinces
   brute force does not run, the shortest route is not known, and a note replaces the chart.
4. **How the work grows with the number of provinces**: the chart of §5, for trips that
   start with the chosen provinces, with a short "What the growth shows" list.

---

## 9. Using the code

```python
from src import data, scaling

work = scaling.work(["Siem Reap", "Battambang", "Kampot"], data.distance_matrix())
work["brute_force"][10]        # 3628800
work["grover"][10]             # 464203219424
work["grover_ideal"][10]       # 1496
scaling.growing_trips(["Siem Reap", "Battambang", "Kampot"], data.distance_matrix())[5]
                               # the example's 3 provinces, then the 2 nearest to Phnom Penh
```

`python -m src.scaling` prints the table of §5. The charts are
`figures.compare_chart(bars, random_level, title)` and
`figures.scaling_chart(work, current_k, simulated_max_k, title)`.

---

## 10. References

- L. K. Grover, "A fast quantum mechanical algorithm for database search", *Proceedings
  of the 28th ACM Symposium on Theory of Computing*, 1996. arXiv:quant-ph/9605043.
- M. A. Nielsen and I. L. Chuang, *Quantum Computation and Quantum Information*,
  Cambridge University Press, chapter 6 (quantum search and its quadratic speedup).
- A. Lucas, "Ising formulations of many NP problems", *Frontiers in Physics* 2:5, 2014
  (the one-hot encoding of the travelling salesman problem).
- G. A. Croes, "A method for solving traveling-salesman problems", *Operations Research*
  6(6), 1958 (the reversal move behind 2-opt).
- D. J. Rosenkrantz, R. E. Stearns and P. M. Lewis, "An analysis of several heuristics for
  the traveling salesman problem", *SIAM Journal on Computing* 6(3), 1977 (nearest
  neighbour and other construction heuristics).
- M. Held and R. M. Karp, "A dynamic programming approach to sequencing problems",
  *Journal of the Society for Industrial and Applied Mathematics* 10(1), 1962 (the exact
  k² · 2^k method mentioned in §7).
- J. Preskill, "Quantum Computing in the NISQ era and beyond", *Quantum* 2:79, 2018.
