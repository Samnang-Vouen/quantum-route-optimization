# Comparing the algorithms: classical against GM-QAOA

Code: [`web/app.py`](../web/app.py) (the Compare tab), [`web/compare_view.py`](../web/compare_view.py)
(its distance, time and growth charts), [`src/scaling.py`](../src/scaling.py) (how the
work grows), [`src/quantum/figures.py`](../src/quantum/figures.py) (the chance chart)

This document compares the project's algorithms on the same problem, the shortest round
trip from Phnom Penh through the chosen provinces. There are **three classical
algorithms and one quantum algorithm**:

- classical: **brute force**, **nearest neighbour** and **2-opt**;
- quantum: **GM-QAOA** (QAOA with the Grover mixer).

**Grover is not a separate competitor.** It is stage 1 *inside* GM-QAOA: it prepares the
starting state (every valid route equally likely) and it is used again inside every
mixer ([grover_qaoa_connection.md](grover_qaoa_connection.md)). On its own, Grover only
finds valid routes and ignores distances, so it does not solve the round-trip problem;
the comparison therefore uses GM-QAOA only. Grover's own cost still counts: it is
part of GM-QAOA's work (§5).

The comparison is done in **two steps**, as in the web app:

1. **The classical algorithms against each other**, to pick the classical reference.
   That is **brute force**, the only classical algorithm guaranteed to find the
   shortest route: an exact search, like GM-QAOA.
2. **Brute force against GM-QAOA**, in four ways: route length (distance), chance of
   the shortest route (probability), time, and how the work grows.

The example is the same as in the other documents: Phnom Penh → {Siem Reap, Battambang,
Kampot} → Phnom Penh (k = 3 provinces), with p = 2 QAOA layers. Every number comes from
running the code. The charts are drawn by
[`make_compare_images.py`](make_compare_images.py); run
`python docs/make_compare_images.py` to redraw them (about 20 seconds).

---

## Contents

1. [The algorithms](#1-the-algorithms)
2. [Step 1: the classical algorithms, and the reference](#2-step-1-the-classical-algorithms-and-the-reference)
3. [Step 2: brute force against GM-QAOA](#3-step-2-brute-force-against-gm-qaoa)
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
| **GM-QAOA** | quantum | Grover makes every valid route equally likely, then p = 2 rounds of a cost layer and a Grover mixer move the probability onto the shortest route ([qaoa.md](qaoa.md)) | no (probabilistic: each measurement can give a different route) |

The classical algorithms are **deterministic**: run them twice and they give the same
answer. GM-QAOA is **probabilistic**: each run ends with a measurement, and different
runs can give different routes.

**Nearest neighbour and 2-opt are different algorithms.** Nearest neighbour *builds* a
route greedily and never revises a choice. 2-opt *improves* a given route (here, the
provinces in the order chosen) by reversing stretches until no reversal helps. They often
agree on small trips, where there are only 1 to 12 tours to choose from (§4).

---

## 2. Step 1: the classical algorithms, and the reference

For the example:

| Algorithm | Route | Steps until done | Chance of the shortest | Time | Time complexity |
|---|---|---|---|---|---|
| **Brute force** | 1,040.4 km | 6 routes tried | 100% | µs | O(k!) |
| Nearest neighbour | 1,040.4 km | 6 distances compared | 100% here | µs | O(k²) |
| 2-opt | 1,040.4 km | 4 routes scored | 100% here | µs | O(k²) per pass |

All three find the shortest route here, in microseconds. **Brute force is the
reference**: it tries every route, so its answer is *guaranteed* to be the shortest.
Nearest neighbour and 2-opt are faster on large trips but are not guaranteed: on other
trips they return a longer route (§4). In the web app at most 4 provinces can be chosen,
so brute force always runs (24 routes at most).

**"Steps until done" is not one scale.** Each algorithm counts its own basic step: a route
tried, a distance compared, a route scored.

---

## 3. Step 2: brute force against GM-QAOA

| | Brute force | GM-QAOA (ideal simulator) | GM-QAOA on FakeFez (today's IBM chip) |
|---|---|---|---|
| **Route** | 1,040.4 km | 1,040.4 km (its most likely route) | random |
| **Chance of the shortest route** | 100% (exact) | **95.0%** per measurement | **0.39%**, the same as random guessing |
| **Steps until done** | 6 routes tried | about 800 cost evaluations (training), each running the circuit with 5 × 7 = 35 Grover iterations | same circuit |
| **Time** | microseconds | about 8 s (simulated on a laptop) | – |
| **Time complexity** | O(k!) | O(p · √(2^(k²) / k!)) oracle calls per run | – |
| **Qubits / two-qubit gates** | – | 15 qubits (9 route + 6 helpers), 78,432 two-qubit gates on FakeFez | same |

(Numbers in the web app can differ slightly: it lists the same provinces in the distance
table's order, Battambang, Kampot, Siem Reap, which gives GM-QAOA 93.5% instead of
95.0%, see [qaoa.md §4](qaoa.md#4-finding-the-angles).)

![Brute force and GM-QAOA: chance of getting the shortest route](images/compare/chance_of_shortest.png)

**Deterministic against probabilistic.** For brute force the chance is all or nothing,
and here it is always right. For GM-QAOA it is a probability per measurement, so in
practice the circuit is run many times and the route that comes up most often is kept.
With 95% per measurement, a handful of runs is enough; with 0.39% (FakeFez), the shortest
route comes up no more often than any other bitstring.

**Random guessing** (dashed line): a random bitstring of the k² route qubits is the
shortest route with probability $2 / 2^{k^2}$ (one per direction), here 2/512 = 0.39%. For
4 provinces it is 2/65,536 = 0.003%.

**With 4 provinces** (12 tours) GM-QAOA puts only 20–40% on the shortest tour, though that
is still its most likely answer ([qaoa.md §7](qaoa.md#7-number-of-provinces-what-works)),
while brute force still needs only 24 routes.

**With noise mitigation** (web app checkbox, [mitigation.md](mitigation.md)), GM-QAOA's
noisy result improves only when there are few errors per run: for 3 provinces with
two-qubit gate noise p = 10⁻⁵, from 51.5% to 91.4%. On today's FakeFez (about 275 errors
per run) it stays random.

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
(k = 3); the shaded region (k ≤ 4) is where GM-QAOA is simulated in this project.

GM-QAOA's work is counted in **oracle calls per run**: one run uses Grover's circuit
2p + 1 = 5 times (once to prepare the state, then U† and U in each of the p = 2 mixers),
and Grover's circuit makes ⌊π/4 · √(2^(k²) / k!)⌋ oracle calls.

| Provinces k | Brute force: routes tried | Nearest neighbour: distances compared | 2-opt: routes scored | **GM-QAOA, this project: oracle calls per run** | GM-QAOA, ideal encoding (theory) |
|---|---|---|---|---|---|
| 2 | 2 | 3 | 2 | 10 | 5 |
| 3 | 6 | 6 | 4 | 35 | 5 |
| 4 | 24 | 10 | 7 | 205 | 15 |
| 5 | 120 | 15 | 31 | 2,075 | 40 |
| 6 | 720 | 21 | 46 | 38,360 | 105 |
| 7 | 5,040 | 28 | 85 | 1.3 million | 275 |
| 8 | 40,320 | 36 | 57 | 84 million | 785 |
| 9 | 362,880 | 45 | 109 | 10.1 billion | 2,365 |
| 10 | 3.6 million | 55 | 91 | **2.3 trillion** | 7,480 |

These are the steps of **one** run. Training the angles takes about 800 runs (cost
evaluations), and every run is measured many times (shots).

**Where the numbers come from.**

| Series | Formula | Source |
|---|---|---|
| Brute force | k! | exact: the count `brute_force` reports |
| Nearest neighbour | k(k + 1)/2 | measured: it compares the distance to every unvisited province, k + (k − 1) + … + 1 |
| 2-opt | 1 + passes × k(k − 1)/2 | measured: each pass scores every possible reversal; the number of passes depends on the trip, so this line is not smooth |
| GM-QAOA, this project | (2p + 1) · ⌊π/4 · √(2^(k²) / k!)⌋ | exact: 5 × `grover.grover_iterations(k)` |
| GM-QAOA, ideal encoding | (2p + 1) · ⌊π/4 · √(k!)⌋ | theory only (§7) |

Nearest neighbour and 2-opt were run on trips that start with the example's provinces and
then add the provinces nearest to Phnom Penh (`scaling.growing_trips`). In the web app the
trips start with the user's provinces, so the user's own trip is one of the points.

**Why steps, not seconds.** The quantum times in this project are simulation times on a
laptop. A step count is the same on any computer, and for GM-QAOA it is the number that
would matter on a real quantum computer: how many times the oracle has to run.

**What one step costs.** The steps are not equally expensive:

| Step | Cost of one step |
|---|---|
| Brute force: one route | k + 1 additions |
| Nearest neighbour: one distance | one comparison |
| 2-opt: one route | k + 1 additions |
| GM-QAOA: one oracle call (a Grover iteration) | a circuit of 4k² multi-controlled gates plus the diffuser: on FakeFez about 2,100 two-qubit gates for k = 3 and 6,500 for k = 4 |

So in basic operations the classical methods are even cheaper relative to GM-QAOA than
the chart shows.

### What the growth shows

- **GM-QAOA in this project grows faster than brute force.** Already at 2 provinces one
  run needs more oracle calls (10) than brute force tries routes (2); by 10 provinces it is
  2.3 trillion per run against 3.6 million routes. The reason is the encoding: the Grover
  part searches all $2^{k^2}$ patterns of the k² route qubits, and only k! of them are
  routes, so $\sqrt{2^{k^2}/k!}$ grows faster than k!.
- **Brute force grows like k!**, but for the trips the app allows (at most 4 provinces)
  that is at most 24 routes: microseconds.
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
| 12 | 479 million routes: too slow | 0.3 ms | 0.5 ms |
| 16 | too slow | 0.3 ms | 0.9 ms |
| 20 | too slow | 0.3 ms | 1.7 ms |
| 24 | too slow | 0.4 ms | 3.3 ms |

(The web app allows at most 4 provinces; the larger trips were measured with the code
directly.)

GM-QAOA, **simulated** on the same laptop (Grover's stage included):

| Provinces k | GM-QAOA (simulation and training) | Chance of the shortest tour |
|---|---|---|
| 2 | 1.5 s | 98.6% (only one tour) |
| 3 | 8.2 s | 95.0% |
| 4 | 2.2 s | 27.9% |

These times measure the simulation method, not the algorithm. For k ≤ 3 the code simulates
the circuit with a 512 × 512 matrix; for k = 4 it switches to a faster state-vector method
([qaoa.md §3.3](qaoa.md#33-the-whole-gm-qaoa-circuit)), which is why 4 provinces is faster
than 3. On a quantum computer the relevant cost would be the number of circuit runs: about
800 cost evaluations × 1,000 shots for QAOA's training.

---

## 7. What a quantum advantage would need

The usual picture of quantum advantage shows a classical curve that grows very fast and a
quantum curve that grows more slowly, crossing at some problem size. GM-QAOA's search
is built on Grover's, whose promised gain is **quadratic**: √N oracle calls instead of N
tries. Whether a project gets that gain depends on what N is.

| Encoding | Patterns searched (N) | Valid routes (M) | Oracle calls of the Grover part ≈ π/4 · √(N/M) | Against brute force (k!) |
|---|---|---|---|---|
| **One-hot** (this project: qubit i·k + t = "province i at stop t") | $2^{k^2}$ | k! | $\sqrt{2^{k^2}/k!}$ | **more** steps from k = 4 on |
| **Ideal** (one pattern per route, e.g. routes numbered in binary) | k! | marked routes only | about √(k!) | quadratically fewer |

- **This project uses one-hot on purpose.** QAOA's cost layer needs each qubit to mean
  "province i at stop t", so that the route length becomes a formula over the qubits
  ([qaoa.md §2.2](qaoa.md#22-the-cost-as-a-formula-over-the-qubits-qubo)). The price is a
  search space of $2^{k^2}$ patterns, almost all of them invalid, and that is what the
  Grover part of GM-QAOA pays for.
- **Even the ideal encoding** gives only a quadratic gain over brute force, not over the
  best classical methods: dynamic programming solves the problem exactly in about k² · 2^k
  steps, and heuristics like 2-opt are far cheaper still.
- **Each oracle call is a large circuit,** so a step count is not the whole cost.
- **On today's hardware the result is lost to noise:** the k = 3 circuit needs 78,432
  two-qubit gates on FakeFez, and its output is random ([noise.md](noise.md)). An advantage
  would need error-corrected quantum computers.

**In short:** this project does not show a quantum advantage, and its comparison explains
why. It shows what GM-QAOA does correctly (its Grover stage finds the valid routes, and
its QAOA rounds pick the shortest with high probability on a perfect machine), and what
stands between it and an advantage: the encoding, the cost of each step, and noise.

**Why the simulation stops at 4 provinces.** k provinces need k² route qubits plus 2k
helpers, and a simulator stores 2ⁿ numbers for n qubits: 24 qubits (0.27 GB) for 4
provinces, 35 qubits (550 GB) for 5. A real chip has enough qubits (FakeFez has 156), but
its noise already erases 3 provinces.

---

## 8. The comparison in the web app

At most **4 provinces** can be chosen (`MAX_PROVINCES` = `qaoa.MAX_K`), so every method,
brute force included, runs on every trip. The **Compare** tab shows the shortest route
on the map and, from top to bottom:

1. **Classical algorithms**: brute force, nearest neighbour and 2-opt in one table (route,
   steps until done, chance of the shortest, time, time complexity), and a green box
   naming **brute force** as the best classical algorithm, with a line when the faster
   heuristics happened to find the same route (§2).
2. **Best classical vs GM-QAOA**: brute force, GM-QAOA (ideal) and GM-QAOA on the device
   chosen in the device box, in the same table, then four tabs:
   - **Distance**: extra km of each route compared with the shortest;
   - **Probability**: the chance chart of §3 and the probability of every tour;
   - **Time**: the time each took, on a log scale (GM-QAOA's is simulation time);
   - **Growth**: the chart and table of §5, for trips that start with the chosen
     provinces.
3. **All details** (collapsed): the full table, with qubits and two-qubit gates on FakeFez.
4. **Summary**: three lines.

The device box (Ideal, depolarizing noise, two-qubit gate noise, FakeFez) and the **Apply
noise mitigation** checkbox change GM-QAOA's noisy row ([noise.md §8](noise.md#8-the-noise-in-the-web-app)).

---

## 9. Using the code

```python
from src import data, scaling

work = scaling.work(["Siem Reap", "Battambang", "Kampot"], data.distance_matrix())
work["brute_force"][10]        # 3628800
work["grover"][10]             # 464203219424 Grover iterations; GM-QAOA: 5 times this per run
work["grover_ideal"][10]       # 1496
scaling.growing_trips(["Siem Reap", "Battambang", "Kampot"], data.distance_matrix())[5]
                               # the example's 3 provinces, then the 2 nearest to Phnom Penh
```

`python -m src.scaling` prints the classical and Grover columns of §5 (GM-QAOA is 5 times
the Grover column). The charts are `figures.compare_chart(bars, random_level, title)`
and, in [`web/compare_view.py`](../web/compare_view.py), `distance_chart`, `time_chart`
and `scaling_chart(work, current_k, simulated_max_k, title)` (with `work["gm_qaoa"]`
added as in `web/app.py` `scaling_work`).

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
