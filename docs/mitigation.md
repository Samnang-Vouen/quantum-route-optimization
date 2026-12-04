# Error mitigation: which method, and how far it can go

Related: [noise.md](noise.md) (the noisy devices and the results this document starts
from), [qaoa.md](qaoa.md) (GM-QAOA).

[noise.md](noise.md) shows that noise wipes out the quantum answer: for 3 provinces on
today's hardware, GM-QAOA's output is no better than random guessing. **Error
mitigation** tries to get a better answer *out of the same noisy runs*, by running extra
circuits and/or post-processing the measurements. It is not error *correction*: no extra
qubits, no fault tolerance, and, as §2 shows, a cost that grows exponentially with the
noise.

This document answers three questions:

1. How much noise is there to mitigate? (§1)
2. How much noise *can* mitigation remove? (§2)
3. Which methods suit this project, and in which order? (§3 to §5)

**Short answer:** use **post-selection on valid routes** first (free, and the best fit
for this problem), then **zero-noise extrapolation** for the devices with a few errors
per run, and treat **readout mitigation** as optional. No method rescues 3 provinces on
today's FakeFez; that is a result worth reporting, not a failure of the project (§6).

All numbers come from running the project's code (`noise.sweep`, p = 2 QAOA layers):
**k = 2** is Battambang and Siem Reap, **k = 3** is Banteay Meanchey, Kampong Chhnang and
Kep.

---

## Contents

1. [How much noise there is](#1-how-much-noise-there-is)
2. [The limit: errors per run](#2-the-limit-errors-per-run)
3. [The methods](#3-the-methods)
4. [What each method would give here](#4-what-each-method-would-give-here)
5. [Recommendation](#5-recommendation)
6. [What this means for the project](#6-what-this-means-for-the-project)
7. [References](#7-references)

---

## 1. How much noise there is

What matters is not the error rate of one gate but the **expected number of errors in
one run of the circuit**,

$$\lambda = \sum_{\text{gates}} (\text{error rate of that gate}),$$

because a run survives without any error with probability

$$f = e^{-\lambda}.$$

The circuits are large once compiled for FakeFez (its native gates and its wiring add
many gates):

| | Two-qubit gates (`cz`) | Noisy one-qubit gates |
|---|---|---|
| k = 2, Grover | 587 | – |
| k = 2, GM-QAOA | 3,083 | 5,794 |
| k = 3, Grover | 15,038 | 30,137 |
| k = 3, GM-QAOA | 78,432 | 157,042 |

Expected errors per run, λ:

| Device | k = 2 Grover | k = 2 GM-QAOA | k = 3 Grover | k = 3 GM-QAOA |
|---|---|---|---|---|
| FakeFez ÷ 100 (future) | 0.02 | 0.11 | 0.53 | 2.75 |
| FakeFez ÷ 10 (future) | 0.20 | 1.13 | 5.3 | 27.5 |
| **FakeFez (today)** | **2.0** | **11.3** | **53** | **275** |
| Two-qubit gate noise p = 1e-5 | 0.006 | 0.03 | 0.15 | 0.78 |
| Two-qubit gate noise p = 1e-3 (today) | 0.59 | 3.1 | 15 | 78 |

FakeFez's median errors: `cz` 0.39%, `sx` 0.023%, readout 0.76%. So almost all of λ
comes from the two-qubit gates.

---

## 2. The limit: errors per run

Every general-purpose mitigation method has to undo the damage of λ errors, and its
cost grows like **e^(cλ)**, for some constant c of about 2 or more. This is not a weakness
of one method: it is a proven limit for all of them (Takagi et al. 2022; Quek et al.
2024).

A simple way to see it: the surviving signal is a fraction f = e^(−λ) of the output. To
measure a signal of size f above the shot noise you need about 1/f² shots, so

$$\text{extra shots} \approx e^{2\lambda}.$$

| λ | e^(2λ) | Feasible? |
|---|---|---|
| 0.5 | 2.7 | yes |
| 1 | 7 | yes |
| 3 | 400 | yes, but costly |
| 5 | 22,000 | barely |
| 11 (k = 2 GM-QAOA, FakeFez) | 3.6 × 10⁹ | no |
| 275 (k = 3 GM-QAOA, FakeFez) | 10²³⁹ | no, never |

**Rule of thumb: mitigation works up to λ of about 2 to 3**, sometimes 5. Above that, the
only fix is fewer errors: fewer gates or better gates.

---

## 3. The methods

### 3.1 Post-selection on valid routes (symmetry verification)

**Idea.** Every measured bitstring is a k × k grid of 0s and 1s
([grover.md](grover.md)). A valid route has exactly one 1 in every row and every
column. Noise produces invalid grids that no error-free run could give, so **throw away
every shot that is not a valid route**. This is the problem-specific version of
*symmetry verification* (Bonet-Monroig et al. 2018; McArdle et al. 2019).

**Why it helps.** In the noise model of the project, a run either works (probability f)
or gives a random bitstring. Only k! of the 2^(k²) bitstrings are valid, so a random
bitstring is almost always thrown away:

| | k = 2 | k = 3 | k = 4 |
|---|---|---|---|
| valid share of random bitstrings, k!/2^(k²) | 2/16 = 12.5% | 6/512 = 1.2% | 24/65,536 = 0.04% |
| noise removed by post-selection | 8× | 85× | 2,730× |

After post-selection, the share of good runs among the kept shots is

$$f' = \frac{f}{f + (1 - f)\,k!/2^{k^2}},$$

so post-selection **buys about ln(2^(k²)/k!) errors per run**: about 4.4 for k = 3.

**Cost.** No extra circuits. You keep only a fraction P(valid) of the shots, so you need
1/P(valid) times as many shots (about 5× at λ = 2.35 for k = 3).

**Limits.** It cannot tell *which* valid route is right: an error that turns one valid
route into another valid route passes the check. On real hardware errors are not fully
random, so the gain is smaller than the formula above.

### 3.2 Zero-noise extrapolation (ZNE)

**Idea.** Run the same circuit at several **amplified** noise levels (λ, 3λ, 5λ), measure
the quantity you care about (for example the chance of the shortest tour), fit a curve,
and **extrapolate back to λ = 0** (Temme et al. 2017; Kandala et al. 2019).

**How the noise is amplified.**

- On hardware: **gate folding**. Replace a gate G by G G† G: the same operation, three
  times the errors (Giurgica-Tiron et al. 2020).
- In this project's simulator it can be done directly: run the noise model with p × 3
  and p × 5. That is faster (folding would triple a circuit that already has 78,432
  `cz`), but it is only possible in simulation.

**Cost.** One run per noise level, so 3× the simulation time for three levels. The
extrapolation also amplifies shot noise (§2), so it only works at small λ.

**Limits.** The fit can overshoot (probabilities below 0 or above 1) when λ is large.
Also, in this project's *estimated* method the output is f × ideal + (1 − f) × random
*by construction*, so exponential extrapolation recovers the ideal result exactly. That
says nothing about real hardware. **Only apply ZNE to devices that are really simulated**
(the "simulated" and "trajectories" methods in [noise.md §3](noise.md#3-simulated-or-estimated)).

### 3.3 Readout error mitigation

**Idea.** Measure how often each qubit is read wrong (prepare |0⟩ and |1⟩, count the
mistakes), then undo those mistakes in the measured probabilities by inverting each
qubit's 2 × 2 confusion matrix (the "tensored" method; M3, Nation et al. 2021, does it at
scale).

**Cost.** 2 calibration circuits (all |0⟩, all |1⟩), plus a cheap classical
correction. The project already has the forward version: `noise.misread` applies
FakeFez's readout errors, so the inverse is short.

**Limits.** It only fixes the last step, the measurement. On FakeFez the median readout
error is 0.76%, so on 9 route qubits about 6.6% of shots have a misread qubit. That is
small next to the gate errors, and on the future chips (÷ 10, ÷ 100) the readout error is
divided too. The depolarizing and two-qubit noise devices have **no** readout error, so
there is nothing to undo there.

### 3.4 Methods that do not fit here

- **Probabilistic error cancellation (PEC)** gives an unbiased answer but costs about
  γ^(2·gates) shots, which is even more than e^(2λ). It is only practical for small
  circuits.
- **Dynamical decoupling** fills idle time with pulses that cancel slow noise. The
  simulator here has no idle-time noise (the circuits are not scheduled), so it would
  show no effect.
- **Pauli twirling** turns coherent errors into random ones so that the other methods
  work better. The project's noise models are already random (stochastic), so it changes
  nothing in simulation.

### 3.5 Not mitigation, but the strongest lever: a smaller circuit

Every method above fights against e^(2λ). Removing gates lowers λ itself: halving the
`cz` count halves λ, and multiplies the surviving signal by e^(λ/2). Options: a stronger
transpiler setting (`optimization_level=3`), a qubit layout that needs fewer SWAPs, or
fewer Grover iterations. Expect tens of percent from these, not the 100× that 3 provinces
on today's chip would need.

---

## 4. What each method would give here

### Post-selection, from the actual sweep results

For k = 3 the two shortest tours differ by only 21 m (1,020.526 and 1,020.547 km), and
GM-QAOA splits the probability almost evenly between them. So the fair measure is the
chance of **one of the two near-shortest tours**. Among valid routes, random guessing
gives 2/3 = 67%.

| Device (k = 3, GM-QAOA) | λ | P(valid) | Near-shortest, raw | Near-shortest, **after post-selection** |
|---|---|---|---|---|
| Ideal | 0 | 99.2% | 99.0% | **99.8%** |
| Two-qubit gate noise p = 1e-5 | 0.78 | 57.4% | 55.2% | **96%** |
| Depolarizing p = 1e-5 | 2.35 | 28.7% | 23.0% | **80%** |
| Two-qubit gate noise p = 3e-5 | 2.35 | 18.0% | 14.4% | **80%** |
| FakeFez ÷ 100 | 2.75 | 9.4% | 6.1% | 64% (random: 67%) |
| Two-qubit gate noise p = 1e-4 | 7.8 | 4.3% | 2.7% | 63% (random: 67%) |
| FakeFez (today) | 275 | 1.2% | 0.8% | 67% (= random) |

What it shows:

- **Post-selection turns a 55% answer into a 96% answer at λ = 0.78**, and an 18%-valid
  output into an 80% answer at λ = 2.35. For free.
- **It stops working at λ ≈ 3 to 4**, as §3.1 predicts (it buys about 4.4 errors per
  run). FakeFez ÷ 100 is just past that point.
- **For k = 2 it is trivial**: there is only one tour, so every valid shot is "the
  shortest". Show it only for k ≥ 3.

### Zero-noise extrapolation, expected

ZNE helps where post-selection alone is not enough and λ is still small: **k = 3 on
FakeFez ÷ 100 (λ = 2.75), two-qubit noise 3e-5 (λ = 2.35)**, and **k = 2 on FakeFez today
(Grover, λ = 2.0) and ÷ 10 (GM-QAOA, λ = 1.1)**. It cannot help at λ = 11 (k = 2 GM-QAOA
on FakeFez) or above. These are expectations from §2. They need to be measured once
it is built.

### Readout mitigation, expected

At most a few percentage points, and only on FakeFez today, where the gate errors
already dominate. For k = 2 Grover on FakeFez (λ = 2.0) it would be visible; elsewhere
it is lost in the gate noise.

---

## 5. Recommendation

| Order | Method | Use it for | Cost | Expected gain |
|---|---|---|---|---|
| **1** | **Post-selection on valid routes** | every device, k ≥ 3 | none (classical post-processing of the existing results) | large up to λ ≈ 3 |
| **2** | **Zero-noise extrapolation** | simulated / trajectory devices with 0.1 ≤ λ ≤ 3 | 3× the simulation time for those devices | large at small λ, none above λ ≈ 3 |
| 3 | Readout mitigation | FakeFez devices | negligible | small (a few percentage points) |
| – | Smaller circuit | every device | engineering work | tens of percent fewer errors |
| – | PEC, dynamical decoupling, twirling | not here | – | – (§3.4) |

**Why this order.**

1. **Post-selection** costs nothing, uses the structure of the problem (valid routes are
   known exactly), works on every device, and its effect is easy to explain on the
   page: "we throw away the measurements that are not routes".
2. **ZNE** is the standard general method and the one most often used on IBM hardware,
   but it costs simulation time and must be limited to the devices that are really
   simulated (§3.2).
3. **Readout mitigation** is standard practice and easy, but in this project it changes
   little, because gate errors dominate.

**In the web app** this is the **Apply noise mitigation** checkbox in the device box
(§5.1).

### 5.1 In the app: the "Apply noise mitigation" checkbox

The code is [src/quantum/mitigation.py](../src/quantum/mitigation.py); `noise.mitigated`
applies it to the saved noisy results. The app simulates only the devices it shows,
one background job per device; ticking the box adds the device's noisier partner for
ZNE (one more job, about 20 to 90 s for 3 provinces), then switches instantly. For every
noisy device it runs, in this order, every method that fits:

| Method | What it does | Which noise it works on | Devices in the app |
|---|---|---|---|
| **Readout correction** | multiplies the measured probabilities by the inverse of each qubit's calibrated read-error matrix | readout (measurement) errors only | FakeFez (the only device with readout errors), when it is really simulated: 2 provinces (for 3 and 4 its result is estimated) |
| **ZNE** (zero-noise extrapolation) | runs the same circuit with more noise and extrapolates to zero: E0 = (c · E1 − E2) / (c − 1), c = λ2 / λ1 | any gate noise: depolarizing, two-qubit, FakeFez gate errors and T1/T2 | depolarizing p and two-qubit p, using the next p (about 3p) as the noisier device; not p ≥ 0.1 (λ infinite). Not FakeFez: the app has only today's chip, and nothing noisier to extrapolate from |
| **Post-selection** | keeps only the measurements that are valid routes and renormalises | any noise that makes invalid bitstrings: all of them | every noisy device, GM-QAOA only, with 3 or more provinces. With 1 or 2 provinces there is only one tour, so post-selection would show 100% even for pure noise, and it is not used |

On the page the box adds one line, for example *"Mitigation: ZNE, post-selection ·
shortest tour 51.5% → 91.4% · uses 71.5% of the measurements"*. After post-selection the
random baseline is a random **valid** route (1 in 3 for 3 provinces), not a random
bitstring.

**Results** for 3 provinces (Banteay Meanchey, Kampot, Mondulkiri; ideal GM-QAOA:
93.3%), chance that GM-QAOA measures the shortest tour. The FakeFez ÷ 10 and ÷ 100 rows
come from the docs' future chips ([noise.md](noise.md)); the app has only today's chip:

| Device | λ (errors per run) | Without | With mitigation | Measurements kept |
|---|---|---|---|---|
| Two-qubit p = 1e-6 | 0.08 | 89.9% | 94.3% | 96.5% |
| Two-qubit p = 1e-5 | 0.78 | 51.5% | **91.4%** | 71.5% |
| Two-qubit p = 3e-5 | 2.35 | 12.3% | **62.6%** | 26.9% |
| Two-qubit p = 1e-4 | 7.8 | 1.4% | 30.8% (random: 33.3%) | 6.2% |
| Depolarizing p = 1e-6 | 0.24 | 81.1% | 94.3% | 92.0% |
| Depolarizing p = 1e-5 | 2.35 | 19.7% | **65.0%** | 43.9% |
| Depolarizing p = 3e-5 | 7.1 | 0.7% | 27.6% (random: 33.3%) | 3.2% |
| FakeFez ÷ 100 | 2.75 | 5.1% | **47.9%** | 11.6% |
| FakeFez ÷ 10 | 27 | 0.4% | 33.3% (random) | 1.2% |
| FakeFez today | 275 | 0.4% | 33.3% (random) | 1.2% |

This matches §2: mitigation recovers most of the answer up to λ ≈ 3, and nothing above
λ ≈ 5 to 8, where the mitigated result is a random valid route.

Two limits of these numbers, worth saying in the report:

- **The sweep's exact probabilities hide the shot cost.** On hardware, keeping 1.2% of
  4,000 shots leaves about 48 shots, and ZNE's extrapolation amplifies their
  statistical noise by (c + 1) / (c − 1), about 2 times. The trajectories results (80
  noisy runs) already carry a few points of statistical error, and ZNE doubles it.
- **ZNE here raises the noise by choosing a noisier device**, which on hardware would be
  done by gate folding (G → G G† G). For depolarizing noise both give the same
  amplified noise; for FakeFez the ÷ 10 step is coarser than the usual 1×, 3×, 5×.

---

## 6. What this means for the project

- **Mitigation extends the reach of the quantum answer, but only by a few errors per
  run.** With post-selection and ZNE, 3 provinces become usable down to about
  λ ≈ 3 to 5: two-qubit error rates around 4 to 6 × 10⁻⁵, about **30 to 100 times better than
  today's best chips**.
- **3 provinces on today's FakeFez (λ = 275) cannot be recovered by any mitigation**:
  it would need about 10²³⁹ times more runs (§2). The answer on today's hardware is
  random, mitigated or not.
- **This is the expected result** for a Grover-based method. The oracle and mixer need
  tens of thousands of two-qubit gates. Algorithms of this kind need **error-corrected**
  quantum computers, where λ is kept near zero by encoding each qubit in many physical
  qubits, not error mitigation.

---

## 7. References

- K. Temme, S. Bravyi, J. M. Gambetta, "Error mitigation for short-depth quantum
  circuits", *Physical Review Letters* 119, 180509 (2017). ZNE and PEC.
- A. Kandala et al., "Error mitigation extends the computational reach of a noisy
  quantum processor", *Nature* 567, 491–495 (2019). ZNE on IBM hardware.
- T. Giurgica-Tiron, Y. Hindy, R. LaRose, A. Mari, W. J. Zeng, "Digital zero noise
  extrapolation for quantum error mitigation", *IEEE QCE* 2020. Gate folding.
- X. Bonet-Monroig, R. Sagastizabal, M. Singh, T. E. O'Brien, "Low-cost error mitigation
  by symmetry verification", *Physical Review A* 98, 062339 (2018).
- S. McArdle, X. Yuan, S. Benjamin, "Error-mitigated digital quantum simulation",
  *Physical Review Letters* 122, 180501 (2019). Symmetry verification.
- P. D. Nation, H. Kang, N. Sundaresan, J. M. Gambetta, "Scalable mitigation of
  measurement errors on quantum computers", *PRX Quantum* 2, 040326 (2021). M3.
- R. Takagi, S. Endo, S. Minagawa, M. Gu, "Fundamental limits of quantum error
  mitigation", *npj Quantum Information* 8, 114 (2022).
- Y. Quek, D. Stilck França, S. Khatri, J. J. Meyer, J. Eisert, "Exponentially tighter
  bounds on limitations of quantum error mitigation", *Nature Physics* 20, 1648–1658
  (2024).
- Z. Cai et al., "Quantum error mitigation", *Reviews of Modern Physics* 95, 045005
  (2023). A review of all the methods above.
