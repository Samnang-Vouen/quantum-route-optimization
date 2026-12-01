"""How the work of each algorithm grows with the number of provinces k.

Work is counted in each algorithm's own basic step, not in seconds: the quantum
times in this project are simulation times on a laptop, which say nothing about a
quantum computer.

  brute force         routes tried: exactly k! (what brute_force counts)
  nearest neighbour   distances compared, measured by running it
  2-opt               routes scored, measured by running it
  Grover (project)    iterations = oracle calls, grover.grover_iterations(k): it
                      searches all 2^(k*k) qubit patterns, of which k! are routes
  Grover (ideal)      theory only: pi/4 * sqrt(k!) oracle calls, if the routes could
                      be searched directly (one pattern per route). This is where the
                      textbook quadratic speedup over brute force comes from.
"""
from math import factorial, floor, pi, sqrt

from src import classical, data
from src.quantum import grover

KS = range(2, 11)  # provinces shown in the chart


def growing_trips(chosen, distances, ks=KS):
    """Return {k: provinces}: the chosen provinces first, then the other provinces
    nearest to the start, so the chosen trip is one of the trips."""
    others = (distances.loc[data.START].drop([data.START, *chosen]).sort_values().index)
    order = [*chosen, *others]
    return {k: order[:k] for k in ks if k <= len(order)}


def work(chosen, distances, ks=KS):
    """Return {series: {k: steps}} for the scaling chart."""
    trips = growing_trips(chosen, distances, ks)
    out = {"brute_force": {}, "nearest_neighbour": {}, "two_opt": {}, "grover": {},
           "grover_ideal": {}}
    for k, provinces in trips.items():
        out["brute_force"][k] = factorial(k)
        out["nearest_neighbour"][k] = classical.nearest_neighbour(
            provinces, distances, record_frames=False)["evaluations"]
        out["two_opt"][k] = classical.two_opt(provinces, distances, record_frames=False)[
            "evaluations"]
        out["grover"][k] = grover.grover_iterations(k)
        out["grover_ideal"][k] = max(1, floor(pi / 4 * sqrt(factorial(k))))
    return out


if __name__ == "__main__":
    steps = work(["Siem Reap", "Battambang", "Kampot"], data.distance_matrix())
    for name, values in steps.items():
        print(f"{name:18s}", {k: f"{v:,}" for k, v in values.items()})
