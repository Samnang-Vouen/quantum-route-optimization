"""Held-Karp: exact round trip by dynamic programming."""
from itertools import combinations
from math import inf
from time import perf_counter

from src.classical._common import _setup, _tour_frame
from src.frames import RouteResult


def _follow_back(came_from, visited, last):
    """Return the stored path from the start through `visited`, ending at `last`."""
    path = []
    while last != 0:
        path.append(last)
        visited, last = visited - {last}, came_from[visited, last]
    return [0] + path[::-1]


def held_karp(provinces, distances=None, record_frames=True):
    """Dynamic programming. evaluations = candidate table values compared.

    cost[visited, j] is the cheapest path from the start through every province
    in `visited`, ending at j. record_frames=False skips the animation frames,
    for clean timings.
    """
    names, D = _setup(provinces, distances)
    began = perf_counter()
    cities = range(1, len(names))
    cost, came_from, frames, evaluations = {}, {}, [], 0

    # Small sets first, so every value on the right-hand side is already final.
    for size in range(1, len(names)):
        for subset in combinations(cities, size):
            visited = frozenset(subset)
            for j in subset:
                before = visited - {j}
                for i in sorted(before) or [0]:  # a first city comes straight from the start
                    evaluations += 1
                    km = (cost[before, i] if before else 0.0) + D[i, j]
                    if km < cost.get((visited, j), inf):
                        cost[visited, j], came_from[visited, j] = km, i
                        if record_frames:
                            path = _follow_back(came_from, visited, j)
                            frames.append(_tour_frame(
                                "held_karp", f"Visited {size}, at {names[j]}: {km:.1f} km",
                                names, path, km, None, None))

    everything = frozenset(cities)
    best, best_km = None, inf
    for j in cities:
        evaluations += 1
        km = cost[everything, j] + D[j, 0]
        if km < best_km:
            best, best_km = _follow_back(came_from, everything, j) + [0], float(km)
            if record_frames:
                frames.append(_tour_frame("held_karp", f"Back to {names[0]}: {km:.1f} km",
                                          names, best, km, best, best_km))
    return RouteResult("held_karp", [names[i] for i in best], best_km, evaluations,
                       (perf_counter() - began) * 1000, frames).to_dict()
