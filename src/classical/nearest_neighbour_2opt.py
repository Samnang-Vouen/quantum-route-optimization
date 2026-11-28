"""Nearest neighbour + 2-opt: a fast round trip that is usually close to the best."""
from itertools import combinations
from time import perf_counter

from src.classical._common import _route_km, _setup, _tour_frame
from src.frames import RouteResult


def nearest_neighbour_2opt(provinces, distances=None, record_frames=True):
    """Greedy route improved by 2-opt. evaluations = complete routes scored.

    Fast, but not guaranteed to find the shortest route. record_frames=False
    skips the animation frames, for clean timings.
    """
    names, D = _setup(provinces, distances)
    began = perf_counter()
    frames = []

    route, unvisited = [0], set(range(1, len(names)))
    while unvisited:
        nearest = min(unvisited, key=lambda j: (D[route[-1], j], j))
        route.append(nearest)
        unvisited.remove(nearest)
        if record_frames:
            frames.append(_tour_frame("nearest_neighbour", f"Nearest next: {names[nearest]}",
                                      names, route, _route_km(D, route), None, None))
    route.append(0)
    best_km, evaluations = _route_km(D, route), 1
    if record_frames:
        frames.append(_tour_frame("nearest_neighbour", f"Greedy route: {best_km:.1f} km",
                                  names, route, best_km, route, best_km))

    improved = True
    while improved:
        improved = False
        for i, j in combinations(range(1, len(names)), 2):
            # Reverse the stretch from position i to position j.
            candidate = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
            km = _route_km(D, candidate)
            evaluations += 1
            if km < best_km - 1e-9:  # ignore rounding noise, or this could loop forever
                route, best_km, improved = candidate, km, True
                if record_frames:
                    frames.append(_tour_frame("two_opt", f"2-opt swap: {km:.1f} km",
                                              names, route, km, route, best_km))
    return RouteResult("nearest_neighbour_2opt", [names[i] for i in route], best_km,
                       evaluations, (perf_counter() - began) * 1000, frames).to_dict()
