"""Brute force: try every visiting order."""
from itertools import permutations
from math import inf
from time import perf_counter

from src.classical._common import _route_km, _setup, _tour_frame
from src.frames import RouteResult


def brute_force(provinces, distances=None, record_frames=True):
    """Try every order. evaluations = complete routes tried.

    record_frames=False skips the animation frames, for clean timings.
    """
    names, D = _setup(provinces, distances)
    began = perf_counter()
    best, best_km, frames, evaluations = None, inf, [], 0
    for order in permutations(range(1, len(names))):
        route = [0, *order, 0]
        km = _route_km(D, route)
        evaluations += 1
        if km < best_km:
            best, best_km = route, km
        if record_frames:
            frames.append(_tour_frame("brute_force", f"Route {evaluations}: {km:.1f} km",
                                      names, route, km, best, best_km))
    return RouteResult("brute_force", [names[i] for i in best], best_km, evaluations,
                       (perf_counter() - began) * 1000, frames).to_dict()
