"""Nearest neighbour: a fast greedy round trip."""
from time import perf_counter

from src.classical._common import _route_km, _setup, _tour_frame
from src.frames import RouteResult


def nearest_neighbour(provinces, distances=None, record_frames=True):
    """Always drive to the nearest unvisited province, then back to the start.

    evaluations = distances compared. Fast (about k² / 2 comparisons), but not always
    the shortest: an early cheap leg can force a long one later. Ties go to the
    province listed first. record_frames=False skips the animation frames, for clean
    timings.
    """
    names, D = _setup(provinces, distances)
    began = perf_counter()
    frames, evaluations = [], 0
    route, unvisited = [0], set(range(1, len(names)))
    while unvisited:
        evaluations += len(unvisited)
        nearest = min(unvisited, key=lambda j: (D[route[-1], j], j))
        route.append(nearest)
        unvisited.remove(nearest)
        if record_frames:
            frames.append(_tour_frame("nearest_neighbour", f"Nearest next: {names[nearest]}",
                                      names, route, _route_km(D, route), None, None))
    route.append(0)
    km = _route_km(D, route)
    if record_frames:
        frames.append(_tour_frame("nearest_neighbour", f"Back to {names[0]}: {km:.1f} km",
                                  names, route, km, route, km))
    return RouteResult("nearest_neighbour", [names[i] for i in route], km, evaluations,
                       (perf_counter() - began) * 1000, frames).to_dict()
