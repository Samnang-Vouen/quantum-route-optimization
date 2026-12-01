"""2-opt: improve a round trip by reversing parts of it."""
from itertools import combinations
from time import perf_counter

from src.classical._common import _route_km, _setup, _tour_frame
from src.frames import RouteResult


def two_opt(provinces, distances=None, record_frames=True):
    """Start from the provinces in the order given, then reverse a stretch of the route
    whenever that makes it shorter, until no reversal helps.

    evaluations = complete routes scored. The result has no crossing legs that a
    single reversal could remove, but it is not always the shortest round trip.
    record_frames=False skips the animation frames, for clean timings.
    """
    names, D = _setup(provinces, distances)
    began = perf_counter()
    frames = []
    route = list(range(len(names))) + [0]  # the starting route: the given order
    best_km, evaluations = _route_km(D, route), 1
    if record_frames:
        frames.append(_tour_frame("two_opt_start", f"Start: the given order, {best_km:.1f} km",
                                  names, route, best_km, route, best_km))
    improved = True
    while improved:
        improved = False
        for i, j in combinations(range(1, len(names)), 2):
            # Reverse the stretch from position i to position j (Phnom Penh stays put).
            candidate = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
            km = _route_km(D, candidate)
            evaluations += 1
            if km < best_km - 1e-9:  # ignore rounding noise, or this could loop forever
                route, best_km, improved = candidate, km, True
                if record_frames:
                    frames.append(_tour_frame("two_opt", f"2-opt swap: {km:.1f} km",
                                              names, route, km, route, best_km))
    return RouteResult("two_opt", [names[i] for i in route], best_km, evaluations,
                       (perf_counter() - began) * 1000, frames).to_dict()
