"""Helpers shared by the round-trip solvers."""
from src import data


def _setup(provinces, distances):
    """Return (names, D): names[0] is the start, D holds km between the names."""
    provinces = list(provinces)
    if not provinces:
        raise ValueError("Choose at least one province to visit")
    if len(set(provinces)) != len(provinces) or data.START in provinces:
        raise ValueError(f"Provinces must be different and must not include {data.START}")
    if distances is None:
        distances = data.distance_matrix()
    names = [data.START] + provinces
    unknown = [n for n in names if n not in distances.index]
    if unknown:
        raise ValueError(f"Unknown provinces: {unknown}")
    return names, distances.loc[names, names].to_numpy(dtype=float)


def _route_km(D, route):
    """Return the length of a route given as a list of indices."""
    return float(sum(D[a, b] for a, b in zip(route, route[1:])))


def _tour_frame(stage, label, names, route, cost_km, best, best_km):
    """Return one animation frame. best is None until a full round trip is known."""
    return {
        "stage": stage,
        "label": label,
        "route": [names[i] for i in route],
        "cost_km": float(cost_km),
        "best_route": None if best is None else [names[i] for i in best],
        "best_cost_km": None if best is None else float(best_km),
    }
