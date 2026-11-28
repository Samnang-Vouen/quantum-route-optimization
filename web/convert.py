"""Turn the shared result dicts from src/ into players (see player.py).

The algorithms know nothing about the website, and the player knows nothing
about the algorithms. This file is the only place where they meet.
"""
from itertools import combinations
from math import hypot, sqrt

import networkx as nx

from src import data
from src.quantum import grover, qaoa

MAX_SEARCH_FRAMES = 80  # road searches settle tens of thousands of nodes
TREE_STEP_KM = 1.5  # the drawn search tree skips road points closer than this
MAX_QAOA_FRAMES = 20  # an optimiser run saves hundreds, most of them alike
GROVER_STEPS = 5  # drawn steps per Grover iteration, so that the growth is smooth
QAOA_STEPS = 2
ROAD_STEP_KM = 1.0  # roads are drawn with one point per km
ROAD_GAP = 0.035  # degrees between tours on the same road


def km(value):
    return f"{value:,.1f} km"


def arrow(route):
    return " → ".join(route)


def places(names):
    table = data.load_provinces()
    return {n: [float(table.lat[n]), float(table.lon[n])] for n in names}


def _player(title, how, names, frames, legs=None, **extra):
    if legs is not None:
        extra["legs"] = {f"{a}|{b}": road for (a, b), road in legs.items()}
    return {"title": title, "how": how, "places": places(names), "labels": list(names),
            "start": data.START, "frames": frames, **extra}


def _frame(cap, lines, nodes=(), stats=(), bars=()):
    return {"cap": cap, "lines": list(lines), "nodes": list(nodes),
            "stats": [list(s) for s in stats], "bars": [list(b) for b in bars]}


def _final(result, count_label):
    """Return the last frame of a round-trip algorithm: only the answer, in green."""
    return _frame(f"Answer: {arrow(result['best_route'])}",
                  [{"route": result["best_route"], "style": "best", "grow": 0}], result["best_route"],
                  [["Route length", km(result["best_cost_km"])],
                   [count_label, f"{result['evaluations']:,}"]])


# ---- round trips ------------------------------------------------------------

def brute_force(result, names, legs):
    frames = []
    for number, f in enumerate(result["frames"], 1):
        frames.append(_frame(
            f"Try {arrow(f['route'])}",
            [{"route": f["best_route"], "style": "best"}, {"route": f["route"], "style": "current", "grow": 0}],
            f["route"],
            [["Routes tried", f"{number:,} of {len(result['frames']):,}"],
             ["This route", km(f["cost_km"])], ["Best so far", km(f["best_cost_km"])]]))
    frames.append(_final(result, "Routes tried"))
    return _player("Brute force", "Tries every possible order and keeps the shortest one.",
                   names, frames, legs)


def held_karp(result, names, legs):
    frames = []
    for number, f in enumerate(result["frames"], 1):
        stats = [["Table updates", f"{number:,} of {len(result['frames']):,}"],
                 ["Length so far", km(f["cost_km"])]]
        if f["best_route"] is None:
            visited = ", ".join(sorted(f["route"][1:]))
            cap = f"Shortest way found to visit {{{visited}}} ending at {f['route'][-1]}"
            style = "partial"
        else:
            cap, style = f"Return to {data.START}: {arrow(f['route'])}", "best"
        # only the last leg is new: the rest comes from the table
        line = {"route": f["route"], "style": style, "grow": len(f["route"]) - 2}
        frames.append(_frame(cap, [line], f["route"], stats))
    frames.append(_final(result, "Table values compared"))
    return _player("Held-Karp",
                   "For each set of visited provinces and each last province, keeps only the "
                   "shortest way to get there.", names, frames, legs)


def nearest_neighbour_2opt(result, names, legs):
    frames, previous = [], None
    swaps = 0
    for f in result["frames"]:
        last_leg = len(f["route"]) - 2
        lines = [{"route": f["route"], "style": "current", "grow": last_leg}]
        if f["stage"] == "two_opt":
            swaps += 1
            lines[0]["grow"] = 0  # a swap makes a whole new route
            lines.insert(0, {"route": previous, "style": "explored", "weight": 11, "opacity": 0.6})
            cap = f"2-opt swap {swaps}: reverse part of the route, which makes it shorter"
            stats = [["Before (grey)", km(previous_km)], ["After", km(f["cost_km"])]]
        else:
            cap = ("Greedy route is complete" if f["best_route"]
                   else f"Go to the nearest unvisited province: {f['route'][-1]}")
            stats = [["Length so far", km(f["cost_km"])]]
        frames.append(_frame(cap, lines, f["route"], stats))
        previous, previous_km = f["route"], f["cost_km"]
    if not swaps:
        frames.append(_frame("2-opt found no swap that makes the route shorter",
                             [{"route": previous, "style": "current"}], previous,
                             [["Swaps", "0"], ["Length", km(previous_km)]]))
    frames.append(_final(result, "Routes scored"))
    return _player("Nearest neighbour + 2-opt",
                   "Always drives to the nearest unvisited province, then reverses parts of the "
                   "route while that helps. Fast, but not always the shortest.", names, frames, legs)


def best_route(title, how, route, names, stats, legs):
    """Return a player with one frame that shows a finished route."""
    return _player(title, how, names, [_frame(
        arrow(route), [{"route": route, "style": "best"}], route, stats)], legs)


# ---- road searches ----------------------------------------------------------

def _thin_tree(frames):
    """Return (pieces, count after each frame) of a search tree with fewer points.

    Keeps every fork and every end, and one point per TREE_STEP_KM in between.
    """
    children = {}
    for f in frames:
        if f["from"]:
            children[tuple(f["from"])] = children.get(tuple(f["from"]), 0) + 1
    anchor = {}  # road point -> (the last kept point on its way, its km)
    pieces, counts = [], []
    for f in frames:
        here = tuple(f["point"])
        if f["from"] is None:
            anchor[here] = (here, f["cost_km"])
        else:
            kept, kept_km = anchor[tuple(f["from"])]
            if children.get(here, 0) != 1 or f["cost_km"] - kept_km >= TREE_STEP_KM:
                pieces.append([round(v, 4) for v in (*kept, *here)])
                anchor[here] = (here, f["cost_km"])
            else:
                anchor[here] = (kept, kept_km)
        counts.append(len(pieces))
    return pieces, counts


def road_search(result, graph, title, how, unit):
    """result of dijkstra_path or astar_path on `graph`. unit: what one node is."""
    table = data.load_provinces()
    found_at = {}
    for p in table.itertuples():
        node, _ = data.nearest_node(graph, p.lat, p.lon)
        point = (graph.nodes[node]["y"], graph.nodes[node]["x"])
        found_at.setdefault(point, []).append(p.Index)

    steps = result["frames"]
    pieces, counts = _thin_tree(steps)
    shown = max(1, len(steps) // MAX_SEARCH_FRAMES)
    settled, frames = [], []
    for number, f in enumerate(steps, 1):
        new = found_at.get(tuple(f["point"]), [])
        settled += new
        # one frame per batch, and always one when a province is reached
        if new or number % shown == 0 or number == len(steps):
            cap = (f"Settled {', '.join(new)}" if new else
                   f"Searching {km(f['cost_km'])} by road from {result['best_route'][0]}")
            frames.append(_frame(
                cap, [{"tree": counts[number - 1], "style": "explored"}], settled,
                [[f"Settled {unit}", f"{number:,}"], ["Settled provinces", str(len(settled))],
                 ["Distance here", km(f["cost_km"])]]))
    path = [[round(a, 4), round(b, 4)] for a, b in steps[-1]["path"]]
    start, end = result["best_route"]
    frames.append(_frame(
        f"Shortest road from {start} to {end}",
        [{"tree": counts[-1], "style": "explored"}, {"coords": path, "style": "path"}],
        [start, end],
        [["Road length", km(result["best_cost_km"])], [f"Settled {unit}", f"{len(steps):,}"]]))
    player = _player(title, how, list(table.index), frames, tree=pieces)
    player["labels"] = [start, end]
    return player


# ---- Grover then QAOA -------------------------------------------------------

def tour_names(chosen):
    """Return the round trips in the order used by tour_prob of src/quantum/grover.py."""
    return [[data.START] + [chosen[i] for i in order] + [data.START]
            for order in grover.unique_tours(len(chosen))]


def _spread(items, count):
    """Return at most `count` items, evenly spaced, with the first and the last."""
    if len(items) <= count:
        return items
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


def snap(graph, name):
    """Return the road point nearest to a province's capital."""
    table = data.load_provinces()
    return data.nearest_node(graph, table.lat[name], table.lon[name])[0]


def road_leg(graph, a, b, a_node, b_node):
    """Return [[lat, lon], ...], the shortest road from province a to province b.

    a_node and b_node: their road points, see snap.
    """
    _, nodes = nx.bidirectional_dijkstra(graph, a_node, b_node, weight="length")
    ends = places([a, b])
    road = [ends[a]]
    for node in nodes:
        here = [round(graph.nodes[node]["y"], 4), round(graph.nodes[node]["x"], 4)]
        if data.haversine_km(*road[-1], *here) >= ROAD_STEP_KM:
            road.append(here)
    return road + [ends[b]]


def road_legs(graph, names):
    """Return {(a, b): [[lat, lon], ...]}, the shortest road between each two provinces.

    Each pair is stored in one direction only.
    """
    at = {n: snap(graph, n) for n in names}
    return {(a, b): road_leg(graph, a, b, at[a], at[b]) for a, b in combinations(names, 2)}


def _sideways(road, shift):
    """Return the road moved sideways, so that tours on it can be told apart."""
    moved, reach = [], 8  # the direction is taken over several points: roads wind
    for i, (lat, lon) in enumerate(road):
        p, q = road[max(0, i - reach)], road[min(len(road) - 1, i + reach)]
        dx, dy = q[1] - p[1], q[0] - p[0]
        size = hypot(dx, dy) or 1.0
        fade = min(1.0, min(i, len(road) - 1 - i) / reach)  # meet the province exactly
        moved.append([round(lat + dx / size * shift * fade, 4),
                      round(lon - dy / size * shift * fade, 4)])
    return moved


def _tour_road(tour, legs, shift):
    """Return (road, {province: share of the length at which it lies})."""
    road, stops = [], {}
    for a, b in zip(tour, tour[1:]):
        # shift in the stored direction, so that every tour agrees on the side
        if (a, b) in legs:
            piece = _sideways(legs[a, b], shift)
        else:
            piece = _sideways(legs[b, a], shift)[::-1]
        stops[a] = max(0, len(road) - 1)
        road += piece if not road else piece[1:]
    along = [0.0]
    for p, q in zip(road, road[1:]):
        along.append(along[-1] + hypot(q[0] - p[0], q[1] - p[1]))
    return road, {name: along[i] / along[-1] for name, i in stops.items()}


def quantum(tours, lengths, frames, names, how, legs):
    """tours, lengths and every tour_prob use the same order. legs: see road_legs.

    Grover has no "next place" like Dijkstra: it holds all bitstrings at once. So
    the drawn length of a tour is its probability compared with an equal share:
    all tours grow from Phnom Penh together, and QAOA makes the unlikely ones
    shrink back. Frames between two real steps are marked "in between".
    """
    count = len(tours)
    order = sorted(range(count), key=lambda j: lengths[j])  # shortest first
    shortest = [j for j in order if lengths[j] - lengths[order[0]] <= qaoa.TIE_KM]
    letter = {j: chr(65 + n) for n, j in enumerate(order)}
    roads, stops = {}, {}
    for n, j in enumerate(order):
        roads[j], stops[j] = _tour_road(tours[j], legs, (n - (count - 1) / 2) * ROAD_GAP)

    def picture(f, cap, style, sign=None):
        """One frame with the probabilities of f. sign: of a valid route's amplitude."""
        lines, bars, reached = [], [], {names[0]}
        if style == "qaoa":  # what Grover had reached stays as a grey trace
            lines += [{"road": j, "style": "explored", "opacity": 0.55} for j in order]
        for j in order:
            p = f["tour_prob"][j]
            share = min(1.0, p * count)
            weight = 3 + 8 * p
            label = f"{letter[j]} · {lengths[j]:,.0f} km"
            if style != "qaoa":  # a dark edge keeps light colours visible on the map
                lines.append({"road": j, "share": share, "style": "explored",
                              "weight": weight + 3, "opacity": 1})
            lines.append({"road": j, "share": share, "style": style, "weight": weight,
                          "opacity": 1, "tip": f"{label}: {arrow(tours[j])} ({p:.1%})"})
            bars.append([label, p, style])
            reached |= {name for name, s in stops[j].items() if min(s, 1 - s) <= share / 2}
        bars.append(["Invalid bitstrings", f["invalid_prob"], "explored"])
        stats = [["P(shortest tour)", f"{sum(f['tour_prob'][j] for j in shortest):.1%}"],
                 ["P(valid)", f"{1 - f['invalid_prob']:.1%}"]]
        if sign:  # in Grover all valid routes have the same amplitude, two routes per tour
            size = sqrt((1 - f["invalid_prob"]) / (2 * count))
            stats.append(["Amplitude of a valid route", f"{sign}{size:.3f}"])
        if f.get("approximation_ratio") is not None:
            stats.append(["Approximation ratio", f"{f['approximation_ratio']:.3f}"])
        return _frame(cap, lines, sorted(reached), stats, bars)

    out = []

    def towards(before, after, steps, cap, style, sign=None):
        """Add the frames from one real step to the next. The last is the real step."""
        for s in range(1, steps):
            part = s / steps
            mixed = {"tour_prob": [a + (b - a) * part for a, b in
                                   zip(before["tour_prob"], after["tour_prob"])],
                     "invalid_prob": before["invalid_prob"]
                     + (after["invalid_prob"] - before["invalid_prob"]) * part}
            out.append(picture(mixed, f"{cap} (in between)", style))
        out.append(picture(after, cap, style, sign))

    grover_frames = [f for f in frames if f["stage"] == "grover"]
    qaoa_frames = _spread([f for f in frames if f["stage"] == "qaoa"], MAX_QAOA_FRAMES)
    out.append(picture(grover_frames[0], f"Stage 1 · {grover_frames[0]['label']}", "grover", "+"))
    for before, after in zip(grover_frames, grover_frames[1:]):
        out.append(picture(before, f"Stage 1 · {after['label']}: the oracle marks every valid "
                           "route. Only the sign changes", "frontier", "−"))
        towards(before, after, GROVER_STEPS, f"Stage 1 · {after['label']}: the diffuser makes "
                "all marked routes grow together", "grover", "+")
    for before, after in zip([grover_frames[-1]] + qaoa_frames, qaoa_frames):
        towards(before, after, QAOA_STEPS, f"Stage 2 · {after['label']}: likely routes stay, "
                "unlikely ones shrink", "qaoa")

    last = frames[-1]["tour_prob"]
    top = last.index(max(last))
    out.append(_frame(f"Most likely answer when measured: {arrow(tours[top])}",
                      [{"road": j, "style": "explored", "opacity": 0.55} for j in order]
                      + [{"road": top, "style": "best", "opacity": 1}], names,
                      [["Probability", f"{last[top]:.1%}"], ["Route length", km(lengths[top])]]))
    return _player("Grover then QAOA", how, names, out, roads=[roads[j] for j in range(count)])
