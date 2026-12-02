"""Turn the shared result dicts from src/ into players (see player.py).

The algorithms know nothing about the website, and the player knows nothing
about the algorithms. This file is the only place where they meet.
"""
from itertools import combinations
from math import hypot, sqrt

import networkx as nx

from src import data
from src.quantum import grover, qaoa

MAX_QAOA_FRAMES = 20  # an optimiser run saves hundreds, most of them alike
MAX_GROVER_FRAMES = 12  # 4 provinces have 41 iterations: show 12, evenly spaced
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


# What each line style means, shown in the legend under the map (per animation).
LEGENDS = {
    "brute_force": {"current": "Route being tried", "best": "Shortest so far"},
    "nearest_neighbour": {"current": "Route so far", "best": "Answer"},
    "two_opt": {"current": "Current route", "explored": "Before the swap", "best": "Answer"},
    "best_route": {"best": "Shortest route"},
    "quantum": {"grover": "Grover: probability of each tour",
                "frontier": "Oracle: valid routes marked (sign flipped to −)",
                "qaoa": "QAOA: probability of each tour",
                "explored": "Grover's result (grey trace)",
                "best": "Most likely answer"},
}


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
                   names, frames, legs, legend=LEGENDS["brute_force"])


def nearest_neighbour(result, names, legs):
    frames = []
    for f in result["frames"]:
        lines = [{"route": f["route"], "style": "current", "grow": len(f["route"]) - 2}]
        cap = (f"Back to {data.START}: the route is complete" if f["best_route"]
               else f"Go to the nearest unvisited province: {f['route'][-1]}")
        frames.append(_frame(cap, lines, f["route"], [["Length so far", km(f["cost_km"])]]))
    frames.append(_final(result, "Distances compared"))
    return _player("Nearest neighbour",
                   "Always drives to the nearest unvisited province, then back to "
                   f"{data.START}. Fast, but not always the shortest.", names, frames, legs,
                   legend=LEGENDS["nearest_neighbour"])


def two_opt(result, names, legs):
    frames, previous, previous_km, swaps = [], None, None, 0
    for f in result["frames"]:
        if f["stage"] == "two_opt_start":
            cap = "Start from the provinces in the order given"
            lines = [{"route": f["route"], "style": "current"}]
            stats = [["Length", km(f["cost_km"])]]
        else:
            swaps += 1
            cap = f"Swap {swaps}: reverse part of the route, which makes it shorter"
            lines = [{"route": previous, "style": "explored", "weight": 11, "opacity": 0.6},
                     {"route": f["route"], "style": "current", "grow": 0}]
            stats = [["Before (grey)", km(previous_km)], ["After", km(f["cost_km"])]]
        frames.append(_frame(cap, lines, f["route"], stats))
        previous, previous_km = f["route"], f["cost_km"]
    if not swaps and previous:
        frames.append(_frame("No reversal makes the route shorter",
                             [{"route": previous, "style": "current"}], previous,
                             [["Swaps", "0"], ["Length", km(previous_km)]]))
    frames.append(_final(result, "Routes scored"))
    return _player("2-opt",
                   "Starts from the provinces in the order given, then reverses parts of the "
                   "route while that makes it shorter. Not always the shortest.",
                   names, frames, legs, legend=LEGENDS["two_opt"])


def best_route(title, how, route, names, stats, legs):
    """Return a player with one frame that shows a finished route."""
    return _player(title, how, names, [_frame(
        arrow(route), [{"route": route, "style": "best"}], route, stats)], legs,
        legend=LEGENDS["best_route"])


def empty_map(title, how, names, labels):
    """Return a player with one frame and no route: just the provinces on the map.
    labels: the provinces whose name is shown."""
    player = _player(title, how, names, [_frame("", [])])
    player["labels"] = list(labels)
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


NOISE_STEPS = 4  # drawn steps from the ideal result to the noisy one


def quantum(tours, lengths, frames, names, how, legs, noisy=None):
    """tours, lengths and every tour_prob use the same order. legs: see road_legs.

    noisy: optional (device label, noise.numbers of GM-QAOA on that device). The
    animation then ends on the device: after the ideal steps, the probabilities move
    to the noisy ones, and the answer is the most likely tour there.

    Grover has no "next place" like a classical search: it holds all bitstrings at once. So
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

    grover_frames = _spread([f for f in frames if f["stage"] == "grover"], MAX_GROVER_FRAMES)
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

    title, end = "Grover then QAOA", frames[-1]
    if noisy is not None:
        label, end = noisy
        title = f"Grover then QAOA on {label}"
        towards(frames[-1], end, NOISE_STEPS, f"Noise · {label}: gate errors move probability "
                "away from the answer, to every bitstring", "qaoa")
    last = end["tour_prob"]
    top = last.index(max(last))
    grey = [{"road": j, "style": "explored", "opacity": 0.55} for j in order]
    where = "" if noisy is None else f" on {noisy[0]}"
    if noisy is not None and end.get("tied"):
        out.append(_frame(f"Measured{where}: every tour is equally likely, so the output is "
                          "random", grey, names,
                          [["Probability of each tour", f"{last[0]:.2%}"],
                           ["P(valid)", f"{1 - end['invalid_prob']:.1%}"]]))
    else:
        out.append(_frame(f"Most likely answer when measured{where}: {arrow(tours[top])}",
                          grey + [{"road": top, "style": "best", "opacity": 1}], names,
                          [["Probability", f"{last[top]:.1%}"],
                           ["Route length", km(lengths[top])]]))
    return _player(title, how, names, out, roads=[roads[j] for j in range(count)],
                   legend=LEGENDS["quantum"])
