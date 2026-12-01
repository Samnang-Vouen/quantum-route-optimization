"""Search shared by Dijkstra and A*. The only difference is the guess."""
import heapq
from math import inf
from time import perf_counter

import numpy as np

from src import data
from src.frames import RouteResult


def _straight_line_to(roads, goal):
    """Return {node: straight-line metres to goal}, the A* guess of what is left."""
    nodes = list(roads.nodes)
    lats = np.array([roads.nodes[n]["y"] for n in nodes])
    lons = np.array([roads.nodes[n]["x"] for n in nodes])
    metres = 1000 * data.haversine_km(lats, lons, roads.nodes[goal]["y"], roads.nodes[goal]["x"])
    return dict(zip(nodes, metres.tolist()))


def _search(roads, source, goal, guess):
    """Return (settled, came_from, distance), with settled nodes in order.

    Nodes are settled by distance so far + guess of the distance left. With no
    guess this is Dijkstra. The guess must never be more than the real distance.
    """
    distance, came_from, settled = {source: 0.0}, {source: None}, {}
    queue = [(guess.get(source, 0.0), source)]
    while queue:
        _, node = heapq.heappop(queue)
        if node in settled:
            continue  # an older, longer entry for the same node
        settled[node] = True
        if node == goal:
            return list(settled), came_from, distance
        for neighbour, parallel_roads in roads[node].items():
            metres = distance[node] + min(r["length"] for r in parallel_roads.values())
            if metres < distance.get(neighbour, inf):
                distance[neighbour], came_from[neighbour] = metres, node
                heapq.heappush(queue, (metres + guess.get(neighbour, 0.0), neighbour))
    raise ValueError("There is no road between these provinces")


def _road_path(algorithm, start, end, graph, use_guess, record_frames):
    """Shared body of dijkstra_path and astar_path."""
    provinces = data.load_provinces()
    unknown = [n for n in (start, end) if n not in provinces.index]
    if unknown:
        raise ValueError(f"Unknown provinces: {unknown}")
    if graph is None:
        graph = data.build_road_graph()
    roads = graph.to_undirected() if graph.is_directed() else graph
    (source, gap_start), (goal, gap_end) = (
        data.nearest_node(roads, *provinces.loc[n, ["lat", "lon"]]) for n in (start, end))

    began = perf_counter()
    guess = _straight_line_to(roads, goal) if use_guess else {}
    settled, came_from, distance = _search(roads, source, goal, guess)

    frames = []
    if record_frames:
        frames = _search_frames(algorithm, roads, goal, settled, came_from, distance)
    # Plus the short straight gaps between each capital and its nearest road point, as
    # in data.road_distances, so this matches the distance table.
    km = distance[goal] / 1000 + gap_start + gap_end
    return RouteResult(algorithm, [start, end], km, len(settled),
                       (perf_counter() - began) * 1000, frames).to_dict()


def _search_frames(algorithm, roads, goal, settled, came_from, distance):
    """Return one frame per settled node; the last one also holds the finished road."""
    def point(node):
        return [roads.nodes[node]["y"], roads.nodes[node]["x"]]

    frames = []
    for count, node in enumerate(settled, 1):
        parent = came_from[node]
        km = distance[node] / 1000
        frames.append({
            "stage": algorithm,
            "label": f"Settled {count}: {km:.1f} km",
            "point": point(node),
            "from": None if parent is None else point(parent),
            "cost_km": km,
        })
    path, node = [], goal
    while node is not None:
        path.append(point(node))
        node = came_from[node]
    frames[-1]["path"] = path[::-1]  # the finished road, on the last frame only
    return frames
