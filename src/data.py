"""Provinces, the road graph, and the distance matrix.

Every algorithm must use the same distances, so they all come from here.
"""
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import requests
from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROVINCES_FILE = DATA_DIR / "provinces.csv"
GRAPH_FILE = DATA_DIR / "roads.graphml"
DISTANCES_FILE = DATA_DIR / "distances.csv"

START = "Phnom Penh"  # every round trip starts and ends here
EARTH_RADIUS_KM = 6371 
DETOUR_FACTOR = 1.3  # fallback only: roads are longer than straight lines

# Includes the _link ramps, which connect these roads to each other.
ROAD_FILTER = '["highway"~"^(trunk|primary)(_link)?$"]'


class RoadDownloadError(RuntimeError):
    """The road network could not be downloaded."""


def load_provinces():
    """Return a DataFrame indexed by province: capital, lat, lon."""
    return pd.read_csv(PROVINCES_FILE, index_col="province", encoding="utf-8")


def haversine_km(lat1, lon1, lat2, lon2):
    """Straight-line (great-circle) distance in km. Accepts numbers or arrays."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))


def _download_roads():
    """Download trunk and primary roads inside Cambodia from OpenStreetMap."""
    ox.settings.use_cache = False  # roads.graphml is our cache
    # OSMnx would split the country into many small requests. With only
    # two road types the result is small enough for one request.
    ox.settings.max_query_area_size = 10**12

    # The real border has thousands of points, too many to send. 0.01 degrees
    # is about 1 km; the buffer keeps the simplified border outside the real one.
    border = ox.geocode_to_gdf("Cambodia").geometry.iloc[0].simplify(0.01).buffer(0.01)
    # simplify=False keeps every point along a road, so a town between two
    # junctions still snaps to a nearby node.
    return ox.graph_from_polygon(border, custom_filter=ROAD_FILTER, simplify=False)


def build_road_graph():
    """Return the road graph, downloading it only if it is not saved yet."""
    if GRAPH_FILE.exists():
        return ox.load_graphml(GRAPH_FILE)
    try:
        graph = _download_roads()
    except (requests.RequestException, InsufficientResponseError, ResponseStatusCodeError) as error:
        raise RoadDownloadError(f"{type(error).__name__}: {error}") from error
    GRAPH_FILE.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(graph, GRAPH_FILE)
    return graph


def nearest_node(graph, lat, lon):
    """Return (node, km) for the graph node closest to a point."""
    nodes = list(graph.nodes)
    lats = np.array([graph.nodes[n]["y"] for n in nodes])
    lons = np.array([graph.nodes[n]["x"] for n in nodes])
    km = haversine_km(lat, lon, lats, lons)
    i = int(np.argmin(km))
    return nodes[i], float(km[i])


def road_distances(graph, provinces):
    """Return road distances in km between all provinces, using Dijkstra.

    Roads count as two-way, so the matrix is symmetric. Each capital is joined to
    its nearest road point; that gap (straight line, at most a few km) is added at
    both ends, the same as the Dijkstra and A* tabs do.
    """
    roads = graph.to_undirected()
    snapped = [nearest_node(roads, p.lat, p.lon) for p in provinces.itertuples()]
    matrix = np.zeros((len(provinces), len(provinces)))
    for i, (source, gap_i) in enumerate(snapped):
        metres = nx.single_source_dijkstra_path_length(roads, source, weight="length")
        for j in range(i + 1, len(snapped)):
            target, gap_j = snapped[j]
            if target not in metres:
                raise ValueError(f"No road from {provinces.index[i]} to {provinces.index[j]}")
            matrix[i, j] = matrix[j, i] = metres[target] / 1000 + gap_i + gap_j
    return pd.DataFrame(matrix, index=provinces.index, columns=provinces.index)


def straight_line_distances(provinces):
    """Return the fallback matrix: haversine distance x DETOUR_FACTOR, in km."""
    lat, lon = provinces["lat"].to_numpy(), provinces["lon"].to_numpy()
    km = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    return pd.DataFrame(DETOUR_FACTOR * km, index=provinces.index, columns=provinces.index)


def distance_matrix():
    """Return the 25x25 distance matrix in km, labelled by province.

    Uses distances.csv if it lists the same provinces. Delete that file after
    changing coordinates. The fallback is never saved, so that estimates
    cannot be mistaken for road distances later.
    """
    provinces = load_provinces()
    if DISTANCES_FILE.exists():
        saved = pd.read_csv(DISTANCES_FILE, index_col="province", encoding="utf-8")
        if list(saved.index) == list(saved.columns) == list(provinces.index):
            return saved
    try:
        graph = build_road_graph()
    except RoadDownloadError as error:
        warnings.warn(
            f"Road download failed ({error}). "
            f"Using straight-line distance x {DETOUR_FACTOR} instead.",
            stacklevel=2,
        )
        return straight_line_distances(provinces)
    distances = road_distances(graph, provinces)
    distances.round(3).to_csv(DISTANCES_FILE, encoding="utf-8")
    return distances.round(3)


def nearest_capitals_graph(neighbours=4):
    """Return a simple network linking each capital to its nearest capitals.

    A stand-in for build_road_graph() when the roads are not downloaded. Lengths
    are haversine x DETOUR_FACTOR.
    """
    provinces = load_provinces()
    table = straight_line_distances(provinces)
    graph = nx.MultiGraph(crs="epsg:4326")
    for name, p in provinces.iterrows():
        graph.add_node(name, y=float(p["lat"]), x=float(p["lon"]))
    for name in provinces.index:
        for other in table[name].drop(name).nsmallest(neighbours).index:
            if not graph.has_edge(name, other):
                graph.add_edge(name, other, length=1000 * float(table.loc[name, other]))
    return graph
