"""Dijkstra: shortest road between two provinces."""
from src.classical._road_search import _road_path


def dijkstra_path(start, end, graph=None, record_frames=True):
    """Shortest road by Dijkstra. evaluations = settled nodes.

    record_frames=False skips the animation frames, for clean timings.
    """
    return _road_path("dijkstra", start, end, graph, use_guess=False,
                      record_frames=record_frames)
