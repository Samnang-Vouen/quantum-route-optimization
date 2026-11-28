"""A*: shortest road between two provinces, guided by straight-line distance."""
from src.classical._road_search import _road_path


def astar_path(start, end, graph=None, record_frames=True):
    """Shortest road by A*. evaluations = settled nodes.

    record_frames=False skips the animation frames, for clean timings.
    """
    return _road_path("astar", start, end, graph, use_guess=True,
                      record_frames=record_frames)
