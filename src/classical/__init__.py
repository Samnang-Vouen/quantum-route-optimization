"""Classical route solvers.

brute_force, held_karp and nearest_neighbour_2opt find a round trip that starts
and ends in Phnom Penh. dijkstra_path and astar_path find a road between two
provinces. All return the shared result dict (see frames.py).

What ``evaluations`` counts is different for each solver and is stated in its
docstring. ``runtime_ms`` includes the time spent recording frames, so pass
``record_frames=False`` when timing the algorithms themselves.
"""
from src.classical.astar import astar_path
from src.classical.brute_force import brute_force
from src.classical.dijkstra import dijkstra_path
from src.classical.held_karp import held_karp
from src.classical.nearest_neighbour_2opt import nearest_neighbour_2opt

__all__ = ["astar_path", "brute_force", "dijkstra_path", "held_karp", "nearest_neighbour_2opt"]
