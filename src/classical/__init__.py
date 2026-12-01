"""Classical route solvers.

brute_force, nearest_neighbour and two_opt find a round trip that starts and ends
in Phnom Penh. All return the shared result dict (see frames.py).

What ``evaluations`` counts is different for each solver and is stated in its
docstring. ``runtime_ms`` includes the time spent recording frames, so pass
``record_frames=False`` when timing the algorithms themselves.
"""
from src.classical.brute_force import brute_force
from src.classical.nearest_neighbour import nearest_neighbour
from src.classical.two_opt import two_opt

__all__ = ["brute_force", "nearest_neighbour", "two_opt"]
