"""Grover then GM-QAOA for the web app, run in a separate worker process.

It is in its own module so that the worker process can import it. In a process of
its own, GM-QAOA runs on another CPU core: the web page keeps responding, and the two
do not slow each other down (two threads in one Python process share one core).
Nothing here calls Streamlit.
"""
import os
import pickle

from src import data
from src.quantum import grover, qaoa
from web import convert


def compute(chosen, layers, path):
    """Run Grover, then GM-QAOA, for Phnom Penh and the chosen provinces.

    Saves the result to path (a pathlib.Path) and returns it.
    """
    names = [data.START, *chosen]
    table, k = data.distance_matrix().loc[names, names], len(chosen)
    result = qaoa.run_gm_qaoa(table, k, layers)
    _, grover_frames = grover.grover_valid_routes(k)
    lengths = qaoa.route_lengths(table, k)
    out = {
        "tours": convert.tour_names(chosen),
        "lengths": [lengths[o] for o in grover.unique_tours(k)],
        "frames": grover_frames + result["frames"],
        "evaluations": result["evaluations"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(pickle.dumps(out))
    os.replace(partial, path)  # the file appears complete or not at all
    return out
