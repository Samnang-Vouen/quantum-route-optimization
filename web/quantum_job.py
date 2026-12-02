"""Grover then GM-QAOA, and the noise sweep, for the web app, run in a separate
worker process.

It is in its own module so that the worker process can import it. In a process of
its own, the work runs on another CPU core: the web page keeps responding, and the two
do not slow each other down (two threads in one Python process share one core).
Nothing here calls Streamlit.
"""
import os
import pickle
from time import perf_counter

from src import data
from src.quantum import grover, noise, qaoa
from web import convert


def lower_priority():
    """Run in the worker process when it starts: the web page gets the CPU first."""
    try:
        os.nice(10)
    except OSError:
        pass


def _save(out, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(pickle.dumps(out))
    os.replace(partial, path)  # the file appears complete or not at all


def _table(chosen):
    names = [data.START, *chosen]
    return data.distance_matrix().loc[names, names], len(chosen)


def compute(chosen, layers, path):
    """Run Grover, then GM-QAOA, for Phnom Penh and the chosen provinces.

    Saves the result to path (a pathlib.Path) and returns it.
    """
    table, k = _table(chosen)
    began = perf_counter()
    _, grover_frames = grover.grover_valid_routes(k)
    grover_ms = (perf_counter() - began) * 1000
    result = qaoa.run_gm_qaoa(table, k, layers)
    lengths = qaoa.route_lengths(table, k)
    out = {
        "tours": convert.tour_names(chosen),
        "lengths": [lengths[o] for o in grover.unique_tours(k)],
        "frames": grover_frames + result["frames"],
        "evaluations": result["evaluations"],
        "angles": result["angles"],  # to rebuild the same circuit for the noise sweep
        "grover_ms": grover_ms,  # time to SIMULATE Grover (the frames) on this computer
        "qaoa_ms": result["runtime_ms"],  # time to simulate and train QAOA
    }
    _save(out, path)
    return out


def compute_noise(chosen, layers, path, quantum_path):
    """Run Grover and GM-QAOA on every device (noise.sweep).

    The QAOA angles are the best ones from the noiseless run; they are not trained
    again under noise. GM-QAOA's angles come from compute()'s saved result, which runs
    first in the same worker; if it is missing, compute() runs here.
    """
    table, k = _table(chosen)
    if quantum_path.exists():
        gm = pickle.loads(quantum_path.read_bytes())
    else:
        gm = compute(chosen, layers, quantum_path)
    out = noise.sweep(table, k, layers, gm["angles"])
    out["tours"] = convert.tour_names(chosen)
    out["lengths"] = [qaoa.route_lengths(table, k)[o] for o in grover.unique_tours(k)]
    _save(out, path)
    return out
