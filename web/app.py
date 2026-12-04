"""The website. Run from the project folder:  streamlit run web/app.py"""
import hashlib
import importlib
import multiprocessing
import multiprocessing.forkserver
import pickle
import sys
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import combinations
from math import factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

if __name__ == "__mp_main__":
    # This file is being loaded by the background worker (multiprocessing loads the
    # main script there as __mp_main__), not by the web page. The worker never uses the
    # page's cached functions, so Streamlit's "No runtime found" warning for each
    # @st.cache_data below is only noise in the logs.
    import logging
    logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)

from src import classical, data, scaling  # noqa: E402
from src.quantum import figures, grover, mitigation, noise, qaoa  # noqa: E402
from web import compare_view, convert, player, quantum_job  # noqa: E402

# Streamlit reruns this file when it changes, but keeps the modules it imports, so an
# edit to the charts or the map code would need a restart of the app. These two are
# plain drawing code (no state, no caches), so they are reloaded on every run.
importlib.reload(figures)
importlib.reload(convert)
importlib.reload(compare_view)

LAYERS = 2  # QAOA rounds (p)
SHOW = 645  # height of the map (the player) in pixels; the left panel matches it
WEB_DPI = 110  # resolution of the circuit pictures and the chart on the page

# The round-trip solvers: (tab name, player for an animated result, what evaluations
# count, how it works).
ROUND_TRIPS = {
    "brute_force": ("Brute force", convert.brute_force, "Routes tried",
                    "Tries every possible order and keeps the shortest one."),
    "nearest_neighbour": ("Nearest neighbour", convert.nearest_neighbour, "Distances compared",
                          "Always drives to the nearest unvisited province, then back to "
                          "Phnom Penh. Fast, but not always the shortest."),
    "two_opt": ("2-opt", convert.two_opt, "Routes scored",
                "Starts from the provinces in the order given, then reverses parts of the "
                "route while that makes it shorter. Not always the shortest."),
}
EXACT = ("brute_force",)  # always finds the shortest round trip
# Up to ANIMATE provinces a solver is shown step by step. Above that its animation is
# too big for the browser (brute force with 8 provinces: 35 MB), so it runs without
# frames and only its answer is shown. Above RUN it would take too long (brute force
# with 10: about 30 s), so it is not run. Solvers not listed run for any number of
# provinces.
ANIMATE = {"brute_force": 7}
RUN = {"brute_force": 9}
# The method buttons at the top: each one fills the left panel and the map.
METHODS = ["Brute force", "Nearest neighbour", "2-opt", "GM-QAOA", "Compare"]
# Provinces a user can pick: as many as GM-QAOA runs for, so every method (brute force
# included) runs on every trip and the comparison is always complete.
MAX_PROVINCES = qaoa.MAX_K
ORANGE = "#F97316"

# Page styling. Streamlit gives a container with key="x" the CSS class "st-key-x".
# The province search floats over the top right of the map.
LOGO = ROOT / "web" / "assets" / "logo.svg"
FULL = "calc(100vh - 8.5rem)"  # height of the map and the left panel: the window minus the top

# Page styling. Streamlit gives a container with key="x" the CSS class "st-key-x".
# The province search floats over the top of the map, across its whole width.
CSS = f"""
<style>
.block-container {{ padding-top: 3.8rem; padding-bottom: 1rem; }}
.st-key-map_area {{ position: relative; gap: 0; }}
.st-key-map_area iframe {{ height: {FULL} !important; }}
.st-key-panel {{ height: {FULL} !important; min-height: {FULL}; max-height: {FULL};
                 overflow-y: auto; border: 1px solid #FED7AA; border-radius: 20px;
                 padding: 1rem; }}
.st-key-search_box {{
    position: absolute; top: 12px; left: 12px; right: 12px; width: auto !important; z-index: 1000;
    background: white; border-radius: 999px; padding: 6px 8px 6px 14px;
    box-shadow: 0 4px 18px rgba(0, 0, 0, 0.15);
}}
.st-key-search_box button {{ border-radius: 999px; }}
.st-key-search_box [data-testid="stForm"] {{ padding: 0; }}
div[data-testid="stButtonGroup"] button {{ border-radius: 999px; padding: 0.3rem 1.1rem; }}
.st-key-device_box {{ border: 1px solid #FED7AA; border-radius: 16px; padding: 10px 14px;
                      background: #FFF7ED; }}
</style>
"""
COMPUTING = "computing"  # the quantum result while it is still being computed
QUANTUM_CACHE = ROOT / ".cache" / "quantum"  # finished GM-QAOA runs, one file each


def code_fingerprint():
    """Return a short fingerprint of the algorithm code and the data files.

    Results are cached on disk, so they survive a restart of the app. Streamlit only
    notices changes to a cached function itself, not to the algorithms it calls, so
    every disk-cached function takes this fingerprint: changing an algorithm or the
    data starts a fresh cache instead of showing old results.
    """
    digest = hashlib.sha256()
    for path in sorted([*(ROOT / "src").rglob("*.py"), ROOT / "web" / "convert.py",
                        ROOT / "web" / "quantum_job.py"]):
        digest.update(path.read_bytes())
    for path in sorted(data.DATA_DIR.iterdir()):  # large files: size and time are enough
        stat = path.stat()
        digest.update(f"{path.name}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


CODE = code_fingerprint()


# ---- calculations, kept between page runs -----------------------------------
# Every function with persist="disk" takes `code` (always CODE) only so that the
# cache key changes when the code does; the functions themselves do not use it.

@st.cache_data(show_spinner="Loading road distances…")
def distances():
    return data.distance_matrix()


def real_roads():
    """Is the downloaded road network used? Answered without loading it."""
    return data.GRAPH_FILE.exists()


@st.cache_resource(show_spinner="Loading the road graph…")
def road_graph():
    """Return (graph, is it the real road network). Only loaded when something is not
    in the cache yet: it takes about 10 s."""
    if real_roads():
        return data.build_road_graph().to_undirected(), True
    return data.nearest_capitals_graph(), False


@st.cache_data(show_spinner=False, persist="disk")
def road_point(code, name):
    return convert.snap(road_graph()[0], name)


@st.cache_data(show_spinner=False, persist="disk")
def road_leg(code, a, b):
    """One road, cached on its own: a new selection only finds the roads it lacks."""
    return convert.road_leg(road_graph()[0], a, b, road_point(code, a), road_point(code, b))


def road_legs(names):
    with st.spinner("Finding the roads between the provinces…"):
        return {(a, b): road_leg(CODE, a, b) for a, b in combinations(names, 2)}


@st.cache_data(show_spinner="Running the round-trip solvers…", persist="disk")
def tours(code, chosen):
    """Return {solver: result, or None if there are too many provinces for it}."""
    k, table = len(chosen), distances()
    solved = {}
    for name in ROUND_TRIPS:
        if k > RUN.get(name, k):
            solved[name] = None
        else:
            solver = getattr(classical, name)
            animate = k <= ANIMATE.get(name, k)
            solved[name] = solver(chosen, table, record_frames=animate)
            # Recording the animation slows a solver down, so for the Compare tab it is
            # timed once more without it (only when it was animated: those runs are small).
            solved[name]["solve_ms"] = (solver(chosen, table, record_frames=False)["runtime_ms"]
                                        if animate else solved[name]["runtime_ms"])
    return solved


# ---- GM-QAOA, in the background ----------------------------------------
# GM-QAOA, and the noise sweep, take a while, so they run in a worker process
# (see quantum_job.py) that starts when Find routes is pressed. It keeps running when the page reruns or the
# selection changes, and its result is saved to a file, so it is computed only once.

# Worker processes come from a fork server, not straight from this process. pyproj
# (osmnx's map projections) adds a hook that runs whenever this process creates a child;
# once the road graph has been used from Streamlit's script thread, that hook crashes
# the new child (macOS), and the pool reports BrokenProcessPool. The fork server is
# started at the first page load, before any road work, so its children are clean.
# It preloads nothing: numpy's maths library (Accelerate) does not survive a fork, so
# each worker must import numpy itself, after it is created.
WORKERS = multiprocessing.get_context("forkserver")


def start_fork_server():
    """Start the fork server if it is not running. Cheap when it already is."""
    WORKERS.set_forkserver_preload([])
    multiprocessing.forkserver.ensure_running()


def new_pool():
    return ProcessPoolExecutor(max_workers=1, mp_context=WORKERS)


@st.cache_resource
def quantum_jobs():
    """Return {"pool", "runs", "lock"}, shared by every visitor while the app runs.

    One worker process, so runs wait in line instead of slowing each other down. runs
    maps a result file to {"future", "started"}.
    """
    return {"pool": new_pool(), "runs": {}, "lock": threading.Lock()}


# Two kinds of job, run one after the other in the same worker:
#   "quantum": GM-QAOA, noiseless (quantum_job.compute)
#   "noise":   every circuit on ONE device (quantum_job.compute_noise), only for the
#              devices the page shows. It needs GM-QAOA's angles, so it is always
#              submitted after "quantum".
JOB_NAMES = {"quantum": "GM-QAOA", "noise": "The noise simulation"}
JOB_TIME = {"quantum": "about 15 s", "noise": "up to about 1 min per device"}


def device_key(device):
    """A device as part of a file name: ideal, p1e-05, cz1e-05, FakeFez_10."""
    if noise.two_qubit_p(device) is not None:
        return f"cz{noise.two_qubit_p(device):g}"
    if isinstance(device, str):
        return device.replace("/", "_")
    return f"p{device:g}"


def job_file(kind, chosen, device=None):
    which = "" if device is None else f"-{device_key(device)}"
    return QUANTUM_CACHE / f"{CODE}-{kind}{which}-{'-'.join(chosen).replace(' ', '_')}.pkl"


def _submit(pool, kind, chosen, path, device):
    if kind == "quantum":
        return pool.submit(quantum_job.compute, chosen, LAYERS, path)
    return pool.submit(quantum_job.compute_noise, chosen, LAYERS, device, path,
                       job_file("quantum", chosen))


def start_job(kind, chosen, retry=False, device=None):
    """Start a job in the background unless it is saved, running or waiting.

    retry: also start again after a failed run (Find routes was pressed).
    """
    path = job_file(kind, chosen, device)
    if path.exists():
        return
    jobs = quantum_jobs()
    with jobs["lock"]:
        run = jobs["runs"].get(path)
        if run is not None and not (retry and run["future"].done()):
            return
        try:
            try:
                future = _submit(jobs["pool"], kind, chosen, path, device)
            except BrokenProcessPool:  # an earlier run crashed the worker: start a new one
                jobs["pool"] = new_pool()
                future = _submit(jobs["pool"], kind, chosen, path, device)
        except (EOFError, OSError) as error:
            # The fork server is gone, and this process can no longer start a new one
            # safely (see WORKERS). Show it as a failed run instead of crashing the page.
            future = Future()
            future.set_exception(RuntimeError(
                "The background worker could not start. Stop the app (Ctrl+C in the "
                f"terminal) and run it again. ({type(error).__name__})"))
        jobs["runs"][path] = {"future": future, "started": None}


def job_state(kind, chosen, device=None):
    """Return ("done", result), ("running", seconds so far), ("waiting", None),
    ("failed", error) or ("unknown", None)."""
    path = job_file(kind, chosen, device)
    if path.exists():
        return "done", pickle.loads(path.read_bytes())
    run = quantum_jobs()["runs"].get(path)
    if run is None:
        return "unknown", None
    future = run["future"]
    if future.done():
        error = future.exception()
        return ("failed", error) if error else ("done", future.result())
    if not future.running():
        return "waiting", None
    if run["started"] is None:  # first seen running; checked every 2 s
        run["started"] = time.time()
    return "running", time.time() - run["started"]


@st.fragment(run_every=2)
def wait_for_job(kind, chosen, device=None):
    """Check the background run every 2 s; when it ends, rerun the whole page so that
    the result shows everywhere it is used."""
    state, value = job_state(kind, chosen, device)
    name = JOB_NAMES[kind]
    if device is not None:
        name += f" ({noise.device_label(device)})"
    if state in ("done", "failed"):
        st.rerun()
    elif state == "waiting":
        st.info(f"{name} is waiting in line…")
    else:
        st.info(f"{name} is running… {value or 0:.0f} s ({JOB_TIME[kind]})")


def noise_result(chosen, devices, mitigate, retry=False):
    """Start the noise jobs for these devices (and, with mitigation, each one's noisier
    partner for ZNE) and return (state, value): ("done", the merged result, mitigated
    if asked), ("failed", error) or ("running", the device still being computed)."""
    needed = list(devices)
    if mitigate:
        needed += [noise.noisier(d) for d in devices if noise.noisier(d) is not None]
    needed = list(dict.fromkeys(needed))
    for device in needed:  # all in line at once: the worker runs them one by one
        start_job("noise", chosen, retry, device)
    results = []
    for device in needed:
        state, value = job_state("noise", chosen, device)
        if state == "failed":
            return "failed", value
        if state != "done":
            return "running", device
        results.append(value)
    merged = noise.merge(results)
    if mitigate:
        merged = noise.mitigated(merged, *quantum_job._table(chosen))
    return "done", merged


# Qiskit's compiled core crashes (segmentation fault) when circuits are built in many
# short-lived threads one after another (qiskit 2.6, Python 3.15). Streamlit runs the
# page in a new thread on every rerun, so the page's Qiskit work goes to one thread that
# lives as long as the app. The background job is a separate process and is not affected.
@st.cache_resource
def qiskit_thread():
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="qiskit")


def _draw(circuits):
    return [(key, title, figures.png(figure, WEB_DPI)) for key, title, figure in circuits()]


@st.cache_data(show_spinner="Drawing the whole circuit…", persist="disk")
def whole_picture(code, chosen):
    """Return (title, PNG bytes): GM-QAOA as one circuit."""
    names = [data.START, *chosen]
    table = distances().loc[names, names]
    _, title, image = qiskit_thread().submit(
        _draw, lambda: [figures.whole_circuit(table, len(chosen), LAYERS)]).result()[0]
    return title, image


# ---- page -------------------------------------------------------------------

def show(player_dict):
    # The HTML is built by player.py from our own data, never from user input.
    st.iframe(player.build_html(player_dict), height=SHOW,
              alt=f"Animated map: {player_dict['title']}")


START_LABEL, FINAL_LABEL = "GM-QAOA start (stage 1)", "GM-QAOA result"


def probabilities(result):
    """Show each tour's probability at GM-QAOA's start (stage 1, every valid route equally
    likely) and at its end (after the optimised QAOA rounds): a chart and a table."""
    tours, lengths = result["tours"], result["lengths"]
    order = sorted(range(len(tours)), key=lambda j: lengths[j])  # shortest first, as in the map
    letter = {j: chr(65 + n) for n, j in enumerate(order)}
    after_grover = [f for f in result["frames"] if f["stage"] == "grover"][-1]
    after_qaoa = result["frames"][-1]

    def column(frame):
        return [frame["tour_prob"][j] for j in order] + [frame["invalid_prob"]]

    rows = [f"{letter[j]} · {lengths[j]:,.0f} km" for j in order] + ["Invalid bitstrings"]
    chart = figures.probability_chart(
        rows, {START_LABEL: column(after_grover), FINAL_LABEL: column(after_qaoa)},
        "Probability of measuring each tour")
    st.image(figures.png(chart, WEB_DPI))
    st.dataframe(pd.DataFrame({
        "Tour": [letter[j] for j in order] + ["–"],
        "Route": [convert.arrow(tours[j]) for j in order] + ["not a route"],
        "Length (km)": [round(lengths[j], 1) for j in order] + [None],
        START_LABEL: [f"{p:.2%}" for p in column(after_grover)],
        FINAL_LABEL: [f"{p:.2%}" for p in column(after_qaoa)],
    }), hide_index=True)
    st.caption("A tour = a route and the same route backwards. Stage 1 makes every route "
               "equally likely; the QAOA rounds then move the probability to the shortest.")


def not_run_reason(name, k):
    """Why a round-trip solver is not run for k provinces (only brute force has a limit)."""
    return f"it would try {factorial(k):,} routes"


def round_trip(name, result, names, legs):
    """Left panel: how one round-trip solver works and its answer.
    Returns the player for the map (animated when it has frames), or None."""
    title, animated, count_label, how = ROUND_TRIPS[name]
    k = len(names) - 1
    st.subheader(title)
    st.write(how)
    if result is None:
        st.info(f"Not run for {k} provinces (max {RUN[name]}).")
        return None
    c1, c2 = st.columns(2)
    c1.metric("Route length", convert.km(result["best_cost_km"]))
    c2.metric(count_label, f"{result['evaluations']:,}")
    st.write(convert.arrow(result["best_route"]))
    st.caption(f"Time: {duration(result.get('solve_ms', result['runtime_ms']))} · "
               "press ▶ Play on the map to watch it." if result["frames"] else
               f"Time: {duration(result.get('solve_ms', result['runtime_ms']))}")
    if result["frames"]:
        return animated(result, names, legs)
    st.caption("Too many steps to animate: only the answer is shown.")
    return convert.best_route(
        title, how, result["best_route"], names,
        [["Route length", convert.km(result["best_cost_km"])],
         [count_label, f"{result['evaluations']:,}"]], legs)


def shortest_known(solved):
    """Return (name, result) of an exact solver that ran, or (None, None)."""
    for name in EXACT:
        if solved[name] is not None:
            return name, solved[name]
    return None, None


COMPLEXITY = {  # time complexity in the number of provinces k (p: QAOA rounds)
    "brute_force": "O(k!)",
    "nearest_neighbour": "O(k²)",
    "two_opt": "O(k²) per pass",
    "gm_qaoa": "O(p · √(2^(k²) / k!)) per run",
}
GROWS = {  # how the work grows with the number of provinces k
    "brute_force": "k! routes",
    "nearest_neighbour": "about k² / 2 distances",
    "two_opt": "about k² / 2 routes per pass",
    "gm_qaoa": "Grover's circuit 2p + 1 times per run, about 800 runs × 1,000 shots",
}


def duration(ms, simulated=False):
    """A time for the table. Quantum times are for simulating the circuit here."""
    text = (f"{ms * 1000:,.1f} µs" if ms < 1 else f"{ms:,.0f} ms" if ms < 1000 else
            f"{ms / 1000:,.1f} s")
    return text + (" (simulated)" if simulated else "")


def compare_table(chosen, solved, quantum, sweep, device):
    """Return every algorithm in one table: the classical round-trip solvers, Grover,
    and GM-QAOA (ideal, and on the chosen device).

    quantum: the quantum result, COMPUTING while it runs, the error if it failed, or
    None if it is not run. sweep: the noise result, or None while it is not there.
    """
    k = len(chosen)
    _, exact = shortest_known(solved)
    shortest = exact["best_cost_km"] if exact else None
    rows = []

    def verdict(length):
        if shortest is None:
            return "Unknown"  # no exact solver ran
        return "Yes" if length <= shortest + qaoa.TIE_KM else "No"

    def gates(name):
        if quantum is None or sweep is None:
            return "–" if quantum is None else "computing…"
        return f"{sweep['circuits'][name]['cost']['two_qubit']:,}"

    def row(algorithm, kind, problem, answer, length, shortest_text, sure, work, time,
            grows, qubits="–", two_qubit="–"):
        rows.append({"Algorithm": algorithm, "Type": kind, "Problem": problem,
                     "Answer": answer, "Length (km)": None if length is None else round(length, 1),
                     "Shortest?": shortest_text, "How sure": sure, "Work done": work,
                     "Time": time, "Work grows like": grows, "Qubits": qubits,
                     "Two-qubit gates (FakeFez)": two_qubit})

    # classical round trips
    sure = {"brute_force": "always (exact)",
            "nearest_neighbour": "not always (fast heuristic)",
            "two_opt": "not always (heuristic)"}
    for name, (title, _, count_label, _) in ROUND_TRIPS.items():
        result = solved[name]
        if result is None:
            row(title, "Classical", "Round trip", f"not run: {not_run_reason(name, k)}", None,
                "Not run", sure[name], "–", "–", GROWS[name])
        else:
            row(title, "Classical", "Round trip", convert.arrow(result["best_route"]),
                result["best_cost_km"], verdict(result["best_cost_km"]), sure[name],
                f"{result['evaluations']:,} {count_label.lower()}",
                duration(result.get("solve_ms", result["runtime_ms"])), GROWS[name])

    # quantum
    qubits = str(grover.total_qubits(k))
    if quantum is None or quantum is COMPUTING or isinstance(quantum, Exception):
        state = ("not run: would need " + qubits + " qubits" if quantum is None else
                 "computing…" if quantum is COMPUTING else
                 f"failed: {type(quantum).__name__}: {quantum}")
        row("GM-QAOA", "Quantum", "Round trip", state, None, "–", "–", "–", "–",
            GROWS["gm_qaoa"], qubits)
    else:
        likely = quantum["frames"][-1]["tour_prob"]
        top = likely.index(max(likely))
        row("GM-QAOA", "Quantum", "Round trip", convert.arrow(quantum["tours"][top]),
            quantum["lengths"][top], verdict(quantum["lengths"][top]),
            f"{likely[top]:.1%} of measurements give this tour (either direction)",
            f"{quantum['evaluations']:,} cost evaluations",
            duration(quantum["grover_ms"] + quantum["qaoa_ms"], True), GROWS["gm_qaoa"],
            qubits, gates("GM-QAOA"))
        if device != noise.IDEAL and sweep is not None:
            here = sweep["circuits"]["GM-QAOA"]["devices"][device]
            name = f"GM-QAOA on {device_name(sweep, device)}"
            if here["tied"]:
                row(name, "Quantum", "Round trip", "every tour equally likely", None, "No",
                    "random: noise erased the result", "same circuit", "–", GROWS["gm_qaoa"],
                    qubits, gates("GM-QAOA"))
            else:
                p = here["tour_prob"][here["top_tour"]]
                sure_text = f"{p:.1%} of measurements give this tour (either direction)"
                if erased(sweep, device):
                    sure_text += " (random: noise erased the result)"
                row(name, "Quantum", "Round trip", convert.arrow(quantum["tours"][here["top_tour"]]),
                    here["top_km"], verdict(here["top_km"]), sure_text, "same circuit", "–",
                    GROWS["gm_qaoa"], qubits, gates("GM-QAOA"))
    return pd.DataFrame(rows)


def compare_chart(chosen, solved, quantum, sweep, device, only=None):
    """Each algorithm's chance of giving the shortest route, as a picture (PNG bytes),
    or None when no exact solver ran (then the shortest route is not known).
    only: the classical solvers to draw (default: all that ran)."""
    _, exact = shortest_known(solved)
    if exact is None:
        return None
    shortest = exact["best_cost_km"]
    bars = []
    for name, result in solved.items():  # deterministic: the same answer on every run
        if result is not None and (only is None or name in only):
            right = result["best_cost_km"] <= shortest + qaoa.TIE_KM
            bars.append((ROUND_TRIPS[name][0], 1.0 if right else 0.0, "classical",
                         "always" if right else "never: it always returns a longer route"))
    random_level = None
    if isinstance(quantum, dict):
        best_tours = [j for j, km in enumerate(quantum["lengths"]) if km <= shortest + qaoa.TIE_KM]
        bars.append(("GM-QAOA", quantum["frames"][-1]["p_optimal"], "quantum",
                     "per measurement"))
        k = len(chosen)
        random_level = 2 * len(best_tours) / 2 ** (k * k)  # a random bitstring is a shortest route
        if sweep is not None and sweep.get("mitigated") and device != noise.IDEAL:
            random_level = sweep["baseline"]["p_optimal"]  # a random valid route
        if device != noise.IDEAL and sweep is not None:
            here = sweep["circuits"]["GM-QAOA"]["devices"][device]
            kind = "noise" if erased(sweep, device) else "quantum"
            bars.append((f"… on {device_name(sweep, device)}", here["p_optimal"], kind,
                         "random: noise erased the result" if kind == "noise" else "per measurement"))
    return figures.png(figures.compare_chart(bars, random_level,
                                             "Chance of getting the shortest route"), WEB_DPI)

@st.cache_data(show_spinner="Measuring how the work grows…", persist="disk")
def scaling_work(code, chosen):
    """{series: {k: steps}} for trips that grow from the chosen provinces. GM-QAOA runs
    Grover's circuit 2p + 1 times per run (once to start, then U-dagger and U in every
    mixer), so its oracle calls per run are (2p + 1) times Grover's."""
    work = scaling.work(list(chosen), distances())
    uses = 2 * LAYERS + 1
    work["gm_qaoa"] = {k: uses * v for k, v in work["grover"].items()}
    work["gm_qaoa_ideal"] = {k: uses * v for k, v in work["grover_ideal"].items()}
    return work


@st.cache_data(show_spinner="Measuring how the work grows…", persist="disk")
def scaling_picture(code, chosen):
    """PNG of the scaling chart for trips that grow from the chosen provinces."""
    work = scaling_work(code, chosen)
    return figures.png(compare_view.scaling_chart(
        work, len(chosen), qaoa.MAX_K, "How the work grows with the number of provinces"),
        WEB_DPI)


def compare_rows(chosen, solved, quantum, sweep, device):
    """One dict per algorithm for the scorecard and the charts: name, kind (classical,
    quantum or noise), km (the route it returns), steps (its basic steps until it
    finished), chance (of the shortest route), ms,
    simulated, complexity, and a note where a value is missing. Also returns the
    shortest length, or None when no exact solver ran."""
    k = len(chosen)
    _, exact = shortest_known(solved)
    shortest = exact["best_cost_km"] if exact else None
    rows = []
    for name, (title, _, count_label, _) in ROUND_TRIPS.items():
        result = solved[name]
        if result is None:
            rows.append({"key": name, "name": title, "kind": "classical", "km": None, "chance": None,
                         "steps": "not run",
                         "ms": None, "simulated": False, "complexity": COMPLEXITY[name],
                         "note": f"not run: {not_run_reason(name, k)}", "time_note": "not run"})
            continue
        right = shortest is not None and result["best_cost_km"] <= shortest + qaoa.TIE_KM
        rows.append({"key": name, "name": title, "kind": "classical", "km": result["best_cost_km"],
                     "chance": None if shortest is None else float(right),
                     "steps": f"{result['evaluations']:,} {count_label.lower()}",
                     "ms": result.get("solve_ms", result["runtime_ms"]), "simulated": False,
                     "complexity": COMPLEXITY[name]})
    if isinstance(quantum, dict):
        best = ([j for j, km in enumerate(quantum["lengths"]) if km <= shortest + qaoa.TIE_KM]
                if shortest is not None else [])
        likely = quantum["frames"][-1]["tour_prob"]
        top = likely.index(max(likely))
        rows.append({"name": "GM-QAOA", "kind": "quantum", "km": quantum["lengths"][top],
                     "steps": f"{quantum['evaluations']:,} cost evaluations",
                     "chance": quantum["frames"][-1]["p_optimal"] if best else None,
                     "ms": quantum["grover_ms"] + quantum["qaoa_ms"], "simulated": True,
                     "complexity": COMPLEXITY["gm_qaoa"]})
        if device != noise.IDEAL and sweep is not None:
            here = sweep["circuits"]["GM-QAOA"]["devices"][device]
            rows.append({"name": f"GM-QAOA on {device_name(sweep, device)}",
                         "kind": "noise" if erased(sweep, device) else "quantum",
                         "km": None if here["tied"] else here["top_km"],
                         "steps": "same as GM-QAOA",
                         "chance": here["p_optimal"] if best else None, "ms": None,
                         "simulated": True, "complexity": COMPLEXITY["gm_qaoa"],
                         "note": "every tour equally likely (random)",
                         "time_note": "same circuit as GM-QAOA"})
    return rows, shortest


def scorecard(rows, shortest):
    """The rows as a short table: one line per algorithm."""
    return pd.DataFrame([{
        "Algorithm": row["name"],
        "Route (km)": "–" if row["km"] is None else f"{row['km']:,.1f}",
        "Steps until done": row["steps"],
        "Chance of shortest": "–" if row["chance"] is None else pct(row["chance"]),
        "Time": "–" if row["ms"] is None else duration(row["ms"], row["simulated"]),
        "Time complexity": row["complexity"],
    } for row in rows])


def growth_table(work, k):
    """Work (basic steps) of each algorithm for your trip and for larger ones."""
    names = {"brute_force": ("Brute force", "routes tried", COMPLEXITY["brute_force"]),
             "nearest_neighbour": ("Nearest neighbour", "distances compared",
                                   COMPLEXITY["nearest_neighbour"]),
             "two_opt": ("2-opt", "routes scored", COMPLEXITY["two_opt"]),
             "gm_qaoa": ("GM-QAOA (this project)", "oracle calls per run",
                         COMPLEXITY["gm_qaoa"]),
             "gm_qaoa_ideal": ("GM-QAOA (ideal encoding, theory)", "oracle calls per run",
                               "O(p · √k!) per run")}
    ks = sorted({x for x in (k, 5, 7, 10) if x in work["brute_force"]})

    def steps(value):
        return f"{value:,.0f}" if value < 1e9 else f"{value:.1e}"

    return pd.DataFrame([{"Algorithm": title, "Counts": unit, "Time complexity": big_o,
                          **{f"k = {x}" + (" (yours)" if x == k else ""): steps(work[name][x])
                             for x in ks}}
                         for name, (title, unit, big_o) in names.items()])


def best_classical(rows):
    """The classical reference for GM-QAOA: brute force, the only classical method that
    is guaranteed to find the shortest route (exact search, like GM-QAOA). If it did
    not run, the shortest route of the others, then the fastest. None if none ran."""
    ran = [r for r in rows if r["kind"] == "classical" and r["km"] is not None]
    if not ran:
        return None
    exact = next((r for r in ran if r.get("key") in EXACT), None)
    if exact is not None:
        return exact
    shortest = min(r["km"] for r in ran)
    return min((r for r in ran if r["km"] <= shortest + qaoa.TIE_KM), key=lambda r: r["ms"])


def compare_tab(chosen, solved, quantum, sweep, device):
    """First the classical algorithms and the best of them, then the best classical
    against GM-QAOA: a table, then one tab each for distance, probability, time and
    growth."""
    device_badge(device, bool(sweep and sweep.get("mitigated")))
    rows, shortest = compare_rows(chosen, solved, quantum, sweep, device)
    classical = [r for r in rows if r["kind"] == "classical"]
    quantum_rows = [r for r in rows if r["kind"] != "classical"]
    best = best_classical(rows)

    st.subheader("1. Classical algorithms")
    st.dataframe(scorecard(classical, shortest), hide_index=True)
    if best is not None:
        exact = best.get("key") in EXACT
        st.success(f"**Best classical: {best['name']}**: "
                   + ("guaranteed shortest route, " if exact else "")
                   + f"{best['km']:,.1f} km, {best['steps']}, {duration(best['ms'])}.",
                   icon=":material/trophy:")
        faster = [r for r in classical if r is not best and r["km"] is not None
                  and abs(r["km"] - best["km"]) <= qaoa.TIE_KM]
        if exact and faster:
            st.caption(" and ".join(r["name"] for r in faster) + " found the same route "
                       f"here, but {'is' if len(faster) == 1 else 'are'} not guaranteed to "
                       "on other trips.")

    st.subheader("2. Best classical vs GM-QAOA")
    if not quantum_rows:
        st.info(f"GM-QAOA runs for up to {qaoa.MAX_K} provinces." if len(chosen) > qaoa.MAX_K
                else "GM-QAOA is still running…")
    versus = ([best] if best else []) + quantum_rows
    st.dataframe(scorecard(versus, shortest), hide_index=True)
    if isinstance(quantum, dict) and sweep is None and len(chosen) <= qaoa.MAX_K:
        st.caption("The noisy GM-QAOA row appears when the noise simulation finishes.")
    distance_tab, chance_tab, time_tab, growth_tab = st.tabs(
        ["Distance", "Probability", "Time", "Growth"])
    with distance_tab:
        if shortest is None:
            st.info("Shortest route unknown (brute force not run).")
        else:
            st.image(figures.png(compare_view.distance_chart(versus, shortest), WEB_DPI))
            st.caption("GM-QAOA: its most likely route.")
    with chance_tab:
        keep = {best["key"]} if best else set()
        chart = compare_chart(chosen, solved, quantum, sweep, device, only=keep)
        if chart is None:
            st.info("Shortest route unknown (brute force not run).")
        else:
            st.image(chart)
            st.caption("A classical algorithm gives the same route every run (100% or 0%); "
                       "GM-QAOA gives a different route per measurement.")
        if isinstance(quantum, dict) and sweep is not None:
            st.image(tour_histogram(sweep, device, {k: v for k, v in solved.items()
                                                    if k in keep}))
    with time_tab:
        st.image(figures.png(compare_view.time_chart(versus, duration), WEB_DPI))
        st.caption("GM-QAOA's time is for simulating it on this computer, not for running "
                   "it on a quantum computer.")
    with growth_tab:
        st.image(scaling_picture(CODE, chosen))
        st.dataframe(growth_table(scaling_work(CODE, chosen), len(chosen)), hide_index=True)
        st.caption("Work = each algorithm's basic step, not seconds. Log scale.")
    with st.expander("All details"):
        st.dataframe(compare_table(chosen, solved, quantum, sweep, device), hide_index=True)
    lines = []
    if best is not None:
        lines.append(f"- **{best['name']}** is the classical reference: it tries every "
                     f"route, so {best['km']:,.1f} km is guaranteed shortest "
                     f"({duration(best['ms'])})." if best.get("key") in EXACT else
                     f"- **{best['name']}** is the best classical algorithm here: "
                     f"{best['km']:,.1f} km in {duration(best['ms'])}.")
    gm = next((r for r in quantum_rows if r["name"] == "GM-QAOA"), None)
    if gm is not None and best is not None:
        same = abs(gm["km"] - best["km"]) <= qaoa.TIE_KM
        lines.append(f"- **GM-QAOA** {'finds the same route' if same else 'finds a longer route'}"
                     + (f" with {pct(gm['chance'])} chance per measurement" if gm["chance"]
                        is not None else "")
                     + f", but takes {duration(gm['ms'], True)} and its work grows faster "
                       "than brute force with this encoding.")
    if sweep is not None and noise.FEZ in sweep["circuits"]["GM-QAOA"]["devices"]:
        fez = sweep["circuits"]["GM-QAOA"]["devices"][noise.FEZ]
        lines.append(f"- **On today's hardware (FakeFez)** the quantum answer is lost: "
                     f"{pct(fez['p_optimal'])} vs {pct(sweep['baseline']['p_optimal'])} "
                     "random.")
    if lines:
        st.markdown("**Summary**\n" + "\n".join(lines))


def one_tour_notice(tours):
    """With 1 or 2 provinces there is only one tour, so there is nothing to optimise."""
    if len(tours) == 1:
        st.info("Only one tour is possible: choose 3 provinces to see GM-QAOA optimise.")


def quantum_player(result, names, legs, noisy=None):
    """The map for GM-QAOA: the animation of the ideal simulator.

    noisy: optional (device label, GM-QAOA's numbers on that device): the animation
    then ends on that device instead of the ideal simulator."""
    how = "Line width = probability of each route."
    if noisy is not None:
        how += f" Ends with the noise of {noisy[0]}."
    return convert.quantum(result["tours"], result["lengths"], result["frames"], names, how,
                           legs, noisy)


def quantum_details(result, chosen):
    """Left panel for the finished quantum result: the probabilities and the circuit."""
    one_tour_notice(result["tours"])
    st.subheader("Probabilities")
    probabilities(result)
    st.subheader("The whole GM-QAOA circuit")
    title, image = whole_picture(CODE, chosen)
    st.caption("Stage 1: Grover (all routes equally likely). "
               "Stage 2: cost layer + Grover mixer (moves probability to the shortest).")
    st.image(image)


# ---- noise and the fake device ---------------------------------------------------
# A device is computed when it is first chosen (one noise job per device, see
# noise_result) and saved, so choosing it again is instant. Nothing here runs Qiskit;
# it only reads the saved results.

DEVICE_KINDS = {"Ideal (no noise)": "ideal", "Depolarizing gate noise": "depol",
                "Two-qubit gate noise": "twoq", "FakeFez (IBM Heron)": "fake"}
BADGE = {"ideal": "green", "depol": "orange", "twoq": "violet", "fake": "red"}


def pct(value):
    """A percentage. Tiny values (random guessing for 4 provinces is 0.003%) keep their
    digits instead of showing as 0.0%."""
    return f"{value:.3%}" if 0 < value < 0.001 else f"{value:.1%}"


def device_kind(device):
    return ("ideal" if device == noise.IDEAL else
            "fake" if noise.fez_scale(device) is not None else
            "twoq" if noise.two_qubit_p(device) is not None else "depol")


def keep(key):
    """Remember a widget's value under another name. Streamlit forgets a widget's value
    when it is not drawn (another method is chosen), so it is put back from here."""
    st.session_state["kept_" + key] = st.session_state[key]


def restore(key):
    if key not in st.session_state and "kept_" + key in st.session_state:
        st.session_state[key] = st.session_state["kept_" + key]


def pick_device():
    """The noise box in the left panel: which device the quantum circuits run on.
    Returns a noise device key."""
    restore("device_kind")
    restore("device_p")
    restore("device_p2")
    restore("mitigate")
    with st.container(key="device_box"):
        st.markdown("**Quantum device (noise)**")
        kind = DEVICE_KINDS[st.radio("Run the quantum circuits on", list(DEVICE_KINDS),
                                     key="device_kind", on_change=keep, args=("device_kind",))]
        p = None
        if kind == "depol":
            st.session_state.setdefault("device_p", 1e-5)
            p = st.select_slider("Error per gate, p", options=noise.LEVELS,
                                 format_func=lambda x: f"{x:g}", key="device_p",
                                 on_change=keep, args=("device_p",))
            st.caption("Every gate can fail with probability p. Today's chips: p ≈ 0.001.")
        elif kind == "twoq":
            st.session_state.setdefault("device_p2", 1e-5)
            p = st.select_slider("Error per two-qubit gate, p", options=noise.LEVELS,
                                 format_func=lambda x: f"{x:g}", key="device_p2",
                                 on_change=keep, args=("device_p2",))
            st.caption("Only two-qubit gates can fail. Today's chips: p ≈ 0.001.")
        elif kind == "fake":
            st.caption("IBM Heron chip with today's measured error rates.")
        mitigate = st.checkbox(
            "Apply noise mitigation", key="mitigate", disabled=kind == "ideal",
            on_change=keep, args=("mitigate",),
            help="Readout correction (FakeFez only), zero-noise extrapolation (ZNE) and "
                 "post-selection on valid routes. See docs/mitigation.md.")
    device = {"ideal": noise.IDEAL, "depol": p, "twoq": (noise.TWO_QUBIT, p),
              "fake": noise.FEZ}[kind]
    return device, bool(mitigate) and device != noise.IDEAL


def device_badge(device, mitigate=False):
    st.badge(f"Device: {noise.device_label(device)}" + (" + mitigation" if mitigate else ""),
             icon=":material/memory:", color=BADGE[device_kind(device)])


def device_name(sweep, device):
    """The device's label, marked when the numbers are mitigated."""
    return noise.device_label(device) + (" (mitigated)" if sweep and sweep.get("mitigated")
                                         else "")


CLASSICAL_COLOURS = ["#1baf7a", "#8b5cf6", "#c99a06"]  # brute force, nearest neighbour, 2-opt


def same_tour(route, tour):
    """True when a round trip is the tour, in either direction."""
    return route == tour or route == tour[::-1]


def tour_histogram(sweep, device, solved=None):
    """PNG: GM-QAOA's probability of measuring each tour (shortest first)
    and of an invalid bitstring, ideal next to the chosen device (ideal only for the
    ideal device).

    solved: optional classical results (see tours()). Each classical algorithm that
    ran is drawn first: it always returns the same route, so it is 100% on that tour."""
    tours, lengths = sweep["tours"], sweep["lengths"]
    order = sorted(range(len(tours)), key=lambda j: lengths[j])
    best = lengths[order[0]]
    rows = [f"{chr(65 + n)} · {lengths[j]:,.0f} km"
            + (" (shortest)" if lengths[j] - best <= qaoa.TIE_KM else "")
            for n, j in enumerate(order)]
    devices = sweep["circuits"]["GM-QAOA"]["devices"]

    def column(numbers):
        return [numbers["tour_prob"][j] for j in order] + [numbers["invalid_prob"]]

    series, colours = {}, []
    for (name, row), colour in zip(ROUND_TRIPS.items(), CLASSICAL_COLOURS):
        result = (solved or {}).get(name)
        if result is not None:
            series[row[0]] = [1.0 if same_tour(result["best_route"], tours[j]) else 0.0
                              for j in order] + [0.0]
            colours.append(colour)
    series["GM-QAOA, ideal"] = column(devices[noise.IDEAL])
    colours.append(figures.SERIES[0])
    if device != noise.IDEAL:
        series[f"GM-QAOA, {device_name(sweep, device)}"] = column(devices[device])
        colours.append(figures.SERIES[1])
    title = ("Probability of each tour: classical vs GM-QAOA" if solved else
             "After GM-QAOA: probability of measuring each tour")
    chart = figures.probability_chart(rows + ["Invalid bitstrings"], series, title,
                                      colours=colours, label_all=bool(solved))
    return figures.png(chart, WEB_DPI)


def erased(sweep, device):
    """True when the device leaves GM-QAOA about as good as random guessing: less than
    a tenth of the ideal's gain over random is left."""
    devices = sweep["circuits"]["GM-QAOA"]["devices"]
    here, ideal = devices[device]["p_optimal"], devices[noise.IDEAL]["p_optimal"]
    base = sweep["baseline"]["p_optimal"]
    return here < base + 0.1 * (ideal - base)


def device_section(sweep, device, raw=None):
    """GM-QAOA on the chosen device, next to the ideal result. raw: the unmitigated
    result when sweep is the mitigated view."""
    label = noise.device_label(device)
    gm = sweep["circuits"]["GM-QAOA"]
    ideal_gm, here_gm = gm["devices"][noise.IDEAL], gm["devices"][device]
    base = sweep["baseline"]
    if erased(sweep, device):
        st.error(f"Noise erases the result: {pct(here_gm['p_optimal'])} chance of the "
                 f"shortest tour; a random guess gives {pct(base['p_optimal'])}.",
                 icon=":material/warning:")

    def points(value, ideal):
        return f"{100 * (value - ideal):+.1f} points vs ideal"

    c1, c2, c3 = st.columns(3)
    if mitigation.POST_SELECTION in here_gm.get("methods", ()):
        # after post-selection every measurement left is a valid route: show how many
        # measurements were valid, i.e. kept
        c1.metric("Measurements kept (valid routes)", pct(here_gm["kept"]),
                  points(here_gm["kept"], ideal_gm["p_valid"]))
    else:
        c1.metric("GM-QAOA: chance of a valid route", pct(here_gm["p_valid"]),
                  points(here_gm["p_valid"], ideal_gm["p_valid"]))
    c2.metric("GM-QAOA: chance of the shortest tour", pct(here_gm["p_optimal"]),
              points(here_gm["p_optimal"], ideal_gm["p_optimal"]))
    gap = here_gm["top_km"] - ideal_gm["top_km"]
    if here_gm["tied"]:
        c3.metric("Most likely tour", "none", "every tour is equally likely: random output",
                  delta_color="off")
    else:
        c3.metric("Most likely tour" + (" (random)" if erased(sweep, device) else ""),
                  f"{here_gm['top_km']:,.0f} km",
                  f"{gap:+,.0f} km vs ideal" if abs(gap) > qaoa.TIE_KM else "same tour as ideal",
                  delta_color="inverse" if abs(gap) > qaoa.TIE_KM else "off")

    st.image(tour_histogram(sweep, device))
    errors = here_gm.get("expected_errors")
    if errors is not None:
        st.caption(f"About {errors:,.0f} gate errors per run." if errors >= 10 else
                   f"About {errors:.2g} gate errors per run.")
    if raw is not None:
        before = raw["circuits"]["GM-QAOA"]["devices"][device]["p_optimal"]
        st.caption(f"Mitigation: {', '.join(here_gm['methods'])} · shortest tour "
                   f"{pct(before)} → {pct(here_gm['p_optimal'])} · uses "
                   f"{pct(here_gm['kept'])} of the measurements.")


def main():
    """The page: method buttons on top, the results on the left, the map on the right.
    The province search floats over the top right of the map (see CSS) and the play
    controls are inside the map (player_page)."""
    st.set_page_config(page_title="Quantum Route Optimization", layout="wide")
    start_fork_server()  # before any road work: see WORKERS
    st.markdown(CSS, unsafe_allow_html=True)
    st.logo(str(LOGO), size="large")  # small logo top left instead of a big title
    method = st.pills("Method", METHODS, default=METHODS[0], key="method",
                      label_visibility="collapsed") or METHODS[0]
    options = [p for p in distances().index if p != data.START]

    left, right = st.columns([2, 3], gap="large")
    panel = left.container(key="panel")  # its height is set in CSS: the window height
    with right, st.container(key="map_area"):
        with st.container(key="search_box"):
            # A form, so that nothing is computed while the user is still choosing.
            with st.form("provinces", border=False):
                search, go = st.columns([5, 1], vertical_alignment="center")
                picked = search.multiselect(
                    f"Provinces to visit (start and end: {data.START})", options,
                    default=st.session_state.get("chosen", ())[:MAX_PROVINCES],
                    max_selections=MAX_PROVINCES, label_visibility="collapsed",
                    placeholder=f"Pick up to {MAX_PROVINCES} provinces to visit from "
                                f"{data.START}…")
                submitted = go.form_submit_button("Find routes", type="primary",
                                                  use_container_width=True)
        the_map = st.container()  # drawn last, under the search box

    if submitted:
        st.session_state.chosen = tuple(p for p in options if p in picked)  # one order per set
    chosen = st.session_state.get("chosen", ())[:MAX_PROVINCES]
    if not chosen:
        with panel:
            st.info("Search for the provinces to visit in the box on the map, then press "
                    "Find routes.")
        with the_map:
            show(convert.empty_map("Cambodia", "The 25 province capitals. Every trip starts "
                                   f"and ends in {data.START} (black).",
                                   list(distances().index), [data.START]))
        return

    k = len(chosen)
    runs_quantum = k <= qaoa.MAX_K
    if runs_quantum:  # first, so it runs while the classical results are computed
        start_job("quantum", chosen, retry=submitted)  # the noise jobs wait behind it
    names = [data.START, *chosen]
    solved, legs = tours(CODE, chosen), road_legs(tuple(names))
    if runs_quantum:
        state, value = job_state("quantum", chosen)
        quantum = {"done": value, "failed": value}.get(state, COMPUTING)
    else:
        state, quantum = None, None

    map_player = None
    with panel:
        st.caption(f"{', '.join(chosen)} · road distances")
        if method in ("Brute force", "Nearest neighbour", "2-opt"):
            name = next(n for n, row in ROUND_TRIPS.items() if row[0] == method)
            map_player = round_trip(name, solved[name], names, legs)
        elif method == "GM-QAOA":
            st.subheader("GM-QAOA")
            device, mitigate = pick_device()
            device_badge(device, mitigate)
            if not runs_quantum:
                st.info(f"GM-QAOA runs for up to {qaoa.MAX_K} provinces.")
            elif state == "done":
                noisy = None
                if device != noise.IDEAL:
                    label = noise.device_label(device)
                    st.subheader(f"On {label}")
                    noise_state, shown = noise_result(chosen, [device], mitigate, submitted)
                    if noise_state == "done":
                        raw = noise_result(chosen, [device], False)[1] if mitigate else None
                        device_section(shown, device, raw)
                        noisy = (device_name(shown, device),
                                 shown["circuits"]["GM-QAOA"]["devices"][device])
                        st.caption("Play the map to the end to see the noisy result.")
                    else:
                        if noise_state == "failed":
                            st.error(f"The noise simulation failed ({type(shown).__name__}: "
                                     f"{shown}). Press Find routes to try again.")
                        else:
                            wait_for_job("noise", chosen, shown)
                map_player = quantum_player(quantum, names, legs, noisy)
                quantum_details(quantum, chosen)
            elif state == "failed":
                st.error(f"GM-QAOA failed ({type(quantum).__name__}: {quantum}). "
                         "Press Find routes to try again.")
            else:
                wait_for_job("quantum", chosen)
        else:  # Compare
            device, mitigate = pick_device()
            name, best = shortest_known(solved)
            if best:
                title, how = ("Shortest round trip",
                              f"Found by {ROUND_TRIPS[name][0]}, which is exact.")
            else:  # too many provinces for brute force: the shorter of the two heuristics
                name = min(("nearest_neighbour", "two_opt"),
                           key=lambda n: solved[n]["best_cost_km"])
                best = solved[name]
                title = "Best round trip found"
                how = (f"Found by {ROUND_TRIPS[name][0]}. With this many provinces brute force "
                       "does not run, so it may not be the shortest.")
            map_player = convert.best_route(title, how, best["best_route"], names,
                                            [["Route length", convert.km(best["best_cost_km"])]],
                                            legs)
            done = None
            if runs_quantum and state == "done":
                noise_state, value = noise_result(chosen, [noise.IDEAL, device, noise.FEZ],
                                                  mitigate, submitted)
                if noise_state == "done":
                    done = value
                elif noise_state == "running":
                    wait_for_job("noise", chosen, value)
                else:
                    st.error(f"The noise simulation failed ({type(value).__name__}: {value}).")
            compare_tab(chosen, solved, quantum, done, device)

    with the_map:
        show(map_player or convert.empty_map(method, "Nothing to draw for this method yet.",
                                             names, names))


# Streamlit runs this file as "__main__". The GM-QAOA worker process imports it again
# when it starts (Windows starts processes that way), and must not run the page.
if __name__ == "__main__":
    main()
