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
from src.quantum import figures, grover, noise, qaoa  # noqa: E402
from web import convert, player, quantum_job  # noqa: E402

# Streamlit reruns this file when it changes, but keeps the modules it imports, so an
# edit to the charts or the map code would need a restart of the app. These two are
# plain drawing code (no state, no caches), so they are reloaded on every run.
importlib.reload(figures)
importlib.reload(convert)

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
METHODS = ["Brute force", "Nearest neighbour", "2-opt", "Grover then QAOA", "Compare"]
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


# ---- Grover then QAOA, in the background ----------------------------------------
# Grover then GM-QAOA, and the noise sweep, take a while, so they run in a worker process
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
#   "quantum": Grover then GM-QAOA, noiseless (quantum_job.compute)
#   "noise":   every circuit on every device (quantum_job.compute_noise). It needs
#              GM-QAOA's angles, so it is always submitted after "quantum".
JOB_NAMES = {"quantum": "Grover then QAOA", "noise": "The noise sweep"}
JOB_TIME = {"quantum": "3 or 4 provinces take about 15 seconds",
            "noise": "2 provinces take under a minute; 3 provinces take about 5 to 8 "
                     "minutes, because their 15-qubit circuits are simulated gate by gate "
                     "with noise"}


def job_file(kind, chosen):
    return QUANTUM_CACHE / f"{CODE}-{kind}-{'-'.join(chosen).replace(' ', '_')}.pkl"


def _submit(pool, kind, chosen, path):
    if kind == "quantum":
        return pool.submit(quantum_job.compute, chosen, LAYERS, path)
    return pool.submit(quantum_job.compute_noise, chosen, LAYERS, path,
                       job_file("quantum", chosen))


def start_job(kind, chosen, retry=False):
    """Start a job in the background unless it is saved, running or waiting.

    retry: also start again after a failed run (Find routes was pressed).
    """
    path = job_file(kind, chosen)
    if path.exists():
        return
    jobs = quantum_jobs()
    with jobs["lock"]:
        run = jobs["runs"].get(path)
        if run is not None and not (retry and run["future"].done()):
            return
        try:
            try:
                future = _submit(jobs["pool"], kind, chosen, path)
            except BrokenProcessPool:  # an earlier run crashed the worker: start a new one
                jobs["pool"] = new_pool()
                future = _submit(jobs["pool"], kind, chosen, path)
        except (EOFError, OSError) as error:
            # The fork server is gone, and this process can no longer start a new one
            # safely (see WORKERS). Show it as a failed run instead of crashing the page.
            future = Future()
            future.set_exception(RuntimeError(
                "The background worker could not start. Stop the app (Ctrl+C in the "
                f"terminal) and run it again. ({type(error).__name__})"))
        jobs["runs"][path] = {"future": future, "started": None}


def job_state(kind, chosen):
    """Return ("done", result), ("running", seconds so far), ("waiting", None),
    ("failed", error) or ("unknown", None)."""
    path = job_file(kind, chosen)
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
def wait_for_job(kind, chosen):
    """Check the background run every 2 s; when it ends, rerun the whole page so that
    the result shows everywhere it is used."""
    state, value = job_state(kind, chosen)
    name = JOB_NAMES[kind]
    if state in ("done", "failed"):
        st.rerun()
    elif state == "waiting":
        st.info(f"{name} is waiting for an earlier run to finish. This fills in by itself.")
    else:
        st.info(f"{name} is running in the background ({value or 0:.0f} s so far; "
                f"{JOB_TIME[kind]}). Explore the other tabs meanwhile: this fills in by itself.")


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
    """Return (title, PNG bytes): Grover then QAOA as one circuit."""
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


def probabilities(result):
    """Show each tour's probability after Grover and after GM-QAOA: a chart and a table."""
    tours, lengths = result["tours"], result["lengths"]
    order = sorted(range(len(tours)), key=lambda j: lengths[j])  # shortest first, as in the map
    letter = {j: chr(65 + n) for n, j in enumerate(order)}
    after_grover = [f for f in result["frames"] if f["stage"] == "grover"][-1]
    after_qaoa = result["frames"][-1]

    def column(frame):
        return [frame["tour_prob"][j] for j in order] + [frame["invalid_prob"]]

    rows = [f"{letter[j]} · {lengths[j]:,.0f} km" for j in order] + ["Invalid bitstrings"]
    chart = figures.probability_chart(
        rows, {"After Grover": column(after_grover), "After GM-QAOA": column(after_qaoa)},
        "Probability of measuring each tour")
    st.image(figures.png(chart, WEB_DPI))
    st.dataframe(pd.DataFrame({
        "Tour": [letter[j] for j in order] + ["–"],
        "Route": [convert.arrow(tours[j]) for j in order] + ["not a route"],
        "Length (km)": [round(lengths[j], 1) for j in order] + [None],
        "After Grover": [f"{p:.2%}" for p in column(after_grover)],
        "After GM-QAOA": [f"{p:.2%}" for p in column(after_qaoa)],
    }), hide_index=True)
    st.caption("A tour is a route together with the same route driven backwards. Invalid "
               "bitstrings are qubit patterns that are not routes. The probabilities shown are "
               "exact, from the simulator. The QAOA optimiser itself only saw "
               f"{qaoa.TRAIN_SHOTS:,} measured shots per step, as it would on a real device.")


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
        st.info(f"{title} is not run for {k} provinces: {not_run_reason(name, k)}. "
                f"It runs for up to {RUN[name]} provinces.")
        return None
    c1, c2 = st.columns(2)
    c1.metric("Route length", convert.km(result["best_cost_km"]))
    c2.metric(count_label, f"{result['evaluations']:,}")
    st.write(convert.arrow(result["best_route"]))
    st.caption(f"Time: {duration(result.get('solve_ms', result['runtime_ms']))}.")
    if result["frames"]:
        st.caption("Press ▶ Play on the map to watch it step by step.")
        return animated(result, names, legs)
    st.info(f"{k} provinces need too many steps to animate (up to {ANIMATE[name]} "
            "provinces are animated), so only the answer is shown.")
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


GROWS = {  # how the work grows with the number of provinces k
    "brute_force": "k! routes",
    "nearest_neighbour": "about k² / 2 distances",
    "two_opt": "about k² / 2 routes per pass",
    "grover": "√(2^(k²) / k!) iterations on k² + 2k qubits",
    "gm_qaoa": "Grover's circuit 2p + 1 times per run, about 800 runs × 1,000 shots",
}


def duration(ms, simulated=False):
    """A time for the table. Quantum times are for simulating the circuit here."""
    text = f"{ms:.2f} ms" if ms < 1 else f"{ms:,.0f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s"
    return text + (" (simulated)" if simulated else "")


def compare_table(chosen, solved, quantum, sweep, device):
    """Return every algorithm in one table: the classical round-trip solvers, Grover,
    and Grover then QAOA (ideal, and on the chosen device).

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
        for algorithm, problem, key in (("Grover", "Find all valid routes", "grover"),
                                        ("Grover then QAOA", "Round trip", "gm_qaoa")):
            row(algorithm, "Quantum", problem, state, None, "–", "–", "–", "–", GROWS[key],
                qubits)
    else:
        grover_frames = [f for f in quantum["frames"] if f["stage"] == "grover"]
        last_grover = grover_frames[-1]
        row("Grover", "Quantum", "Find all valid routes",
            (f"all {len(quantum['tours'])} tours equally likely" if len(quantum["tours"]) > 1
             else "the only tour") + f" ({1 - last_grover['invalid_prob']:.1%} valid)", None, "– (ignores distances)",
            "finds valid routes, not the shortest", f"{len(grover_frames) - 1} iterations",
            duration(quantum["grover_ms"], True), GROWS["grover"], qubits, gates("Grover"))
        likely = quantum["frames"][-1]["tour_prob"]
        top = likely.index(max(likely))
        row("Grover then QAOA", "Quantum", "Round trip", convert.arrow(quantum["tours"][top]),
            quantum["lengths"][top], verdict(quantum["lengths"][top]),
            f"{likely[top]:.1%} of measurements give this tour (either direction)",
            f"{quantum['evaluations']:,} cost evaluations",
            duration(quantum["grover_ms"] + quantum["qaoa_ms"], True), GROWS["gm_qaoa"],
            qubits, gates("GM-QAOA"))
        if device != noise.IDEAL and sweep is not None:
            here = sweep["circuits"]["GM-QAOA"]["devices"][device]
            name = f"Grover then QAOA on {noise.device_label(device)}"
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


def compare_chart(chosen, solved, quantum, sweep, device):
    """Each algorithm's chance of giving the shortest route, as a picture (PNG bytes),
    or None when no exact solver ran (then the shortest route is not known)."""
    _, exact = shortest_known(solved)
    if exact is None:
        return None
    shortest = exact["best_cost_km"]
    bars = []
    for name, result in solved.items():  # deterministic: the same answer on every run
        if result is not None:
            right = result["best_cost_km"] <= shortest + qaoa.TIE_KM
            bars.append((ROUND_TRIPS[name][0], 1.0 if right else 0.0, "classical",
                         "always" if right else "never: it always returns a longer route"))
    random_level = None
    if isinstance(quantum, dict):
        best_tours = [j for j, km in enumerate(quantum["lengths"]) if km <= shortest + qaoa.TIE_KM]
        after_grover = [f for f in quantum["frames"] if f["stage"] == "grover"][-1]
        bars.append(("Grover", sum(after_grover["tour_prob"][j] for j in best_tours), "quantum",
                     "per measurement: an equal share, it ignores distances"))
        bars.append(("Grover then QAOA", quantum["frames"][-1]["p_optimal"], "quantum",
                     "per measurement"))
        k = len(chosen)
        random_level = 2 * len(best_tours) / 2 ** (k * k)  # a random bitstring is a shortest route
        if device != noise.IDEAL and sweep is not None:
            here = sweep["circuits"]["GM-QAOA"]["devices"][device]
            kind = "noise" if erased(sweep, device) else "quantum"
            bars.append((f"… on {noise.device_label(device)}", here["p_optimal"], kind,
                         "random: noise erased the result" if kind == "noise" else "per measurement"))
    return figures.png(figures.compare_chart(bars, random_level,
                                             "Chance of getting the shortest route"), WEB_DPI)

@st.cache_data(show_spinner="Measuring how the work grows…", persist="disk")
def scaling_picture(code, chosen):
    """PNG of the scaling chart for trips that grow from the chosen provinces."""
    work = scaling.work(list(chosen), distances())
    return figures.png(figures.scaling_chart(
        work, len(chosen), qaoa.MAX_K, "How the work grows with the number of provinces"),
        WEB_DPI)


def compare_tab(chosen, solved, quantum, sweep, device):
    """Every classical and quantum algorithm side by side: a table, a chart, and what
    the comparison shows."""
    device_badge(device)
    if isinstance(quantum, dict) and sweep is not None:
        label = noise.device_label(device)
        st.subheader("Every tour: classical vs Grover then QAOA (ideal and noisy)")
        st.image(tour_histogram(sweep, device, solved))
        classical = ("Classical algorithms are deterministic: each one always returns the same "
                     "route, so it is 100% on that tour. When two tours have the same length, "
                     "both are the shortest, and different algorithms may return different "
                     "ones. ")
        if device == noise.IDEAL:
            st.caption(classical + "The ideal quantum simulator puts almost all the probability "
                       "on the shortest tour. Choose Depolarizing gate noise or FakeFez in the "
                       "device box to see the same circuit with noise next to it.")
        else:
            here = sweep["circuits"]["GM-QAOA"]["devices"][device]
            st.caption(
                classical + f"Grover then QAOA is shown twice: without noise and on {label} "
                f"(the last bar). Noise does not change any route's length: it moves "
                f"probability away from the shortest tour to the other tours and to invalid "
                f"bitstrings (here {pct(here['invalid_prob'])} of measurements are not a "
                "route at all)." + (" On this device the result is erased: every bitstring "
                "is about equally likely." if erased(sweep, device) else ""))
    elif isinstance(quantum, dict) and len(chosen) <= qaoa.MAX_K:
        st.caption("The histogram of every tour, ideal vs noisy, appears here when the noise "
                   "sweep has finished.")
    st.subheader("All algorithms compared")
    st.dataframe(compare_table(chosen, solved, quantum, sweep, device), hide_index=True)
    st.caption(
        "Round trip: start and end in Phnom Penh, visit every chosen province. 'Work done' "
        "counts different things for each algorithm, so it is not one scale. Classical times are measured without recording the animation. "
        "Quantum times are for simulating the circuits on this computer, not for running "
        "them on a quantum computer.")
    st.subheader("Chance of getting the shortest route")
    chart = compare_chart(chosen, solved, quantum, sweep, device)
    if chart is None:
        st.info(f"With {len(chosen)} provinces brute force does not run, so the shortest route "
                "is not known and the chances cannot be compared.")
    else:
        st.image(chart)
        st.caption(
            "Classical algorithms are deterministic: they give the same answer on every run, "
            "so their chance is 100% (they always return the shortest route) or 0% (they "
            "always return a longer one). A quantum algorithm gives a different route on each "
            "measurement: its bar is the chance that one measurement is the shortest tour (in "
            "either direction). Grover does not look at distances, so it gives every tour the "
            "same share. Random guessing is the chance that a random bitstring is the shortest "
            "route.")
    st.subheader("How the work grows with the number of provinces")
    st.image(scaling_picture(CODE, chosen))
    st.caption(
        "Work is counted in each algorithm's own basic step (a route tried, a distance "
        "compared, a route scored, an oracle call), not in seconds: the quantum times in this "
        "app are simulation times on a laptop. Brute force and both Grover lines come from "
        "their exact formulas; nearest neighbour and 2-opt were run on trips that start with "
        "your provinces and add the nearest others. The log scale means each grid line is "
        "100 times the one below.")
    st.markdown(
        "**What the growth shows**\n"
        "- **Grover in this project grows faster than brute force.** It searches all "
        "2^(k²) qubit patterns, of which only k! are routes, so it needs about "
        "√(2^(k²) / k!) oracle calls: 41 for 4 provinces (brute force: 24), and 464 billion "
        "for 10 (brute force: 3.6 million). There is no quantum advantage with this encoding.\n"
        "- **The textbook quadratic speedup needs a better encoding** (dashed line, theory "
        "only): if each route were one qubit pattern, Grover would need about π/4 · √(k!) "
        "oracle calls, far fewer than brute force's k!. Even then each call is a large "
        "circuit, and noise erases the result on today's hardware.\n"
        "- **Smart classical methods stay far cheaper.** Nearest neighbour and 2-opt grow "
        "only like k², at the price of not always finding the shortest route.")
    lines = [
        "- **Brute force is exact:** it tries all k! routes, so it always returns the "
        f"shortest round trip, but k! grows so fast that it stops at {RUN['brute_force']} "
        "provinces here.",
        "- **Nearest neighbour and 2-opt are fast but not guaranteed.** Nearest neighbour "
        "builds one route greedily; 2-opt starts from the given order and keeps reversing "
        "parts of the route while that helps. Both run for any number of provinces.",
        "- **Grover does not look at distances.** It turns 2^(k²) qubit patterns into "
        "(almost) only valid routes, all equally likely. Choosing the shortest is QAOA's "
        "job.",
        "- **Grover then QAOA gives a probability, not a certainty.** Each measurement "
        "returns one route; the shortest comes up most often, so a quantum computer would "
        "be run many times and the most frequent answer kept.",
    ]
    if sweep is not None:
        gm = sweep["circuits"]["GM-QAOA"]
        fez = gm["devices"][noise.FEZ]
        lines.append(
            f"- **On today's hardware the quantum answer is lost.** The circuit needs "
            f"{gm['cost']['two_qubit']:,} two-qubit gates on FakeFez; there, the chance of "
            f"the shortest tour is {pct(fez['p_optimal'])}, against "
            f"{pct(sweep['baseline']['p_optimal'])} for random guessing.")
    st.markdown("**What the comparison shows**\n" + "\n".join(lines))


def one_tour_notice(tours):
    """With 1 or 2 provinces there is only one tour, so there is nothing to optimise."""
    if len(tours) == 1:
        st.info("With this few provinces there is only one tour (a route and the same route "
                "backwards), so QAOA has nothing to choose between: 'shortest tour' is the "
                "same as 'any valid route'. Choose 3 provinces to see QAOA optimise.")


def quantum_player(result, names, legs, noisy=None):
    """The map for Grover then QAOA: the animation of the ideal simulator.

    noisy: optional (device label, GM-QAOA's numbers on that device): the animation
    then ends on that device instead of the ideal simulator."""
    how = ("Grover makes every valid route equally likely, then QAOA moves the "
           "probability to the shortest one. Drawn length and width show probability: "
           "no route is visited before another.")
    if noisy is not None:
        how += (f" The last steps add the noise of {noisy[0]}: the same circuit, measured on "
                "that device.")
    return convert.quantum(result["tours"], result["lengths"], result["frames"], names, how,
                           legs, noisy)


def quantum_details(result, chosen):
    """Left panel for the finished quantum result: the probabilities and the circuit."""
    one_tour_notice(result["tours"])
    st.subheader("Probabilities")
    probabilities(result)
    st.subheader("The whole circuit: Grover, then QAOA")
    title, image = whole_picture(CODE, chosen)
    st.caption(f"{title}. Stage 1 (Grover) finds all possible routes: every valid route "
               "ends up equally likely. Stage 2 (QAOA) finds the shortest one: each round "
               "is a cost layer (phase by route length) and a Grover mixer. The angles γ "
               "and β are chosen by the optimiser.")
    st.image(image)


# ---- noise and the fake device ---------------------------------------------------
# The noise job computes every device once (noise.sweep), so choosing a device in the
# sidebar only picks numbers that are already there: switching is instant. Nothing here
# runs Qiskit; it only reads the saved results.

DEVICE_KINDS = {"Ideal (no noise)": "ideal", "Depolarizing gate noise": "depol",
                "FakeFez (IBM Heron)": "fake"}
BADGE = {"ideal": "green", "depol": "orange", "fake": "red"}


def pct(value):
    """A percentage. Tiny values (random guessing for 4 provinces is 0.003%) keep their
    digits instead of showing as 0.0%."""
    return f"{value:.3%}" if 0 < value < 0.001 else f"{value:.1%}"


def device_kind(device):
    return ("ideal" if device == noise.IDEAL else
            "fake" if noise.fez_scale(device) is not None else "depol")


FEZ_CHOICES = {"Today (as measured)": noise.FEZ, "Errors ÷ 10 (future chip)": "FakeFez/10",
               "Errors ÷ 100 (future chip)": "FakeFez/100"}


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
    restore("device_fez")
    with st.container(key="device_box"):
        st.markdown("**Quantum device (noise)**")
        kind = DEVICE_KINDS[st.radio("Run the quantum circuits on", list(DEVICE_KINDS),
                                     key="device_kind", on_change=keep, args=("device_kind",))]
        p, fez = None, noise.FEZ
        if kind == "ideal":
            st.caption("A perfect quantum computer: no errors.")
        elif kind == "depol":
            st.session_state.setdefault("device_p", 1e-5)
            p = st.select_slider("Error per gate, p", options=noise.LEVELS,
                                 format_func=lambda x: f"{x:g}", key="device_p",
                                 on_change=keep, args=("device_p",))
            st.caption("After every sx, x and cz gate, the qubits it touched become random with "
                       "probability p. rz has no error: on IBM hardware it is a frame change, not "
                       "a pulse. The best chips today have p around 0.001 to 0.005; smaller p "
                       "stands for future, better chips. To see the result fade step by step, "
                       "try p from 0.00001 to 0.001 with 2 provinces, or from 0.000001 to "
                       "0.0001 with 3.")
        else:
            fez = FEZ_CHOICES[st.radio("Error rates", list(FEZ_CHOICES), key="device_fez",
                                       on_change=keep, args=("device_fez",))]
            st.caption("A copy of IBM's 156-qubit Heron chip: its measured gate errors, T1/T2 "
                       "relaxation and readout errors, and its wiring (qubits only talk to "
                       "neighbours, so the compiler adds extra gates). The future versions "
                       "divide every error by 10 or 100 and make T1/T2 that much longer.")
        st.caption("Every device is computed once in the background after Grover then QAOA, "
                   "so switching here is instant.")
    return {"ideal": noise.IDEAL, "depol": p, "fake": fez}[kind]


def device_badge(device):
    st.badge(f"Device: {noise.device_label(device)}", icon=":material/memory:",
             color=BADGE[device_kind(device)])


CLASSICAL_COLOURS = ["#1baf7a", "#8b5cf6", "#c99a06"]  # brute force, nearest neighbour, 2-opt


def same_tour(route, tour):
    """True when a round trip is the tour, in either direction."""
    return route == tour or route == tour[::-1]


def tour_histogram(sweep, device, solved=None):
    """PNG: Grover then GM-QAOA's probability of measuring each tour (shortest first)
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
    series["Grover then QAOA, ideal"] = column(devices[noise.IDEAL])
    colours.append(figures.SERIES[0])
    if device != noise.IDEAL:
        series[f"Grover then QAOA, {noise.device_label(device)}"] = column(devices[device])
        colours.append(figures.SERIES[1])
    title = ("Probability of each tour: classical vs Grover then QAOA" if solved else
             "After Grover then QAOA: probability of measuring each tour")
    chart = figures.probability_chart(rows + ["Invalid bitstrings"], series, title,
                                      colours=colours, label_all=bool(solved))
    return figures.png(chart, WEB_DPI)


def erased(sweep, device):
    """True when the device leaves GM-QAOA no better than about random guessing."""
    here = sweep["circuits"]["GM-QAOA"]["devices"][device]["p_optimal"]
    return here < 2 * sweep["baseline"]["p_optimal"]


def device_section(sweep, device):
    """Grover then QAOA on the chosen device, next to the ideal result."""
    label = noise.device_label(device)
    gm, gr = sweep["circuits"]["GM-QAOA"], sweep["circuits"]["Grover"]
    ideal_gm, here_gm = gm["devices"][noise.IDEAL], gm["devices"][device]
    ideal_gr, here_gr = gr["devices"][noise.IDEAL], gr["devices"][device]
    base = sweep["baseline"]
    if erased(sweep, device):
        st.error(f"**{label} erases the quantum result.** The chance of the shortest tour is "
                 f"{pct(here_gm['p_optimal'])}, and random guessing gives "
                 f"{pct(base['p_optimal'])}: the measurements are almost random bit patterns. "
                 "This is why Grover-style algorithms need error-corrected quantum computers. "
                 "The map ends with this noisy result.",
                 icon=":material/warning:")

    def points(value, ideal):
        return f"{100 * (value - ideal):+.1f} points vs ideal"

    c1, c2, c3 = st.columns(3)
    c1.metric("Grover: chance of a valid route", pct(here_gr["p_valid"]),
              points(here_gr["p_valid"], ideal_gr["p_valid"]))
    c2.metric("Grover then GM-QAOA: chance of the shortest tour", pct(here_gm["p_optimal"]),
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
    if here_gm["tied"]:
        st.info(f"**Why every {label} bar is the same tiny number:** noise makes the output "
                "completely random, so every one of the bitstrings is equally likely. A tour is "
                f"2 bitstrings (one per direction), so every tour gets "
                f"{pct(here_gm['tour_prob'][0])}, and everything else, "
                f"{here_gm['invalid_prob']:.2%}, is not a route at all. The noise has not made "
                "the probabilities stay the same: it has erased the ideal result (blue).")
    method = here_gm.get("method", gm["method"])
    errors = here_gm.get("expected_errors")
    expect = "" if errors is None else f" (about {errors:,.2g} gate errors expected per run)"
    if method == "simulated":
        how = f"counted from {sweep['shots']:,} shots of a full noisy simulation{expect}"
    elif method == "trajectories":
        how = (f"from a full noisy simulation, gate by gate: the average of "
               f"{sweep['trajectories']} noisy runs of the {gm['cost']['qubits']}-qubit circuit, "
               f"each with its own random gate errors{expect}. With this many runs a number "
               "can be off by a few percentage points")
    else:
        how = (f"estimated: probability = f × ideal + (1 − f) × random, where "
               f"f = {here_gm['survival']:.2g} is the chance that no gate fails{expect}. "
               "With this many errors the output is random, so it is not worth simulating "
               "gate by gate")
    st.caption(f"{label}: the circuit is compiled for FakeFez's 156 qubits and its native "
               f"gates; the numbers are {how}. The QAOA angles are the ones trained without "
               "noise. Each route keeps its length: noise only changes how often each one is "
               "measured, so the most likely tour can change.")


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
                    default=st.session_state.get("chosen", ()), label_visibility="collapsed",
                    placeholder=f"Search provinces to visit from {data.START}…")
                submitted = go.form_submit_button("Find routes", type="primary",
                                                  use_container_width=True)
        the_map = st.container()  # drawn last, under the search box

    if submitted:
        st.session_state.chosen = tuple(p for p in options if p in picked)  # one order per set
    chosen = st.session_state.get("chosen", ())
    if not chosen:
        with panel:
            st.info("Search for the provinces to visit in the box on the map, then press "
                    "Find routes.")
            st.caption(
                f"Any number of provinces works. Brute force is animated up to "
                f"{ANIMATE['brute_force']} provinces and runs up to {RUN['brute_force']}; "
                f"Grover then QAOA runs up to {qaoa.MAX_K}. Nearest neighbour and 2-opt run "
                "for any number.")
        with the_map:
            show(convert.empty_map("Cambodia", "The 25 province capitals. Every trip starts "
                                   f"and ends in {data.START} (black).",
                                   list(distances().index), [data.START]))
        return

    k = len(chosen)
    runs_quantum = k <= qaoa.MAX_K
    if runs_quantum:  # first, so it runs while the classical results are computed
        start_job("quantum", chosen, retry=submitted)
        start_job("noise", chosen, retry=submitted)  # waits in line behind "quantum"
    names = [data.START, *chosen]
    solved, legs = tours(CODE, chosen), road_legs(tuple(names))
    if runs_quantum:
        state, value = job_state("quantum", chosen)
        quantum = {"done": value, "failed": value}.get(state, COMPUTING)
        noise_state, sweep = job_state("noise", chosen)
    else:
        state, quantum, noise_state, sweep = None, None, None, None

    map_player = None
    with panel:
        st.caption(f"{k} province{'s' if k != 1 else ''}: {', '.join(chosen)}. "
                   "Lengths are road distances.")
        if method in ("Brute force", "Nearest neighbour", "2-opt"):
            name = next(n for n, row in ROUND_TRIPS.items() if row[0] == method)
            map_player = round_trip(name, solved[name], names, legs)
        elif method == "Grover then QAOA":
            st.subheader("Grover then QAOA")
            device = pick_device()
            device_badge(device)
            if not runs_quantum:
                st.info(f"Grover then QAOA would need {grover.total_qubits(k)} qubits, so it is "
                        f"not run. Choose at most {qaoa.MAX_K} provinces to see it.")
            elif state == "done":
                noisy = None
                if device != noise.IDEAL:
                    label = noise.device_label(device)
                    st.subheader(f"On {label}")
                    if noise_state == "done":
                        device_section(sweep, device)
                        noisy = (label, sweep["circuits"]["GM-QAOA"]["devices"][device])
                        st.caption(f"The map shows the ideal circuit, then the noise of {label}: "
                                   "play it to the end to see the noisy result.")
                    else:
                        if noise_state == "failed":
                            st.error(f"The noise sweep failed ({type(sweep).__name__}: "
                                     f"{sweep}). Press Find routes to try again.")
                        else:
                            wait_for_job("noise", chosen)
                        st.caption("The map shows the ideal simulator (no noise) until the "
                                   "noise result is ready.")
                map_player = quantum_player(quantum, names, legs, noisy)
                quantum_details(quantum, chosen)
            elif state == "failed":
                st.error(f"Grover then QAOA failed ({type(quantum).__name__}: {quantum}). "
                         "Press Find routes to try again.")
            else:
                wait_for_job("quantum", chosen)
        else:  # Compare
            device = pick_device()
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
            compare_tab(chosen, solved, quantum, sweep if noise_state == "done" else None, device)

    with the_map:
        show(map_player or convert.empty_map(method, "Nothing to draw for this method yet.",
                                             names, names))


# Streamlit runs this file as "__main__". The GM-QAOA worker process imports it again
# when it starts (Windows starts processes that way), and must not run the page.
if __name__ == "__main__":
    main()
