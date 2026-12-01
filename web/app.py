"""The website. Run from the project folder:  streamlit run web/app.py"""
import hashlib
import multiprocessing
import multiprocessing.forkserver
import pickle
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import combinations
from math import factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import classical, data  # noqa: E402
from src.quantum import figures, grover, noise, qaoa  # noqa: E402
from web import convert, player, quantum_job  # noqa: E402

LAYERS = 2  # QAOA rounds (p)
SHOW = 625  # height of a player in pixels
WEB_DPI = 110  # resolution of the circuit pictures and the chart on the page

# The round-trip solvers: (tab name, player for an animated result, what evaluations
# count, how it works).
ROUND_TRIPS = {
    "brute_force": ("Brute force", convert.brute_force, "Routes tried",
                    "Tries every possible order and keeps the shortest one."),
    "held_karp": ("Held-Karp", convert.held_karp, "Table values compared",
                  "For each set of visited provinces and each last province, keeps only the "
                  "shortest way to get there."),
    "nearest_neighbour_2opt": ("Nearest neighbour + 2-opt", convert.nearest_neighbour_2opt,
                               "Routes scored",
                               "Always drives to the nearest unvisited province, then reverses "
                               "parts of the route while that helps. Fast, but not always the "
                               "shortest."),
}
EXACT = ("brute_force", "held_karp")  # always find the shortest round trip
# Up to ANIMATE provinces a solver is shown step by step. Above that its animation is
# too big for the browser (brute force with 8 provinces: 35 MB, Held-Karp with 11:
# 13 MB), so it runs without frames and only its answer is shown. Above RUN it would
# take too long (brute force with 10: about 30 s, Held-Karp with 16: about 8 s), so it
# is not run. Solvers not listed run for any number of provinces.
ANIMATE = {"brute_force": 7, "held_karp": 10}
RUN = {"brute_force": 9, "held_karp": 15}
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
            solved[name] = solver(chosen, table, record_frames=k <= ANIMATE.get(name, k))
    return solved


@st.cache_data(show_spinner="Searching the roads…", persist="disk")
def road_search(code, algorithm, goal):
    """Return (player, road km, settled nodes)."""
    graph, real = road_graph()
    if algorithm == "dijkstra":
        result = classical.dijkstra_path(data.START, goal, graph)
        title = "Dijkstra"
        how = "Always settles the closest place not settled yet, so it grows in all directions."
    else:
        result = classical.astar_path(data.START, goal, graph)
        title = "A*"
        how = ("Like Dijkstra, but adds the straight-line distance still to go, so it "
               "grows towards the goal.")
    unit = "road points" if real else "capitals"
    return (convert.road_search(result, graph, title, how, unit),
            result["best_cost_km"], result["evaluations"])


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
JOB_TIME = {"quantum": "3 provinces take about 15 seconds",
            "noise": "about 15 seconds"}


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
            future = _submit(jobs["pool"], kind, chosen, path)
        except BrokenProcessPool:  # an earlier run crashed the worker: start a new one
            jobs["pool"] = new_pool()
            future = _submit(jobs["pool"], kind, chosen, path)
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


@st.cache_data(show_spinner="Drawing the Grover circuit…", persist="disk")
def grover_pictures(code, k):
    """Return [(key, title, PNG bytes)] for k provinces. Grover does not use distances."""
    return qiskit_thread().submit(_draw, lambda: figures.grover_circuits(k)).result()


@st.cache_data(show_spinner="Drawing the QAOA circuits…", persist="disk")
def qaoa_pictures(code, chosen):
    """Return [(key, title, PNG bytes)]. The cost layer's angles depend on the distances."""
    names = [data.START, *chosen]
    table = distances().loc[names, names]
    return qiskit_thread().submit(
        _draw, lambda: figures.qaoa_circuits(table, len(chosen), LAYERS)).result()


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


def pictures(items):
    """Show circuit pictures, each in its own section; the first one open."""
    for number, (_, title, image) in enumerate(items):
        with st.expander(title, expanded=number == 0):
            st.image(image)


def not_run_reason(name, k):
    """Why a round-trip solver is not run for k provinces."""
    if name == "brute_force":
        return f"it would try {factorial(k):,} routes"
    return f"its table would hold {k * 2 ** (k - 1):,} values"


def round_trip_tab(name, result, names, legs):
    """Show one round-trip solver: animated, answer only, or why it is not run."""
    title, animated, count_label, how = ROUND_TRIPS[name]
    k = len(names) - 1
    if result is None:
        st.info(f"{title} is not run for {k} provinces: {not_run_reason(name, k)}. "
                f"It runs for up to {RUN[name]} provinces.")
    elif result["frames"]:
        show(animated(result, names, legs))
    else:
        st.info(f"{k} provinces need too many steps to animate (up to {ANIMATE[name]} "
                "provinces are animated), so only the answer is shown.")
        show(convert.best_route(
            title, how, result["best_route"], names,
            [["Route length", convert.km(result["best_cost_km"])],
             [count_label, f"{result['evaluations']:,}"]], legs))


def shortest_known(solved):
    """Return (name, result) of an exact solver that ran, or (None, None)."""
    for name in EXACT:
        if solved[name] is not None:
            return name, solved[name]
    return None, None


def round_trip_table(chosen, solved, quantum, on_device=None):
    """Return the round-trip comparison.

    quantum: the quantum result, COMPUTING while it runs, the error if it failed, or
    None if it is not run. on_device: (label, sweep, device) to add a row for Grover
    then QAOA on a noisy device.
    """
    k = len(chosen)
    _, exact = shortest_known(solved)
    shortest = exact["best_cost_km"] if exact else None
    rows = []

    def add(name, length, checked, note=""):
        if shortest is None:
            verdict = "Unknown"  # no exact solver ran
        else:
            verdict = "Yes" if length <= shortest + qaoa.TIE_KM else "No"
        rows.append({"Algorithm": name, "Route length (km)": round(length, 1),
                     "Shortest?": verdict, "Checked": checked, "Note": note})

    def skip(name, verdict, note):
        rows.append({"Algorithm": name, "Route length (km)": None,
                     "Shortest?": verdict, "Checked": "–", "Note": note})

    for name, (title, _, count_label, _) in ROUND_TRIPS.items():
        result = solved[name]
        if result is None:
            skip(title, "Not run", not_run_reason(name, k))
        else:
            add(title, result["best_cost_km"], f"{result['evaluations']:,} {count_label.lower()}")
    if quantum is None:
        skip("Grover then QAOA", "Not run", f"would need {grover.total_qubits(k)} qubits")
    elif quantum is COMPUTING:
        skip("Grover then QAOA", "Computing…", "still running: this row fills in when it finishes")
    elif isinstance(quantum, Exception):
        skip("Grover then QAOA", "Failed", f"{type(quantum).__name__}: {quantum}")
    else:
        likely = quantum["frames"][-1]["tour_prob"]
        top = likely.index(max(likely))
        add("Grover then QAOA", quantum["lengths"][top],
            f"{quantum['evaluations']:,} cost evaluations",
            f"most likely tour, probability {likely[top]:.1%}")
    if on_device:
        label, sweep, device = on_device
        gm = sweep["circuits"]["GM-QAOA"]
        here = gm["devices"][device]
        checked = (f"{sweep['shots']:,} shots" if gm["method"] == "simulated"
                   else "estimate (too large to simulate)")
        name = f"Grover then QAOA on {label}"
        if here["tied"]:
            skip(name, "No", "every tour equally likely: noise erased the result")
        else:
            note = f"most likely tour, probability {here['tour_prob'][here['top_tour']]:.1%}"
            if erased(sweep, device):
                note += ": random, noise erased the result"
            add(name, here["top_km"], checked, note)
    return pd.DataFrame(rows)


def search_table(goal):
    """Return the Dijkstra and A* comparison."""
    unit = "road points" if real_roads() else "capitals"
    roads = {name: road_search(CODE, key, goal)[1:]
             for name, key in (("Dijkstra", "dijkstra"), ("A*", "astar"))}
    least = min(length for length, _ in roads.values())
    return pd.DataFrame([{"Algorithm": name, "Road length (km)": round(length, 1),
                          "Shortest?": "Yes" if length <= least + qaoa.TIE_KM else "No",
                          "Checked": f"{settled:,} {unit}"}
                         for name, (length, settled) in roads.items()])


def one_tour_notice(tours):
    """With 1 or 2 provinces there is only one tour, so there is nothing to optimise."""
    if len(tours) == 1:
        st.info("With this few provinces there is only one tour (a route and the same route "
                "backwards), so QAOA has nothing to choose between: 'shortest tour' is the "
                "same as 'any valid route'. Choose 3 provinces to see QAOA optimise.")


def quantum_tab(result, chosen, names, legs):
    """Show the finished quantum result: the animation, the probabilities, the circuits."""
    k = len(chosen)
    one_tour_notice(result["tours"])
    show(convert.quantum(
        result["tours"], result["lengths"], result["frames"], names,
        "Grover makes every valid route equally likely, then QAOA moves the "
        "probability to the shortest one. Drawn length and width show probability: "
        "no route is visited before another.", legs))
    st.subheader("Probabilities")
    probabilities(result)
    st.subheader(f"Grover circuit ({k ** 2} route qubits + {grover.helper_qubits(k)} helpers)")
    pictures(grover_pictures(CODE, k))
    st.subheader(f"QAOA circuits (p = {LAYERS})")
    st.caption("The angles in the cost-layer pictures are rounded to one decimal place.")
    pictures(qaoa_pictures(CODE, chosen))


# ---- noise and the fake device ---------------------------------------------------
# The noise job computes every device once (noise.sweep), so choosing a device in the
# sidebar only picks numbers that are already there: switching is instant. Nothing here
# runs Qiskit; it only reads the saved results.

DEVICE_KINDS = {"Ideal (no noise)": "ideal", "Depolarizing gate noise": "depol",
                "FakeFez (IBM Heron)": "fake"}
BADGE = {"ideal": "green", "depol": "orange", "fake": "red"}


def pct(value):
    return f"{value:.1%}"


def device_kind(device):
    return "ideal" if device == noise.IDEAL else "fake" if device == noise.FEZ else "depol"


def pick_device():
    """The sidebar: which device the quantum circuits run on. Returns a noise device key."""
    with st.sidebar:
        st.header("Quantum device")
        kind = DEVICE_KINDS[st.radio("Run the quantum circuits on", list(DEVICE_KINDS))]
        p = None
        if kind == "ideal":
            st.caption("A perfect quantum computer: no errors.")
        elif kind == "depol":
            p = st.select_slider("Error per gate, p", options=noise.LEVELS, value=0.001,
                                 format_func=lambda x: f"{x:g}")
            st.caption("After every sx, x and cz gate, the qubits it touched become random with "
                       "probability p. rz has no error: on IBM hardware it is a frame change, not "
                       "a pulse. The best chips today have p around 0.001 to 0.005.")
        else:
            st.caption("A copy of IBM's 156-qubit Heron chip: its measured gate errors, T1/T2 "
                       "relaxation and readout errors, and its wiring (qubits only talk to "
                       "neighbours, so the compiler adds extra gates).")
        st.caption("Every device is computed once in the background after Grover then QAOA, "
                   "so switching here is instant.")
    return {"ideal": noise.IDEAL, "depol": p, "fake": noise.FEZ}[kind]


def device_badge(device):
    st.badge(f"Device: {noise.device_label(device)}", icon=":material/memory:",
             color=BADGE[device_kind(device)])


def erased(sweep, device):
    """True when the device leaves GM-QAOA no better than about random guessing."""
    here = sweep["circuits"]["GM-QAOA"]["devices"][device]["p_optimal"]
    return here < 2 * sweep["baseline"]["p_optimal"]


def method_note(circuit):
    if circuit["method"] == "simulated":
        return "simulated with noise"
    return "estimated (too large to simulate)"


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
                 "The animation further down shows the ideal simulator.",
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

    tours, lengths = sweep["tours"], sweep["lengths"]
    order = sorted(range(len(tours)), key=lambda j: lengths[j])
    rows = [f"{chr(65 + n)} · {lengths[j]:,.0f} km" for n, j in enumerate(order)]

    def column(numbers):
        return [numbers["tour_prob"][j] for j in order] + [numbers["invalid_prob"]]

    chart = figures.probability_chart(
        rows + ["Invalid bitstrings"],
        {"Ideal": column(ideal_gm), label: column(here_gm)},
        "After Grover then GM-QAOA: probability of measuring each tour")
    st.image(figures.png(chart, WEB_DPI))
    how = (f"counted from {sweep['shots']:,} shots" if gm["method"] == "simulated" else
           f"estimated: the circuit has {gm['cost']['qubits']} qubits and "
           f"{gm['cost']['two_qubit']:,} two-qubit gates, too large to simulate with noise "
           f"here, so probability = f × ideal + (1 − f) × random, where "
           f"f = {here_gm['survival']:.2g} is the chance that no gate fails")
    st.caption(f"{label}: the circuit is compiled for FakeFez's 156 qubits and its native "
               f"gates; the numbers are {how}. The QAOA angles are the ones trained without "
               "noise. Each route keeps its length: noise only changes how often each one is "
               "measured, so the most likely tour can change.")


def noise_tab(sweep, device):
    """The noise sweep: every circuit on every device, as charts and tables."""
    st.write("The same three circuits, compiled once for IBM's FakeFez chip, then run with "
             "more and more noise. **Grover** alone finds valid routes; **GM-QAOA** is Grover "
             "then QAOA with the Grover mixer (the app's quantum answer); **standard QAOA** "
             "starts from all bitstrings and uses a simple X mixer. The diamonds are FakeFez, "
             "placed at its typical two-qubit error.")
    levels, circuits, base = sweep["levels"], sweep["circuits"], sweep["baseline"]
    one_tour_notice(sweep["tours"])

    def series(key):
        return {name: [c["devices"][noise.IDEAL][key], *[c["devices"][p][key] for p in levels]]
                for name, c in circuits.items()}

    def fez(key):
        return sweep["fez_error"], {name: c["devices"][noise.FEZ][key]
                                    for name, c in circuits.items()}

    left, right = st.columns(2)
    left.image(figures.png(figures.noise_chart(
        levels, series("p_optimal"), base["p_optimal"],
        "Chance of measuring the shortest tour", fez("p_optimal")), WEB_DPI))
    right.image(figures.png(figures.noise_chart(
        levels, series("p_valid"), base["p_valid"],
        "Chance of measuring a valid route", fez("p_valid")), WEB_DPI))

    st.subheader("Circuit size on FakeFez")
    st.dataframe(pd.DataFrame([{
        "Circuit": name, "Qubits": c["cost"]["qubits"],
        "Two-qubit gates": f"{c['cost']['two_qubit']:,}",
        "One-qubit gates": f"{c['cost']['one_qubit']:,}", "Depth": f"{c['cost']['depth']:,}",
        "Expected errors per run at p = 0.001":
            f"{0.001 * (c['cost']['two_qubit'] + c['cost']['noisy_one_qubit']):,.1f}",
        "With noise": method_note(c)} for name, c in circuits.items()]), hide_index=True)
    st.caption("A run gives the right answer only if (almost) no gate fails. When the expected "
               "number of errors per run is well above 1, the output is random.")

    st.subheader("All numbers")
    rows = []
    for name, c in circuits.items():
        for key in (noise.IDEAL, *levels, noise.FEZ):
            v = c["devices"][key]
            rows.append({
                "Circuit": name,
                "Device": ("▶ " if key == device else "") + noise.device_label(key),
                "Valid route": pct(v["p_valid"]),
                "Shortest tour": pct(v["p_optimal"]),
                "Most likely tour (km)": "tie" if v["tied"] else f"{v['top_km']:,.0f}",
                "Approximation ratio": (f"{v['approximation_ratio']:.3f}"
                                        if v["approximation_ratio"] else "–"),
                "Distance from ideal": f"{v['distance_from_ideal']:.2f}",
            })
    st.dataframe(pd.DataFrame(rows), hide_index=True, height=420)
    st.caption(f"▶ marks the device chosen in the sidebar. Random guessing gives a valid route "
               f"{pct(base['p_valid'])} and the shortest tour {pct(base['p_optimal'])} of the "
               "time. Approximation ratio = shortest km ÷ average km of the valid routes measured "
               "(1 is perfect). Distance from ideal: 0 = same as the ideal output, 1 = completely "
               "different. Simulated circuits are counted from "
               f"{sweep['shots']:,} shots, so small bumps are shot noise.")
    st.markdown(
        "**What this shows**\n"
        "- The quantum answer only survives while the expected number of gate errors per run "
        "is below about 1. With more gates, the output becomes random bit patterns.\n"
        "- **Standard QAOA holds up longer than GM-QAOA**: its circuit is much smaller. GM-QAOA "
        "is better without noise but needs Grover's circuit several times, which noise punishes.\n"
        f"- For this trip, Grover alone needs {circuits['Grover']['cost']['two_qubit']:,} "
        "two-qubit gates on FakeFez, so today's hardware gives (almost) random output. "
        "Grover-style algorithms need error-corrected quantum computers.")


def main():
    st.set_page_config(page_title="Quantum Route Optimization", layout="wide")
    start_fork_server()  # before any road work: see WORKERS
    st.title("Shortest route through Cambodian provinces")
    device = pick_device()
    options = [p for p in distances().index if p != data.START]
    # A form, so that nothing is computed while the user is still choosing.
    with st.form("provinces"):
        picked = st.multiselect(f"Provinces to visit (start and end: {data.START})", options,
                                placeholder="Choose one or more provinces")
        submitted = st.form_submit_button("Find routes", type="primary")
    st.caption(
        f"Any number of provinces works. Brute force is animated up to {ANIMATE['brute_force']} "
        f"provinces and runs up to {RUN['brute_force']}; Held-Karp is animated up to "
        f"{ANIMATE['held_karp']} and runs up to {RUN['held_karp']}; Grover then QAOA runs up to "
        f"{qaoa.MAX_K}. Nearest neighbour + 2-opt and the road searches run for any number.")
    if submitted:
        st.session_state.chosen = tuple(p for p in options if p in picked)  # one order per set
    chosen = st.session_state.get("chosen", ())
    if not chosen:
        st.info("Choose the provinces to visit, then press Find routes.")
        return

    k = len(chosen)
    runs_quantum = k <= qaoa.MAX_K
    if runs_quantum:  # first, so it runs while the classical results are computed
        start_job("quantum", chosen, retry=submitted)
        start_job("noise", chosen, retry=submitted)  # waits in line behind "quantum"
    names = [data.START, *chosen]
    goal = distances().loc[data.START, list(chosen)].idxmax()
    solved, legs = tours(CODE, chosen), road_legs(tuple(names))
    st.caption(f"Showing {k} province{'s' if k != 1 else ''}: {', '.join(chosen)}. "
               "Lengths are road distances.")

    tabs = st.tabs(["Dijkstra", "A*", "Brute force", "Held-Karp", "Nearest neighbour + 2-opt",
                    "Grover then QAOA", "Noise", "Compare"])
    for tab, algorithm in zip(tabs[:2], ("dijkstra", "astar")):
        with tab:
            if not real_roads():
                st.info("The road graph is not downloaded, so this uses a simple network: "
                        "each capital linked to its 4 nearest capitals.")
            st.write(f"{data.START} to {goal}, the farthest chosen province.")
            show(road_search(CODE, algorithm, goal)[0])
    for tab, name in zip(tabs[2:5], ROUND_TRIPS):
        with tab:
            round_trip_tab(name, solved[name], names, legs)

    if runs_quantum:
        state, value = job_state("quantum", chosen)
        quantum = {"done": value, "failed": value}.get(state, COMPUTING)
        noise_state, sweep = job_state("noise", chosen)
    else:
        state, quantum, noise_state, sweep = None, None, None, None
    not_run = (f"Grover then QAOA would need {grover.total_qubits(k)} qubits, so it is not run. "
               f"Choose at most {qaoa.MAX_K} provinces to see it.")

    def noise_failed():
        st.error(f"The noise sweep failed ({type(sweep).__name__}: {sweep}). "
                 "Press Find routes to try again.")

    with tabs[5]:
        device_badge(device)
        if not runs_quantum:
            st.info(not_run)
        elif state == "done":
            if device != noise.IDEAL:
                st.subheader(f"On {noise.device_label(device)}")
                if noise_state == "done":
                    device_section(sweep, device)
                elif noise_state == "failed":
                    noise_failed()
                else:
                    wait_for_job("noise", chosen)
                st.subheader("Ideal simulator (no noise)")
            quantum_tab(quantum, chosen, names, legs)
        elif state == "failed":
            st.error(f"Grover then QAOA failed ({type(quantum).__name__}: {quantum}). "
                     "Press Find routes to try again.")
        else:
            wait_for_job("quantum", chosen)
    with tabs[6]:
        device_badge(device)
        if not runs_quantum:
            st.info(not_run)
        elif noise_state == "done":
            noise_tab(sweep, device)
        elif noise_state == "failed":
            noise_failed()
        else:
            wait_for_job("noise", chosen)
    on_device = None
    if device != noise.IDEAL and noise_state == "done":
        on_device = (noise.device_label(device), sweep, device)
    with tabs[7]:
        name, best = shortest_known(solved)
        if best:
            title, how = "Shortest round trip", f"Found by {ROUND_TRIPS[name][0]}, which is exact."
        else:
            best = solved["nearest_neighbour_2opt"]
            title = "Best round trip found"
            how = ("Found by nearest neighbour + 2-opt. With this many provinces no exact solver "
                   "runs, so it may not be the shortest.")
        show(convert.best_route(title, how, best["best_route"], names,
                                [["Route length", convert.km(best["best_cost_km"])]], legs))
        st.subheader("Round trips")
        st.dataframe(round_trip_table(chosen, solved, quantum, on_device), hide_index=True)
        st.caption("The 'Checked' column counts different things, so it is not one scale.")
        st.subheader(f"Roads from {data.START} to {goal}")
        st.dataframe(search_table(goal), hide_index=True)


# Streamlit runs this file as "__main__". The GM-QAOA worker process imports it again
# when it starts (Windows starts processes that way), and must not run the page.
if __name__ == "__main__":
    main()
