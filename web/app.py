"""The website. Run from the project folder:  streamlit run web/app.py"""
import hashlib
import multiprocessing
import multiprocessing.forkserver
import pickle
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from itertools import combinations
from math import factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Where the worker processes come from. On macOS and Linux, starting a worker copies
# (forks) this process first, and once the map code has used PROJ (through osmnx),
# PROJ crashes in the copy: "Python quit unexpectedly". A fork server, started here
# before any map code runs, is a clean process that the workers are copied from
# instead. Windows has no fork server and starts workers without copying, so it
# keeps the default. This runs on every page run; after the first it only checks
# that the server is still there. The workers load this file too (as "__mp_main__");
# they must not start another fork server.
# The fork server itself loads nothing (by default it would load this page, and with
# it NumPy). NumPy's maths library on macOS is not safe to copy either: workers copied
# from a server that loaded it crashed on 3 provinces, where the matrices (512 x 512)
# are big enough for it to use several CPU cores. Each worker loads what it needs
# after it is copied.
if "forkserver" in multiprocessing.get_all_start_methods():
    WORKER_CONTEXT = multiprocessing.get_context("forkserver")
    WORKER_CONTEXT.set_forkserver_preload([])
    if __name__ == "__main__":
        multiprocessing.forkserver.ensure_running()
else:
    WORKER_CONTEXT = None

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
# The noise levels on the page's dial: dense where the circuits break down (0.0001 to
# 0.01), sparse above. Includes every level of the sweep (noise.LEVELS).
NOISE_DIAL = (0, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05,
              0.1, 0.2, 0.3, 0.5, 0.7, 1)
QUANTUM_CACHE = ROOT / ".cache" / "quantum"  # finished GM-QAOA runs, one file each
NOISE_CACHE = ROOT / ".cache" / "noise_web"  # finished noise sweeps, one file each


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


# ---- Grover then QAOA, and the noise sweep, in the background ---------------------
# GM-QAOA takes about 1.5 minutes for 3 provinces, so it runs in a worker process
# (see quantum_job.py) that starts when Find routes is pressed. The noise sweep runs
# right after it, in the same worker. Both keep running when the page reruns or the
# selection changes, and their results are saved to files, so each is computed only once.

JOBS = {  # kind -> (function run in the worker, folder for its results)
    "quantum": (quantum_job.compute, QUANTUM_CACHE),
    "noise": (quantum_job.compute_noise, NOISE_CACHE),
}


@st.cache_resource
def quantum_jobs():
    """Return {"pool", "runs", "lock"}, shared by every visitor while the app runs.

    One worker process, so runs wait in line instead of slowing each other down. runs
    maps a result file to {"future", "started"}.
    """
    return {"pool": new_pool(), "runs": {}, "lock": threading.Lock()}


def new_pool():
    """One worker process, started from the fork server (see WORKER_CONTEXT)."""
    return ProcessPoolExecutor(max_workers=1, mp_context=WORKER_CONTEXT)


def job_file(kind, chosen):
    return JOBS[kind][1] / f"{CODE}-{'-'.join(chosen).replace(' ', '_')}.pkl"


def start_job(kind, chosen, retry=False):
    """Start the run in the background unless it is saved, running or waiting.

    retry: also start again after a failed run (Find routes was pressed).
    """
    path = job_file(kind, chosen)
    if path.exists():
        return
    function = JOBS[kind][0]
    jobs = quantum_jobs()
    with jobs["lock"]:
        run = jobs["runs"].get(path)
        if run is not None and not (retry and run["future"].done()):
            return
        try:
            future = jobs["pool"].submit(function, chosen, LAYERS, path)
        except BrokenProcessPool:  # an earlier run crashed the worker: start a new one
            jobs["pool"] = new_pool()
            future = jobs["pool"].submit(function, chosen, LAYERS, path)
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


WAITING = {  # kind -> (waiting message, running message with {seconds})
    "quantum": ("Grover then QAOA is waiting for an earlier run to finish. This tab and the "
                "Compare table fill in by themselves.",
                "Grover and GM-QAOA are running in the background ({seconds:.0f} s so far; "
                "3 provinces take about 1.5 minutes). Explore the other tabs meanwhile: this "
                "tab and the Compare table fill in by themselves."),
    "noise": ("The noise sweep waits for Grover then QAOA to finish first. This tab fills in "
              "by itself.",
              "The noise sweep is running in the background ({seconds:.0f} s so far; 2 "
              "provinces take about 30 s, 3 provinces about 9 minutes). This tab fills in by "
              "itself."),
}


@st.fragment(run_every=2)
def wait_for(kind, chosen):
    """Check the background run every 2 s; when it ends, rerun the whole page so that
    the result shows everywhere it is used."""
    state, value = job_state(kind, chosen)
    waiting, running = WAITING[kind]
    if state in ("done", "failed"):
        st.rerun()
    elif state == "waiting":
        st.info(waiting)
    else:
        st.info(running.format(seconds=value or 0))


@st.cache_data(show_spinner="Drawing the Grover circuit…", persist="disk")
def grover_pictures(code, k):
    """Return [(key, title, PNG bytes)] for k provinces. Grover does not use distances."""
    return [(key, title, figures.png(figure, WEB_DPI))
            for key, title, figure in figures.grover_circuits(k)]


@st.cache_data(show_spinner="Drawing the QAOA circuits…", persist="disk")
def qaoa_pictures(code, chosen):
    """Return [(key, title, PNG bytes)]. The cost layer's angles depend on the distances."""
    names = [data.START, *chosen]
    table = distances().loc[names, names]
    return [(key, title, figures.png(figure, WEB_DPI))
            for key, title, figure in figures.qaoa_circuits(table, len(chosen), LAYERS)]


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
               "bitstrings are qubit patterns that are not routes. The probabilities are exact, "
               "from the simulator, not counted from shots.")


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


def round_trip_table(chosen, solved, quantum):
    """Return the round-trip comparison.

    quantum: the quantum result, COMPUTING while it runs, the error if it failed, or
    None if it is not run.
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
        skip("Grover then QAOA", "Not run", f"would need {k ** 2} qubits")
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


def quantum_tab(result, chosen, names, legs):
    """Show the finished quantum result: the animation, the probabilities, the circuits."""
    k = len(chosen)
    show(convert.quantum(
        result["tours"], result["lengths"], result["frames"], names,
        "Grover makes every valid route equally likely, then QAOA moves the "
        "probability to the shortest one. Drawn length and width show probability: "
        "no route is visited before another.", legs))
    st.subheader("Probabilities")
    probabilities(result)
    st.subheader(f"Grover circuit ({k ** 2} qubits)")
    pictures(grover_pictures(CODE, k))
    st.subheader(f"QAOA circuits (p = {LAYERS})")
    st.caption("The angles in the cost-layer pictures are rounded to one decimal place.")
    pictures(qaoa_pictures(CODE, chosen))


@st.cache_resource(show_spinner="Fitting the circuits to FakeFez…")
def noise_circuits(code, chosen, angles):
    """The circuits of the noise sweep, fitted to FakeFez once (see noise.prepare)."""
    names = [data.START, *chosen]
    return noise.prepare(distances().loc[names, names], len(chosen), angles, LAYERS)


@st.cache_data(show_spinner=False, persist="disk")
def noise_level(code, chosen, angles, p):
    """Rows for one noise level p that the sweep did not run (see noise.run_level)."""
    names = [data.START, *chosen]
    return noise.run_level(noise_circuits(code, chosen, angles), distances().loc[names, names],
                           len(chosen), p)


def noise_dial(result, chosen):
    """A slider for the noise level, like a volume control. Return (p, rows at p)."""
    rows, k = result["rows"], len(chosen)
    p = st.select_slider("Noise level p: the chance that each gate goes wrong", NOISE_DIAL,
                         value=0.001, format_func=lambda v: f"{v:g}", key="noise_dial")
    picked = [row for row in rows if row["noise"] == p]  # the sweep ran it already
    if not picked:
        with st.spinner(f"Running the circuits at p = {p:g}… "
                        f"({'about 40 s' if k >= 3 else 'a few seconds'})"):
            picked = noise_level(CODE, chosen, result["angles"], p)
    for column, row in zip(st.columns(len(picked)), picked):
        perfect = next(r for r in rows if r["circuit"] == row["circuit"] and r["noise"] == 0)
        change = 100 * (row["p_optimal"] - perfect["p_optimal"])
        column.metric(f"{row['circuit']}: P(shortest)", f"{row['p_optimal']:.1%}",
                      delta=f"{change:+.1f} points vs no noise" if p else None)
        column.caption(f"P(valid) {row['p_valid']:.1%} · about "
                       f"{row['two_qubit_gates'] * p:,.1f} errors per run in its "
                       f"{row['two_qubit_gates']:,} two-qubit gates")
    return p, picked


def noise_tab(result, chosen):
    """Show the finished noise sweep: the dial, two charts, the numbers, and the circuit
    sizes."""
    rows, guess, k = result["rows"], result["random_guess"], len(chosen)
    st.write("Each circuit is fitted to a fake IBM device (FakeFez: 156 qubits, gates cz, rz, sx "
             "and x) and run 4,000 times. Every sx, x and cz gate goes wrong with chance p: "
             "p = 0 is a perfect computer, p = 1 is pure random guessing. The QAOA angles are "
             "the best ones without noise.")
    if result["skipped"]:
        st.info(f"GM-QAOA is left out for {k} provinces: on FakeFez it holds the Grover circuit "
                "5 times, and simulating it with noise takes too long for the website.")
    st.subheader("Noise dial")
    dial = noise_dial(result, chosen)  # (p, rows at p), marked on both charts
    st.subheader("All noise levels")
    st.image(figures.png(figures.noise_chart(
        rows, "p_optimal", guess["p_optimal"], "Probability of measuring the shortest route",
        dial), WEB_DPI))
    st.image(figures.png(figures.noise_chart(
        rows, "p_valid", guess["p_valid"], "Probability of measuring a valid route", dial),
        WEB_DPI))
    st.caption(f"Random guessing gives P(shortest) {guess['p_optimal']:.1%} and "
               f"P(valid) {guess['p_valid']:.1%}: where every line ends at p = 1.")

    st.subheader("All numbers")
    st.dataframe(pd.DataFrame([{
        "Circuit": row["circuit"],
        "Noise": "FakeFez's own noise" if row["noise"] == "FakeFez" else f"p = {row['noise']:g}",
        "P(shortest)": f"{row['p_optimal']:.1%}",
        "P(valid)": f"{row['p_valid']:.1%}",
        "Approximation ratio": (None if row["approximation_ratio"] is None
                                else round(row["approximation_ratio"], 4)),
        "Distance from ideal": round(row["distance_from_ideal"], 3),
    } for row in rows]), hide_index=True)
    st.caption("FakeFez's own noise uses the measured errors of the real IBM Fez: gate errors, "
               "T1/T2 decay and readout errors. Distance from ideal is 0 for the perfect result "
               "and 1 for nothing alike.")

    st.subheader("Circuit size on FakeFez")
    sizes = {row["circuit"]: (row["two_qubit_gates"], row["depth"]) for row in rows}
    st.dataframe(pd.DataFrame([{"Circuit": name, "Two-qubit gates": two, "Depth": depth}
                               for name, (two, depth) in sizes.items()]), hide_index=True)
    st.caption("Every gate can go wrong, so a bigger circuit collects more errors: roughly "
               "gates × p errors per run.")


def main():
    st.set_page_config(page_title="Quantum Route Optimization", layout="wide")
    st.title("Shortest route through Cambodian provinces")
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
        start_job("noise", chosen, retry=submitted)  # runs after it, in the same worker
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
    else:
        state, quantum = None, None
    with tabs[5]:
        if not runs_quantum:
            st.info(f"QAOA would need {k ** 2} qubits, so it is not run. "
                    f"Choose at most {qaoa.MAX_K} provinces to see it.")
        elif state == "done":
            quantum_tab(quantum, chosen, names, legs)
        elif state == "failed":
            st.error(f"Grover then QAOA failed ({type(quantum).__name__}: {quantum}). "
                     "Press Find routes to try again.")
        else:
            wait_for("quantum", chosen)
    with tabs[6]:
        if not runs_quantum:
            st.info(f"The circuits would need {k ** 2} qubits, so the noise sweep is not run. "
                    f"Choose at most {qaoa.MAX_K} provinces to see it.")
        else:
            noise_state, noise_value = job_state("noise", chosen)
            if noise_state == "done":
                noise_tab(noise_value, chosen)
            elif noise_state == "failed":
                st.error(f"The noise sweep failed ({type(noise_value).__name__}: {noise_value}). "
                         "Press Find routes to try again.")
            else:
                wait_for("noise", chosen)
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
        st.dataframe(round_trip_table(chosen, solved, quantum), hide_index=True)
        st.caption("The 'Checked' column counts different things, so it is not one scale.")
        st.subheader(f"Roads from {data.START} to {goal}")
        st.dataframe(search_table(goal), hide_index=True)


# Streamlit runs this file as "__main__". The GM-QAOA worker process imports it again
# when it starts (Windows starts processes that way), and must not run the page.
if __name__ == "__main__":
    main()
