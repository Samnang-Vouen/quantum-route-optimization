"""The website. Run from the project folder:  streamlit run web/app.py"""
import hashlib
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

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src import classical, data  # noqa: E402
from src.quantum import figures, grover, qaoa  # noqa: E402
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
# GM-QAOA takes about 1.5 minutes for 3 provinces, so it runs in a worker process
# (see quantum_job.py) that starts when Find routes is pressed. It keeps running when the page reruns or the
# selection changes, and its result is saved to a file, so it is computed only once.

@st.cache_resource
def quantum_jobs():
    """Return {"pool", "runs", "lock"}, shared by every visitor while the app runs.

    One worker process, so runs wait in line instead of slowing each other down. runs
    maps a result file to {"future", "started"}.
    """
    return {"pool": ProcessPoolExecutor(max_workers=1), "runs": {}, "lock": threading.Lock()}


def quantum_file(chosen):
    return QUANTUM_CACHE / f"{CODE}-{'-'.join(chosen).replace(' ', '_')}.pkl"


def start_quantum(chosen, retry=False):
    """Start the run in the background unless it is saved, running or waiting.

    retry: also start again after a failed run (Find routes was pressed).
    """
    path = quantum_file(chosen)
    if path.exists():
        return
    jobs = quantum_jobs()
    with jobs["lock"]:
        run = jobs["runs"].get(path)
        if run is not None and not (retry and run["future"].done()):
            return
        try:
            future = jobs["pool"].submit(quantum_job.compute, chosen, LAYERS, path)
        except BrokenProcessPool:  # an earlier run crashed the worker: start a new one
            jobs["pool"] = ProcessPoolExecutor(max_workers=1)
            future = jobs["pool"].submit(quantum_job.compute, chosen, LAYERS, path)
        jobs["runs"][path] = {"future": future, "started": None}


def quantum_state(chosen):
    """Return ("done", result), ("running", seconds so far), ("waiting", None),
    ("failed", error) or ("unknown", None)."""
    path = quantum_file(chosen)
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
def wait_for_quantum(chosen):
    """Check the background run every 2 s; when it ends, rerun the whole page so that
    the result shows everywhere it is used."""
    state, value = quantum_state(chosen)
    if state in ("done", "failed"):
        st.rerun()
    elif state == "waiting":
        st.info("Grover then QAOA is waiting for an earlier run to finish. This tab and the "
                "Compare table fill in by themselves.")
    else:
        st.info(f"Grover and GM-QAOA are running in the background ({value or 0:.0f} s so far; "
                "3 provinces take about 1.5 minutes). Explore the other tabs meanwhile: this "
                "tab and the Compare table fill in by themselves.")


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
        start_quantum(chosen, retry=submitted)
    names = [data.START, *chosen]
    goal = distances().loc[data.START, list(chosen)].idxmax()
    solved, legs = tours(CODE, chosen), road_legs(tuple(names))
    st.caption(f"Showing {k} province{'s' if k != 1 else ''}: {', '.join(chosen)}. "
               "Lengths are road distances.")

    tabs = st.tabs(["Dijkstra", "A*", "Brute force", "Held-Karp", "Nearest neighbour + 2-opt",
                    "Grover then QAOA", "Compare"])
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
        state, value = quantum_state(chosen)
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
            wait_for_quantum(chosen)
    with tabs[6]:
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
