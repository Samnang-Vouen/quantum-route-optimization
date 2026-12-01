# Faster loading of the web app: implementation notes

> **Note (later change):** Held-Karp, Dijkstra and A* were removed from the project, and
> nearest neighbour + 2-opt was split into two separate algorithms, *nearest neighbour*
> and *2-opt* (2-opt now starts from the provinces in the order given). The
> measurements below were made before that and are kept as a record.

A handover note for making the Streamlit app ([`web/app.py`](../web/app.py)) load faster.
The rule for this task is **measure, don't guess**: every change must be justified by a
timing, and the result shown as timings **before and after**.

**Status:** the baseline below was measured on 2026-11-28. Some speed-ups are already in
place (section 2); the fixes in section 5 are not started.

---

## 1. The task

1. **Time the imports.** Run `python -X importtime web/app.py 2> imports.txt` and list
   the 10 slowest.
2. **Time each section of `web/app.py`:** loading data, building each tab, building the
   map HTML. Print the times.
3. **Report the size in MB** of the HTML/JSON sent to each map.
4. **Fix the biggest cause first.** Candidates: precompute results, add `st.cache_data`,
   remove heavy imports, render only the selected tab, keep the animation in JavaScript.
5. **Show the timings before and after** (a table like section 7).

---

## 2. Already done: don't redo these

| Speed-up | Where |
|---|---|
| **Nothing is computed on the first visit.** The page shows the province selector and a *Find routes* button; work starts only when it is pressed. | `main()` in `app.py` (`st.form`) |
| **Results are cached on disk** (`st.cache_data(persist="disk")`), so they survive a restart. A code fingerprint (`code_fingerprint()`, hashing `src/`, `web/convert.py`, `web/quantum_job.py` and the data files) starts a fresh cache when the code or data change. | `app.py`, top |
| **GM-QAOA (≈ 95 s) runs in a background worker process.** The rest of the page does not wait for it; its result is saved in `.cache/quantum/`. | `web/quantum_job.py`, `start_quantum` / `quantum_state` / `wait_for_quantum` in `app.py` |
| **Road legs are cached one pair at a time**, so a new selection only computes the roads it lacks. | `road_point`, `road_leg` in `app.py` |
| **The road graph is not loaded when everything is cached.** `real_roads()` checks whether the file exists instead of loading it. | `app.py` |
| **Big animations are capped.** Brute force is animated up to 7 provinces and Held-Karp up to 10; above that only the answer is shown. | `ANIMATE`, `RUN` in `app.py` |
| **The animation already runs in JavaScript.** Each map gets its frames once, as JSON, and the browser plays them; Streamlit does not rerun per frame. | `web/player.py`, `web/player_page/player.js` |

---

## 3. Baseline measurements

### 3.1 Imports (`python -X importtime web/app.py`): 12.9 s in total

The 10 slowest packages (cumulative time, including what each imports):

| Package | Time | Imported by |
|---|---|---|
| osmnx | 2.65 s | `src/data.py` (only needed to download or load the road graph) |
| pandas | 2.56 s | `app.py`, `src/data.py` |
| qiskit | 2.28 s | `src/quantum/*.py` |
| streamlit | 2.03 s | `app.py` |
| networkx | 1.18 s | `src/data.py`, `web/convert.py` |
| geopandas | 0.48 s | through osmnx |
| matplotlib | 0.48 s | `src/quantum/figures.py` |
| numpy | 0.44 s | everywhere |
| qiskit_aer | 0.30 s | `src/quantum/*.py` |
| requests | 0.28 s | `src/data.py` |

By module of this project: `src.quantum.figures` 4.1 s (qiskit + matplotlib),
`src.classical` 3.9 s (through `src.data`: osmnx, networkx).

**Important:** Streamlit imports once **per server start**, not per visitor. Faster
imports shorten the start-up and the first page, not later visits.

### 3.2 First run for 3 provinces (nothing cached)

Measured by timing each step on its own (`Battambang, Kampot, Siem Reap`):

| Section | Time |
|---|---|
| Load the road graph (`data/roads.graphml`, 48 MB) | **9.6–15 s** |
| Road legs between the 4 places | 1.4 s |
| Classical round-trip solvers | < 0.1 s |
| Dijkstra: search + build its map | 2.1 + 1.8 s |
| A*: search + build its map | 1.2 + 1.8 s |
| Grover simulation | 2.3 s |
| Draw the circuit pictures | 4.8 s |
| GM-QAOA | ≈ 95 s, **in the background** (does not block the page) |

### 3.3 Size of the HTML sent to each map

For the same 3 provinces:

| Map | Size |
|---|---|
| Dijkstra | 0.28 MB |
| A* | 0.19 MB |
| Brute force | 0.05 MB |
| Held-Karp | 0.05 MB |
| Nearest neighbour + 2-opt | 0.05 MB |
| Grover then QAOA | not measured separately: at most 0.3 MB (the largest map in an earlier full-page test) |
| Compare | 0.05 MB |
| **Total** | **0.66 MB** without Grover then QAOA, **at most ≈ 1 MB** with it |

Bigger selections, measured earlier: brute force with 7 provinces 4.2 MB (8 would be 35
MB, which is why it stops animating at 7), Held-Karp with 10 provinces 5.7 MB, 2-opt with
all 24 provinces 1.8 MB.

**Conclusion from the baseline:** for typical selections the HTML size is **not** the
problem. The biggest costs are the **road graph load** (10–15 s) and the **imports**
(13 s at server start), then the road searches and circuit pictures (≈ 12 s together).

---

## 4. How to measure

**Imports.** Keep `imports.txt` out of the project folder. This lists the slowest whole
packages:

```python
import re
best = {}
for line in open("imports.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"import time:\s+\d+\s+\|\s+(\d+)\s+\|\s*(\S+)", line)
    if m and "." not in m[2]:
        best[m[2]] = max(best.get(m[2], 0), int(m[1]) / 1e6)
for name, seconds in sorted(best.items(), key=lambda x: -x[1])[:10]:
    print(f"{seconds:5.2f} s  {name}")
```

**Sections of `app.py`.** Add a small timer and wrap each section: loading data, each
tab, and each map's HTML:

```python
import time
from contextlib import contextmanager

@contextmanager
def timed(label):
    began = time.perf_counter()
    yield
    print(f"[timing] {label}: {time.perf_counter() - began:.2f} s", flush=True)

with timed("tab: Dijkstra"):
    ...
```

The times appear in the terminal running `streamlit run web/app.py`. Remove the timers,
or put them behind a setting, when done.

**Map sizes.** In `show()` in `app.py`, measure `len(html.encode()) / 1e6` of the string
from `player.build_html(...)` and print it with the map's title.

**Cold and warm.** Measure two cases and report both:

- **Cold:** restart the server **and** clear every cache: `streamlit cache clear`, and
  delete `.cache/quantum/`.
- **Warm:** the same selection again, without restarting.

The disk cache makes warm runs fast, so a cold-only or warm-only number is misleading.

---

## 5. Fixes, biggest first

### 5.1 Precompute the road data, so the app never loads the road graph

**Why:** the road graph load is the largest single cost (10–15 s), and it happens on every
server start for any selection that is not yet cached.

The app needs the graph for only two things:

1. **Road legs between provinces:** 24 + 1 places, so 300 pairs. Measured: about 17–27 s
   for all of them, once.
2. **Dijkstra and A\* from Phnom Penh to the farthest chosen province:** at most 24
   goals × 2 searches, about 3.5 s each, so about 3 minutes once.

Compute both once, with a script, and save them in `data/` (for example
`data/road_legs.pkl` and `data/road_searches.pkl`). The app then reads them and never
loads `roads.graphml`. `code_fingerprint()` already includes the files in `data/`, so the
cache resets when they change.

Keep `road_graph()` as the fallback when a precomputed file is missing.

### 5.2 Render only the selected tab

**Why:** `st.tabs` builds **every** tab on every run, including Dijkstra and A\*, which
need the road searches even if the user never opens them.

Replace `st.tabs` with a control that picks one view, such as `st.segmented_control` or
`st.radio(horizontal=True)`, and build only that view. With the disk cache, switching
views stays fast after the first time.

**Trade-off:** switching between views reruns the script instead of being instant in the
browser. Measure both.

### 5.3 Lazy imports of heavy packages

**Why:** 13 s of imports at server start.

Import heavy packages inside the functions that need them, not at the top of a module:

- **osmnx** in `src/data.py`: only `_download_roads` and `build_road_graph` use it. With
  5.1 done, normal use never needs it.
- **qiskit, qiskit_aer and matplotlib** (`src/quantum/`): only the quantum view and the
  background worker need them. In `app.py`, import `figures`, `grover` and `qaoa` where
  the quantum view is built.

Measure again with `-X importtime` after each change. Keep imports at the top where the
saving is small: readability matters too.

### 5.4 Check for missing caches

Most work is already cached. Check what still runs on every rerun, using the section
timers:

- `player.build_html(...)` in `show()`, for each map;
- the `convert.*` calls outside cached functions, for example `convert.brute_force(...)`
  in `round_trip_tab`.

Cache them only if the timers show they matter.

### 5.5 Keep the animation in JavaScript

It already is (section 2). Do not move animation steps into Python, for example
`st.rerun` per frame: that would send the page again for every frame.

---

## 6. Pitfalls

1. **The background worker imports `app.py` again** when it starts (Windows starts
   processes that way). `app.py` must keep ending with `if __name__ == "__main__":
   main()`, and job functions must stay in `web/quantum_job.py`.
2. **Never call Streamlit from the worker process.**
3. **The disk cache can hide a slow path.** A fast warm run can hide a slow cold one, so
   always measure cold (section 4).
4. **Precomputed files must match the code that made them.** Keep the script that makes
   them in the project, and rerun it when `src/data.py`, `src/classical/` or
   `web/convert.py` change.
5. **Don't change results.** Compare the Compare tab's tables before and after: every
   length and count must be identical.

---

## 7. Before and after: fill in

| Measurement | Before | After |
|---|---|---|
| Imports at server start | 12.9 s | |
| Empty page (first visit) | | |
| Find routes, 3 provinces, cold: until the classical tabs show | | |
| Find routes, 3 provinces, warm | | |
| Find routes, 24 provinces, cold | | |
| Largest map HTML (3 provinces) | 0.28 MB | |
| Total map HTML (3 provinces) | 0.66 MB + Grover then QAOA (≤ 0.3 MB) | |

---

## 8. Checklist

- [ ] Imports timed, 10 slowest listed (section 3.1 has the baseline)
- [ ] Section timers added to `app.py`; cold and warm times recorded
- [ ] Map HTML sizes logged
- [ ] 5.1: road legs and road searches precomputed; the app no longer loads the graph
- [ ] 5.2: only the selected view is built
- [ ] 5.3: heavy imports moved into the functions that use them
- [ ] 5.4: remaining uncached work checked
- [ ] Results unchanged (pitfall 5)
- [ ] Before-and-after table filled in (section 7)
