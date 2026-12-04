"""Charts for the Compare page: how far each algorithm's route is from the shortest,
and how long each one takes. Drawing only: the numbers come from web/app.py.

Kept out of src/ and out of the code fingerprint (app.py code_fingerprint), so a
change to a chart does not make the saved quantum results be computed again.
"""
import matplotlib

matplotlib.use("Agg")  # draw to images, never to a window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.quantum.figures import (BASELINE, GRID, INK, INK_SECONDARY, MUTED,  # noqa: E402
                                 SERIES, SURFACE)

COLOUR = {"classical": SERIES[0], "quantum": SERIES[1], "noise": MUTED}
KIND_NAMES = {"classical": "Classical", "quantum": "Quantum",
              "noise": "Quantum, random (noise)"}


def _bars(bars, title, xlabel, log=False):
    """A horizontal bar chart. bars: [(label, value or None, kind, text)], top to
    bottom; text is printed after the bar, or alone when value is None."""
    figure, ax = plt.subplots(figsize=(7.5, 0.9 + 0.55 * len(bars)))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    values = [v for _, v, _, _ in bars if v is not None]
    if log:
        low = min(v for v in values if v > 0) / 4 if values else 1
        high = max(values) * 60 if values else 10
        ax.set_xscale("log")
        ax.set_xlim(low, high)
    else:
        low, high = 0, (max(values) * 1.8 if values and max(values) > 0 else 1)
        ax.set_xlim(low, high)
    for y, (label, value, kind, text) in enumerate(bars):
        if value is None:
            ax.text(low, y, "  " + text, va="center", ha="left", fontsize=9, color=MUTED)
            continue
        ax.barh(y, value - low, left=low, height=0.55, color=COLOUR[kind], zorder=2)
        ax.text(max(value, low), y, "  " + text, va="center", ha="left", fontsize=9,
                color=INK_SECONDARY)
    ax.set_yticks(range(len(bars)), [label for label, _, _, _ in bars], fontsize=10, color=INK)
    ax.set_ylim(len(bars) - 0.4, -0.6)
    ax.set_xlabel(xlabel, fontsize=9, color=INK_SECONDARY)
    ax.tick_params(axis="x", labelsize=9, colors=MUTED)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    used = [kind for kind in COLOUR if any(b[2] == kind and b[1] is not None for b in bars)]
    legend = ax.legend([Patch(color=COLOUR[kind]) for kind in used],
                       [KIND_NAMES[kind] for kind in used], loc="lower left",
                       bbox_to_anchor=(0, 1.0), ncol=len(used), frameon=False, fontsize=9,
                       handlelength=1.2)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=28)
    figure.tight_layout()
    return figure


def distance_chart(rows, shortest):
    """Extra km of each algorithm's route compared with the shortest one."""
    bars = []
    for row in rows:
        if row["km"] is None:
            bars.append((row["name"], None, row["kind"], row.get("note") or "no route"))
            continue
        extra = row["km"] - shortest
        text = (f"{row['km']:,.1f} km · shortest" if extra <= 0.01 else
                f"{row['km']:,.1f} km · +{extra:,.1f} km")
        bars.append((row["name"], max(extra, 0.0), row["kind"], text))
    return _bars(bars, "Route length: extra km compared with the shortest route",
                 "Extra km (0 = the shortest route)")


def time_chart(rows, duration):
    """Time each algorithm took (log scale). duration(ms, simulated) formats a time."""
    bars = []
    for row in rows:
        if row["ms"] is None:
            bars.append((row["name"], None, row["kind"], row.get("time_note") or "–"))
        else:
            bars.append((row["name"], max(row["ms"], 1e-4), row["kind"],
                         duration(row["ms"], row["simulated"])))
    figure = _bars(bars, "Time to find the route (log scale)", "Time (log scale)", log=True)
    ax = figure.axes[0]
    low, high = ax.get_xlim()
    ticks = [(t, label) for t, label in TIME_TICKS if low <= t <= high]
    ax.set_xticks([t for t, _ in ticks], [label for _, label in ticks])
    ax.minorticks_off()
    return figure


TIME_TICKS = [(1e-3, "1 µs"), (1e-2, "10 µs"), (1e-1, "100 µs"), (1, "1 ms"), (10, "10 ms"),
              (100, "100 ms"), (1e3, "1 s"), (1e4, "10 s"), (1e5, "100 s"), (1e6, "17 min")]


# ---- how the work grows ---------------------------------------------------------

SCALING_LINES = {  # series -> (label, colour, line style, marker)
    "brute_force": ("Brute force: routes tried (k!)", SERIES[0], "-", "o"),
    "nearest_neighbour": ("Nearest neighbour: distances compared", SERIES[2], "-", "s"),
    "two_opt": ("2-opt: routes scored", SERIES[2], (0, (1, 1.5)), "D"),
    "gm_qaoa": ("GM-QAOA, this project: oracle calls per run", SERIES[1], "-", "o"),
    "gm_qaoa_ideal": ("GM-QAOA, ideal encoding (theory)", SERIES[1], (0, (5, 3)), None),
}


def scaling_chart(work, current_k, simulated_max_k, title):
    """A log-scale chart of how each algorithm's work grows with the number of
    provinces k. work: {series: {k: steps}}. current_k: the chosen trip, marked with a
    ring. simulated_max_k: up to here GM-QAOA is simulated in this project (shaded)."""
    from math import log10
    figure, ax = plt.subplots(figsize=(8.5, 4.8))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ks = sorted(work["brute_force"])
    ax.axvspan(ks[0] - 0.3, simulated_max_k + 0.3, color=GRID, alpha=0.5, zorder=0, lw=0)
    ax.text(ks[0] - 0.2, 0.97, f"GM-QAOA simulated here (k ≤ {simulated_max_k})",
            transform=ax.get_xaxis_transform(), va="top", ha="left", fontsize=8, color=MUTED)
    ends = {}
    for name, (label, colour, style, marker) in SCALING_LINES.items():
        values = work[name]
        xs = sorted(values)
        ys = [values[k] for k in xs]
        ax.plot(xs, ys, color=colour, linestyle=style, linewidth=2, marker=marker,
                markersize=4, zorder=3)
        ends[name] = (xs[-1], ys[-1])
        if current_k in values:
            ax.plot([current_k], [values[current_k]], marker="o", markersize=11,
                    markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.2, zorder=4)
    ax.set_yscale("log")
    placed, gap = [], 0.45  # labels at the line ends, at least this many decades apart
    for name in sorted(ends, key=lambda n: ends[n][1]):
        y = log10(ends[name][1])
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        label, colour = SCALING_LINES[name][0], SCALING_LINES[name][1]
        ax.annotate(label, ends[name], xytext=(ends[name][0] + 0.15, 10 ** y),
                    textcoords="data", va="center", fontsize=8.5, color=colour)
    ax.set_xticks(ks, [str(k) for k in ks], fontsize=9, color=MUTED)
    ax.set_xlim(ks[0] - 0.3, ks[-1] + 0.3)
    ax.set_xlabel("Provinces to visit, k  (ring: your trip)", fontsize=9, color=INK_SECONDARY)
    ax.set_ylabel("Work: basic steps (log scale)", fontsize=9, color=INK_SECONDARY)
    ax.tick_params(axis="y", labelsize=9, colors=MUTED)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    figure.tight_layout()
    return figure
