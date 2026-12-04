"""Pictures of the quantum stages: circuit diagrams and a probability chart.

Every function returns matplotlib figures, so the same pictures are shown in the
web app and saved for the docs and the report. Nothing here changes an algorithm:
the circuits are the real ones from grover.py and qaoa.py, only drawn.
"""
from io import BytesIO

import matplotlib

matplotlib.use("Agg")  # draw to images, never to a window
import matplotlib.pyplot as plt  # noqa: E402
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402

from src.quantum import grover, qaoa  # noqa: E402

# Chart colours and ink (light mode), from the validated reference palette.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, in this fixed order
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def png(figure, dpi=200):
    """Return the figure as PNG bytes, and close it."""
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return buffer.getvalue()


# ---- circuit helpers ----------------------------------------------------------

def _draw(circuit, **options):
    return circuit.draw("mpl", **options)


def _box(circuit, label):
    """Return a circuit as one labelled box. The spaces keep the label clear of the
    qubit numbers Qiskit writes inside each box."""
    return circuit.to_gate(label=f"  {label}  ")


def _relabel(circuit, labels):
    """Return a copy where the gates named in `labels` show that label instead."""
    out = circuit.copy_empty_like()
    for step in circuit.data:
        operation = step.operation
        if operation.name in labels:
            operation = operation.to_mutable()
            operation.label = labels[operation.name]
        out.append(operation, step.qubits, step.clbits)
    return out


def _rounded(circuit, parameter, places=1):
    """Return a copy whose angles (number * parameter) are rounded, for a readable
    picture. The real circuit keeps the full numbers."""
    def tidy(angle):
        return round(float(angle.assign(parameter, 1)), places) * parameter

    out = circuit.copy_empty_like()
    out.global_phase = tidy(circuit.global_phase)
    for step in circuit.data:
        operation = step.operation.to_mutable()
        operation.params = [tidy(angle) for angle in operation.params]
        out.append(operation, step.qubits, step.clbits)
    return out


def _oracle_labelled(k):
    """The real oracle with a labelled barrier before each part (pictures only)."""
    n, total = k * k, grover.total_qubits(k)
    names = [f"row {i + 1}" for i in range(k)] + [f"stop {t + 1}" for t in range(k)]
    checks = [grover.line_check(line, n + h, total) for h, line in enumerate(grover.lines(k))]
    flags = list(range(n, total))
    qc = QuantumCircuit(total)
    for name, check in zip(names, checks):
        qc.barrier(label=name)
        qc.compose(check, inplace=True)
    qc.barrier(label="all lines fine?")
    qc.mcp(3.141592653589793, flags[:-1], flags[-1])
    qc.barrier(label="reset helpers")
    for check in reversed(checks):
        qc.compose(check, inplace=True)
    return qc


MAX_DRAWN_ITERATIONS = 8  # more iterations (k = 4 has 41) are drawn as one box


def _iteration_labels(iterations, word):
    """One label per drawn box: every iteration, or one box for all of them.

    A drawn box always stands for exactly one iteration's gates; with many
    iterations the picture shows one box, labelled with how often it repeats, so
    the drawing stays readable (the real circuit still has all of them).
    """
    if iterations <= MAX_DRAWN_ITERATIONS:
        return [f"{word} {it}" for it in range(1, iterations + 1)]
    return [f"{word} × {iterations}"]


def _one_box(iterations):
    if iterations <= MAX_DRAWN_ITERATIONS:
        return ""
    return f" (drawn as one box marked × {iterations}: the box is repeated {iterations} times)"


# ---- circuits -----------------------------------------------------------------

def grover_circuits(k):
    """Return [(key, title, figure)], the Grover circuit for k provinces."""
    n, total, iterations = k * k, grover.total_qubits(k), grover.grover_iterations(k)
    helpers = grover.helper_qubits(k)

    iteration = QuantumCircuit(total)
    iteration.append(grover.validity_oracle(k).to_gate(label="   Oracle   "), range(total))
    iteration.append(grover.diffuser(n).to_gate(label="   Diffuser   "), range(n))
    overview = QuantumCircuit(total)
    overview.h(range(n))
    for label in _iteration_labels(iterations, "Iteration"):
        overview.append(iteration.to_gate(label=f"  {label}  "), range(total))

    first_line = grover.line_check(grover.lines(k)[0], n, total)
    return [
        ("overview", f"Whole circuit: H on the {n} route qubits, then {iterations} iteration"
         f"{'s' if iterations != 1 else ''}{_one_box(iterations)}. Qubits {n}–{total - 1} are "
         f"the {helpers} helpers",
         _draw(overview, fold=-1)),
        ("iteration", "One iteration: the oracle, then the diffuser (route qubits only)",
         _draw(iteration)),
        ("oracle", f"Oracle: check each of the {k} rows and {k} stops into a helper, flip the "
         "sign when all helpers are 1, then reset the helpers", _draw(_oracle_labelled(k), fold=-1)),
        ("oracle_block", f"One check: helper {n} becomes 1 when exactly one of qubits "
         f"{', '.join(map(str, grover.lines(k)[0]))} (province 1 at each stop) is 1. Open "
         "circles mean 'is 0'", _draw(first_line)),
        ("diffuser", "Diffuser: reflects every amplitude about the average", _draw(grover.diffuser(n))),
    ]


def qaoa_circuits(distances, k, p):
    """Return [(key, title, figure)], the QAOA circuits for these distances.

    distances: (k+1) x (k+1) table in km, the start first, as in qaoa.py.
    """
    n, total = k * k, grover.total_qubits(k)
    gammas = [Parameter(f"γ{i}") for i in range(1, p + 1)]
    betas = [Parameter(f"β{i}") for i in range(1, p + 1)]

    # The Grover circuit as one box called U, so the mixer's structure is visible.
    grover_circuit = grover.grover_circuit(k)
    U = QuantumCircuit(total, name="U")
    U.append(grover_circuit.to_gate(label="U"), range(total))
    grover_name = U.data[0].operation.name

    gm = QuantumCircuit(total)
    gm.append(_box(grover_circuit, "  U  "), range(total))
    for gamma, beta in zip(gammas, betas):
        gm.append(_box(qaoa.cost_layer(gamma, distances, k), f"Cost({gamma.name})"), range(n))
        gm.append(_box(qaoa.grover_mixer(beta, U, k), f"Mixer({beta.name})"), range(total))

    mixer = _relabel(qaoa.grover_mixer(betas[0], U, k),
                     {grover_name: "   U   ", f"{grover_name}_dg": "   U†   "})

    # The cost layer in three groups, because all its gates in one picture are
    # unreadable. Angles are rounded to 1 decimal place in the picture only.
    layer = _rounded(qaoa.cost_layer(gammas[0], distances, k), gammas[0])

    def same_line(step):
        """True if a CP joins two qubits in one row or one column of the k x k grid."""
        a, b = (layer.find_bit(q).index for q in step.qubits)
        return a // k == b // k or a % k == b % k

    groups = [
        ("cost_single", "Cost layer, single-qubit gates (and the global phase)",
         lambda step: step.operation.name == "p"),
        ("cost_distance", "Cost layer, distance gates: two provinces at consecutive stops",
         lambda step: step.operation.name == "cp" and not same_line(step)),
        ("cost_penalty", "Cost layer, penalty gates: two qubits in one row or column",
         lambda step: step.operation.name == "cp" and same_line(step)),
    ]
    cost_pictures = []
    for key, title, keep in groups:
        part = layer.copy_empty_like()
        if key != "cost_single":
            part.global_phase = 0  # shown once, with the single-qubit gates
        for step in layer.data:
            if keep(step):
                part.append(step)
        if part.data:  # with one province there are no two-qubit gates
            cost_pictures.append((key, title, _draw(part, fold=-1)))

    return [
        ("overview", f"GM-QAOA, p = {p}: Grover's state U, then {p} rounds of cost layer "
         "and Grover mixer", _draw(gm, fold=-1)),
        ("mixer", "Grover mixer: U†, a phase on |0…0⟩ only, then U", _draw(mixer)),
        *cost_pictures,
    ]


def whole_circuit(distances, k, p):
    """Return (key, title, figure): the whole process as one circuit.

    Stage 1, Grover: H on the route qubits, then every iteration (oracle + diffuser),
    which leaves every valid route equally likely. Stage 2, QAOA: p rounds of cost
    layer and Grover mixer, which move the probability onto the shortest route.
    Then the route qubits are measured. It is the same circuit as
    qaoa.gm_qaoa_circuit with Grover's circuit as U (the one the noise stage runs),
    drawn with Grover's iterations visible instead of one box.
    """
    n, helpers, iterations = k * k, grover.helper_qubits(k), grover.grover_iterations(k)
    route, helper = QuantumRegister(n, "route"), QuantumRegister(helpers, "helper")
    result = ClassicalRegister(n, "result")
    qc = QuantumCircuit(route, helper, result)
    everything = [*route, *helper]

    iteration = grover.validity_oracle(k).compose(grover.diffuser(n), qubits=range(n))
    qc.barrier(label="Stage 1: Grover")
    qc.h(route)
    for label in _iteration_labels(iterations, "Grover"):
        qc.append(_box(iteration, label), everything)

    U = grover.grover_circuit(k)  # the mixer needs the whole Grover circuit
    qc.barrier(label="Stage 2: cost + mixer")
    for layer in range(1, p + 1):
        gamma, beta = Parameter(f"γ{layer}"), Parameter(f"β{layer}")
        qc.append(_box(qaoa.cost_layer(gamma, distances, k), f"Cost({gamma.name})"), route)
        qc.append(_box(qaoa.grover_mixer(beta, U, k), f"Mixer({beta.name})"), everything)

    qc.barrier(label="Measure")
    qc.measure(route, result)
    title = (f"GM-QAOA as one circuit ({n} route qubits + {helpers} helpers): "
             f"Grover, {iterations} iterations{_one_box(iterations)}, then p = {p} rounds of "
             "cost layer and Grover mixer, then measure")
    return "whole", title, _draw(qc, fold=-1)


# ---- probability chart --------------------------------------------------------

def _small_percent(v):
    """A probability as a percentage, keeping the digits of tiny values: random guessing
    for 4 provinces is 0.003% per tour, which "<0.1%" or "0.0%" would hide."""
    if v == 0:
        return "0%"
    if 0.999 <= v < 1:  # 99.96% must not show as 100.0%
        return f"{100 * v:.2f}%"
    if v >= 0.001:
        return f"{100 * v:.1f}%"
    digits = 0
    while round(100 * v, digits) == 0:
        digits += 1
    return f"{100 * v:.{digits}f}%"

def probability_chart(rows, series, title, colours=None, label_all=False):
    """Return a horizontal grouped bar chart of probabilities.

    rows: row labels, top to bottom. series: {name: [probability per row]}, coloured
    in a fixed order (or by colours: one colour per series). Only the last series
    gets value labels, unless label_all; the full numbers belong in a table next to
    the chart.
    """
    colours = colours or SERIES
    if len(series) > len(colours):
        raise ValueError(f"at most {len(colours)} series")
    count = len(series)
    slot = min(0.36, 0.8 / count - 0.03)  # height of one bar, as a share of a row
    figure, ax = plt.subplots(figsize=(7.5, 0.75 + max(0.62, 0.21 * count) * len(rows)))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s, (name, values) in enumerate(series.items()):
        # bars of one row sit next to each other with a small gap, top series first
        offset = (s - (count - 1) / 2) * (slot + (0.04 if count <= 2 else 0.03))
        positions = [r + offset for r in range(len(rows))]
        ax.barh(positions, [100 * v for v in values], height=slot, color=colours[s], label=name,
                zorder=2)
        if label_all or s == count - 1:  # label the result, not every bar
            for y, v in zip(positions, values):
                if label_all and v == 0:
                    continue  # many series: an empty bar needs no "0%"
                text = _small_percent(v)
                ax.text(100 * v + 1, y, text, va="center", ha="left", fontsize=9, color=INK_SECONDARY)
    ax.set_yticks(range(len(rows)), rows, fontsize=10, color=INK)
    ax.invert_yaxis()  # first row at the top
    ax.set_xlim(0, 112)  # room for the labels after a 100% bar
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    if count > 2:  # many bars per row: a thin line between rows keeps the groups apart
        for r in range(len(rows) - 1):
            ax.axhline(r + 0.5, color=GRID, linewidth=0.8, zorder=1)
    columns = count if count <= 3 else 2
    legend_rows = -(-count // columns)
    # the legend sits under the title: one line of legend is about 16 points high
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12 + 16 * legend_rows)
    legend = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=columns,
                       frameon=False, fontsize=9, handlelength=1.2)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    figure.tight_layout()
    return figure


def stages_chart(frames, order, labels, title):
    """Return each tour's probability through both stages, as two panels side by side:
    Grover's iterations, then QAOA's improvements. One y-axis (0-100%) for both.

    frames: Grover's frames, then QAOA's (each with tour_prob and invalid_prob).
    order: tour numbers (positions in tour_prob), shortest first; at most 3.
    labels: {tour number: label}.
    """
    if len(order) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} tours")
    stages = [[f for f in frames if f["stage"] == "grover"], [f for f in frames if f["stage"] == "qaoa"]]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True,
                                gridspec_kw={"width_ratios": [1, 2], "wspace": 0.06})
    figure.patch.set_facecolor(SURFACE)
    names = ["Stage 1: Grover iteration", "Stage 2: cost + mixer, optimiser improvement (best start)"]
    for ax, stage, name, first in zip(axes, stages, names, (0, 1)):
        ax.set_facecolor(SURFACE)
        steps = range(first, first + len(stage))
        marker = "o" if len(stage) <= 12 else None
        same = all(max(f["tour_prob"][j] for j in order) - min(f["tour_prob"][j] for j in order) < 1e-9
                   for f in stage)
        if same and len(order) > 1:
            # Lines on top of each other would show only the last one: draw one line and
            # say that it stands for every tour (in Grover they are equal by design).
            values = [100 * f["tour_prob"][order[0]] for f in stage]
            ax.plot(steps, values, color=INK_SECONDARY, linewidth=2, marker=marker, markersize=5,
                    zorder=3)
            ax.annotate(" = ".join(labels[j].split(" ")[0] for j in order) + "\n(each tour)",
                        (steps[-1], values[-1]), xytext=(0, 12), textcoords="offset points",
                        ha="right", va="bottom", fontsize=9, color=INK_SECONDARY)
        else:
            for slot, j in enumerate(order):
                ax.plot(steps, [100 * f["tour_prob"][j] for f in stage], color=SERIES[slot],
                        linewidth=2, marker=marker, markersize=5, label=labels[j], zorder=3)
        ax.plot(steps, [100 * f["invalid_prob"] for f in stage], color=MUTED, linewidth=2,
                linestyle=(0, (4, 3)), label="Invalid bitstrings", zorder=2)
        ax.set_xlabel(name, fontsize=9, color=INK_SECONDARY)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.tick_params(length=0, labelsize=9, colors=MUTED)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(BASELINE)
    axes[0].set_ylim(0, 105)
    axes[0].set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    axes[1].spines["left"].set_visible(False)
    last = stages[1][-1]["tour_prob"][order[0]]  # label the result: the shortest tour at the end
    axes[1].annotate(f"{100 * last:.1f}%", (len(stages[1]), 100 * last), xytext=(6, 0),
                     textcoords="offset points", va="center", fontsize=9, color=INK_SECONDARY)
    axes[0].set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    legend = axes[1].legend(loc="center right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    return figure


# ---- noise chart ----------------------------------------------------------------

def noise_chart(levels, series, baseline, title, fez=None):
    """Return one number (a probability) against the depolarizing noise level p.

    levels: the p values, without 0. series: {circuit: [ideal, value at each level]},
    at most 3, coloured in a fixed order. baseline: what random guessing gives, drawn
    as a dashed grey line. fez: optional (x, {circuit: value}): FakeFez, drawn as one
    diamond per circuit at its typical two-qubit error x.
    """
    if len(series) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} series")
    xs = [0, *levels]
    figure, ax = plt.subplots(figsize=(7.5, 4.2))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xscale("symlog", linthresh=min(levels))  # shows p = 0 next to the smallest p ... 1
    ax.axhline(100 * baseline, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.annotate("random guessing", (xs[-1], 100 * baseline), xytext=(0, 5),
                textcoords="offset points", ha="right", va="bottom", fontsize=9, color=MUTED)
    for slot, (name, values) in enumerate(series.items()):
        ax.plot(xs, [100 * v for v in values], color=SERIES[slot], linewidth=2, marker="o",
                markersize=5, label=name, zorder=3)
        ax.annotate(f"{100 * values[0]:.0f}%", (0, 100 * values[0]), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=9,
                    color=SERIES[slot])
        if fez:
            x, at = fez
            ax.plot([x], [100 * at[name]], marker="D", markersize=8, color=SERIES[slot],
                    markeredgecolor=INK, markeredgewidth=1, linestyle="none", zorder=4)
    if fez:
        x, at = fez
        ax.annotate("FakeFez", (x, max(100 * v for v in at.values())), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=9, color=INK)
    ax.set_xlim(-0.4 * min(levels), 1.4)
    ax.set_xticks(xs, ["0\n(ideal)", *[f"{p:g}" for p in levels]], fontsize=9, color=MUTED)
    ax.set_xlabel("Error per gate, p", fontsize=9, color=INK_SECONDARY)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9,
                  color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    legend = ax.legend(loc="upper right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    figure.tight_layout()
    return figure


# ---- comparison chart -----------------------------------------------------------

def compare_chart(bars, random_level, title):
    """Return a horizontal bar chart: each algorithm's chance of giving the shortest route.

    bars: [(label, probability or None, kind, note)], top to bottom; kind is
    "classical" (first colour), "quantum" (second colour) or "noise" (grey: noise made
    the answer random). None means not known (drawn as text). note is printed after
    the value. random_level: random guessing, drawn as a dashed line, or None.
    """
    colour = {"classical": SERIES[0], "quantum": SERIES[1], "noise": MUTED}
    figure, ax = plt.subplots(figsize=(7.5, 0.9 + 0.55 * len(bars)))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for y, (label, p, kind, note) in enumerate(bars):
        if p is None:
            ax.text(1, y, note, va="center", ha="left", fontsize=9, color=MUTED)
            continue
        ax.barh(y, 100 * p, height=0.55, color=colour[kind], zorder=2)
        ax.text(100 * p + 1, y, _small_percent(p) + (f"  {note}" if note else ""), va="center",
                ha="left", fontsize=9, color=INK_SECONDARY)
    if random_level is not None:
        ax.axvline(100 * random_level, color=INK, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
        ax.annotate(f"random guessing ({_small_percent(random_level)})",
                    (100 * random_level, len(bars) - 0.45), xytext=(4, 0),
                    textcoords="offset points", va="bottom", ha="left", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(bars)), [label for label, _, _, _ in bars], fontsize=10, color=INK)
    ax.set_ylim(len(bars) - 0.3, -0.6)  # first bar at the top, room below for the label
    ax.set_xlim(0, 135)  # room for the labels after a 100% bar
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=9,
                  color=MUTED)
    ax.set_xlabel("Chance of getting the shortest route", fontsize=9, color=INK_SECONDARY)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    from matplotlib.patches import Patch
    used = [kind for kind in ("classical", "quantum", "noise") if any(b[2] == kind for b in bars)]
    names = {"classical": "Classical", "quantum": "Quantum", "noise": "Quantum, random (noise)"}
    legend = ax.legend([Patch(color=colour[kind]) for kind in used], [names[kind] for kind in used],
                       loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(used),
                       frameon=False, fontsize=9, handlelength=1.2)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=28)  # the legend sits under it
    figure.tight_layout()
    return figure


# ---- scaling chart --------------------------------------------------------------

SCALING_LINES = {  # series -> (label, colour slot, line style, marker)
    "brute_force": ("Brute force: routes tried (k!)", 0, "-", "o"),
    "nearest_neighbour": ("Nearest neighbour: distances compared", 2, "-", "s"),
    "two_opt": ("2-opt: routes scored", 2, (0, (1, 1.5)), "D"),
    "grover": ("Grover, this project: oracle calls", 1, "-", "o"),
    "grover_ideal": ("Grover, ideal encoding (theory): oracle calls", 1, (0, (5, 3)), None),
}


def scaling_chart(work, current_k, simulated_max_k, title):
    """Return a log-scale chart of how each algorithm's work grows with the number of
    provinces k. work: {series: {k: steps}} (src/scaling.py). current_k: the chosen
    trip, marked with a ring. simulated_max_k: up to here the quantum algorithms are
    simulated in this project; the region is shaded."""
    figure, ax = plt.subplots(figsize=(8.5, 4.8))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ks = sorted(work["brute_force"])
    ax.axvspan(ks[0] - 0.3, simulated_max_k + 0.3, color=GRID, alpha=0.5, zorder=0, lw=0)
    ax.text(ks[0] - 0.2, 0.97, f"quantum simulated here (k ≤ {simulated_max_k})",
            transform=ax.get_xaxis_transform(), va="top", ha="left", fontsize=8, color=MUTED)
    ends = {}  # series -> log10 of the line's last value, where its label goes
    for name, (label, slot, style, marker) in SCALING_LINES.items():
        values = work[name]
        xs = sorted(values)
        ys = [values[k] for k in xs]
        ax.plot(xs, ys, color=SERIES[slot], linestyle=style, linewidth=2, marker=marker,
                markersize=4, zorder=3)
        ends[name] = (xs[-1], ys[-1])
        if current_k in values:
            ax.plot([current_k], [values[current_k]], marker="o", markersize=11,
                    markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.2, zorder=4)
    ax.set_yscale("log")
    # Labels at the line ends, pushed apart where lines end close together (log scale).
    from math import log10
    placed, gap = [], 0.45  # at least this many powers of ten between two labels
    for name in sorted(ends, key=lambda n: ends[n][1]):
        y = log10(ends[name][1])
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        label, slot = SCALING_LINES[name][0], SCALING_LINES[name][1]
        ax.annotate(label, ends[name], xytext=(ends[name][0] + 0.15, 10 ** y),
                    textcoords="data", va="center", fontsize=8.5, color=SERIES[slot])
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
