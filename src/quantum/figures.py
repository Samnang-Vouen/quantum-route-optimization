"""Pictures of the quantum stages: circuit diagrams and a probability chart.

Every function returns matplotlib figures, so the same pictures are shown in the
web app and saved for the docs and the report. Nothing here changes an algorithm:
the circuits are the real ones from grover.py and qaoa.py, only drawn.
"""
from io import BytesIO
from itertools import permutations

import matplotlib

matplotlib.use("Agg")  # draw to images, never to a window
import matplotlib.pyplot as plt  # noqa: E402
from qiskit import QuantumCircuit  # noqa: E402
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


def oracle_blocks(k):
    """Split the real oracle into [(order, circuit)], one block per route, in order.

    Each block is: X on the qubits that are 0 in the route, the MCZ, the same X again.
    """
    oracle = grover.validity_oracle(k)
    steps, at, blocks = list(oracle.data), 0, []
    for order in permutations(range(k)):
        size = 2 * grover.encode_route(order, k).count("0") + 1
        block = oracle.copy_empty_like()
        for step in steps[at:at + size]:
            block.append(step)
        blocks.append((order, block))
        at += size
    assert at == len(steps), "the oracle no longer has one X-MCZ-X block per route"
    return blocks


# ---- circuits -----------------------------------------------------------------

def grover_circuits(k):
    """Return [(key, title, figure)], the Grover circuit for k provinces."""
    n, iterations = k * k, grover.grover_iterations(k)
    blocks = oracle_blocks(k)

    # Barriers only separate the blocks in the picture; the real oracle has none.
    labelled = QuantumCircuit(n)
    for order, block in blocks:
        labelled.barrier(label="".join(map(str, order)))
        labelled.compose(block, inplace=True)

    iteration = QuantumCircuit(n)
    iteration.append(grover.validity_oracle(k).to_gate(label="   Oracle   "), range(n))
    iteration.append(grover.diffuser(n).to_gate(label="   Diffuser   "), range(n))
    overview = QuantumCircuit(n)
    overview.h(range(n))
    for it in range(1, iterations + 1):
        overview.append(iteration.to_gate(label=f"  Iteration {it}  "), range(n))

    first_order, first_block = blocks[0]
    return [
        ("overview", f"Whole circuit: H on every qubit, then {iterations} iteration"
         f"{'s' if iterations != 1 else ''}", _draw(overview, fold=-1)),
        ("iteration", "One iteration: the oracle, then the diffuser", _draw(iteration)),
        ("oracle", f"Oracle: one block per valid route ({k}! = {len(blocks)}), labelled with "
         "the route it marks", _draw(labelled, fold=-1)),
        ("oracle_block", f"One oracle block: marks the route {first_order}", _draw(first_block)),
        ("diffuser", "Diffuser: reflects every amplitude about the average", _draw(grover.diffuser(n))),
    ]


def qaoa_circuits(distances, k, p):
    """Return [(key, title, figure)], the QAOA circuits for these distances.

    distances: (k+1) x (k+1) table in km, the start first, as in qaoa.py.
    """
    n = k * k
    gammas = [Parameter(f"γ{i}") for i in range(1, p + 1)]
    betas = [Parameter(f"β{i}") for i in range(1, p + 1)]

    # The Grover circuit as one box called U, so the mixer's structure is visible.
    grover_circuit = grover.grover_valid_routes(k)[0]
    U = QuantumCircuit(n, name="U")
    U.append(grover_circuit.to_gate(label="U"), range(n))
    grover_name = U.data[0].operation.name

    gm = QuantumCircuit(n)
    gm.append(_box(grover_circuit, "  U  "), range(n))
    standard = QuantumCircuit(n)
    standard.h(range(n))
    for gamma, beta in zip(gammas, betas):
        gm.append(_box(qaoa.cost_layer(gamma, distances, k), f"Cost({gamma.name})"), range(n))
        gm.append(_box(qaoa.grover_mixer(beta, U), f"Mixer({beta.name})"), range(n))
        standard.append(_box(qaoa.cost_layer(gamma, distances, k), f"Cost({gamma.name})"), range(n))
        standard.rx(2 * beta, range(n))

    mixer = _relabel(qaoa.grover_mixer(betas[0], U),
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
        ("standard_overview", f"Standard QAOA, p = {p}, for comparison: H on every qubit, "
         "then cost layer and RX mixer", _draw(standard, fold=-1)),
    ]


# ---- probability chart --------------------------------------------------------

def probability_chart(rows, series, title):
    """Return a horizontal grouped bar chart of probabilities.

    rows: row labels, top to bottom. series: {name: [probability per row]}, at most
    two series, coloured in a fixed order. Only the last series gets value labels;
    the full numbers belong in a table next to the chart.
    """
    if len(series) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} series")
    count = len(series)
    slot = 0.36  # height of one bar, as a share of a row
    figure, ax = plt.subplots(figsize=(7.5, 0.75 + 0.62 * len(rows)))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s, (name, values) in enumerate(series.items()):
        # bars of one row sit next to each other with a small gap, top series first
        offset = (s - (count - 1) / 2) * (slot + 0.04)
        positions = [r + offset for r in range(len(rows))]
        ax.barh(positions, [100 * v for v in values], height=slot, color=SERIES[s], label=name,
                zorder=2)
        if s == count - 1:  # label the result, not every bar
            for y, v in zip(positions, values):
                text = "<0.1%" if v < 0.001 else f"{100 * v:.1f}%"  # never round a tiny value up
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
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=12)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(INK_SECONDARY)
    figure.tight_layout()
    return figure


def noise_chart(rows, metric, baseline, title, chosen=None):
    """Return a line chart of one number against the noise level p, one line per circuit.

    rows: the rows of noise.sweep (the FakeFez rows are left out: they have no p).
    metric: "p_optimal" or "p_valid". baseline: the random-guessing value, drawn as a
    dashed grey line. The x-axis is symmetric-log, so p = 0 fits next to 0.001 ... 1.
    chosen: optional (p, rows at that p), the level picked on the page: a vertical
    line, and a large ring on each circuit's value there.
    The exact values belong in a table next to the chart.
    """
    circuits = list(dict.fromkeys(row["circuit"] for row in rows))
    if len(circuits) > len(SERIES):
        raise ValueError(f"at most {len(SERIES)} circuits")
    figure, ax = plt.subplots(figsize=(7.5, 4.2))
    figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    levels = sorted({row["noise"] for row in rows if row["noise"] != "FakeFez"})
    ax.plot(levels, [100 * baseline] * len(levels), color=MUTED, linewidth=1.5,
            linestyle=(0, (4, 3)), label="Random guessing", zorder=2)
    for slot, name in enumerate(circuits):
        mine = sorted((row["noise"], row[metric]) for row in rows
                      if row["circuit"] == name and row["noise"] != "FakeFez")
        x, y = [p for p, _ in mine], [100 * v for _, v in mine]
        # No value labels: the lines start close together, and the numbers are in the table.
        ax.plot(x, y, color=SERIES[slot], linewidth=2, marker="o", markersize=5, label=name, zorder=3)
    if chosen is not None:
        p, picked = chosen
        ax.axvline(p, color=INK_SECONDARY, linewidth=1, linestyle=(0, (2, 2)), zorder=1)
        ax.annotate(f"your p = {p:g}", (p, 103), xytext=(4, 0), textcoords="offset points",
                    fontsize=9, color=INK_SECONDARY, va="center")
        for row in picked:
            slot = circuits.index(row["circuit"])
            ax.plot([p], [100 * row[metric]], marker="o", markersize=11, markerfacecolor="none",
                    markeredgecolor=SERIES[slot], markeredgewidth=2, zorder=4)
    # Fixed, so the axis does not jump when another p is picked: 0, then one step per
    # factor of 10 from 0.0001 (the smallest level on the page's dial) up to 1.
    ax.set_xscale("symlog", linthresh=0.0001)
    ax.set_xticks(levels, [f"{p:g}" for p in levels])
    ax.set_xlabel("Noise level p (error chance per gate)", fontsize=9, color=INK_SECONDARY)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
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
    names = ["Stage 1: Grover iteration", "Stage 2: QAOA improvement (best start)"]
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
