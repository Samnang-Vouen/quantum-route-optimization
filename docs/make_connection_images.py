"""Draw the whole-circuit picture and the probability charts used in
docs/grover_qaoa_connection.md.

Runs the real pipeline (Grover, then GM-QAOA with p = 2) for the docs' example, which
takes about 15 seconds, and draws the charts with src/quantum/figures.py. Run from the
project root:

    python docs/make_connection_images.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.quantum import figures, grover, qaoa  # noqa: E402

OUT = ROOT / "docs" / "images" / "connection"
K, P = 3, 2
CHOSEN = [data.START, "Siem Reap", "Battambang", "Kampot"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = data.distance_matrix().loc[CHOSEN, CHOSEN]
    _, grover_frames = grover.grover_valid_routes(K)
    result = qaoa.run_gm_qaoa(table, K, P)
    frames = grover_frames + result["frames"]

    lengths = qaoa.route_lengths(table, K)
    tour_km = [lengths[o] for o in grover.unique_tours(K)]
    order = sorted(range(len(tour_km)), key=lambda j: tour_km[j])
    labels = {j: f"{chr(65 + n)} · {tour_km[j]:,.0f} km" for n, j in enumerate(order)}

    _, _, figure = figures.whole_circuit(table, K, P)
    (OUT / "whole_circuit.png").write_bytes(figures.png(figure))

    chart = figures.stages_chart(frames, order, labels, "Probability of each tour, through both stages")
    (OUT / "stages.png").write_bytes(figures.png(chart))
    after_grover, after_qaoa = grover_frames[-1], frames[-1]
    rows = [labels[j] for j in order] + ["Invalid bitstrings"]

    def column(frame):
        return [frame["tour_prob"][j] for j in order] + [frame["invalid_prob"]]

    chart = figures.probability_chart(rows, {"After Grover": column(after_grover),
                                             "After GM-QAOA": column(after_qaoa)},
                                      "Probability of measuring each tour")
    (OUT / "before_after.png").write_bytes(figures.png(chart))

    print(f"{len(grover_frames)} Grover frames, {len(result['frames'])} QAOA frames, "
          f"{result['evaluations']} evaluations")
    for name, frame in (("after Grover", after_grover), ("after GM-QAOA", after_qaoa)):
        print(name, {labels[j]: round(frame["tour_prob"][j], 4) for j in order},
              "invalid", round(frame["invalid_prob"], 4))


if __name__ == "__main__":
    main()
