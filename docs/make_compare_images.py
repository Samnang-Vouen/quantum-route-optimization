"""Draw the charts used in docs/compare.md, from the real code.

Runs the classical solvers, Grover and GM-QAOA (p = 2) for the docs' example, and the
noise sweep for the FakeFez row, then draws the charts with src/quantum/figures.py
(the same ones the web app's Compare tab shows). Takes about 20 seconds. Run from the
project root:

    python docs/make_compare_images.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import classical, data, scaling  # noqa: E402
from src.quantum import figures, grover, noise, qaoa  # noqa: E402

OUT = ROOT / "docs" / "images" / "compare"
CHOSEN = ["Siem Reap", "Battambang", "Kampot"]
P = 2  # layers, as in the web app
SOLVERS = {"brute_force": "Brute force", "nearest_neighbour": "Nearest neighbour",
           "two_opt": "2-opt"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = [data.START, *CHOSEN]
    table, k = data.distance_matrix().loc[names, names], len(CHOSEN)
    lengths = qaoa.route_lengths(table, k)
    shortest = min(lengths.values())

    bars = []
    for name, title in SOLVERS.items():
        km = getattr(classical, name)(CHOSEN, data.distance_matrix(), record_frames=False)[
            "best_cost_km"]
        right = km <= shortest + qaoa.TIE_KM
        bars.append((title, 1.0 if right else 0.0, "classical",
                     "always" if right else "never: it always returns a longer route"))
        print(f"{title}: {km:.1f} km")

    tours = grover.unique_tours(k)
    best_tours = [j for j, t in enumerate(tours) if lengths[t] <= shortest + qaoa.TIE_KM]
    _, frames = grover.grover_valid_routes(k)
    bars.append(("Grover", sum(frames[-1]["tour_prob"][j] for j in best_tours), "quantum",
                 "per measurement: an equal share, it ignores distances"))
    gm = qaoa.run_gm_qaoa(table, k, P)
    bars.append(("Grover then QAOA", gm["frames"][-1]["p_optimal"], "quantum", "per measurement"))
    sweep = noise.sweep(table, k, P, gm["angles"])
    fez = sweep["circuits"]["GM-QAOA"]["devices"][noise.FEZ]["p_optimal"]
    bars.append(("… on FakeFez (IBM Heron)", fez, "noise", "random: noise erased the result"))
    random_level = 2 * len(best_tours) / 2 ** (k * k)
    for label, p, _, _ in bars[3:]:
        print(f"{label}: {p:.4f}")

    path = OUT / "chance_of_shortest.png"
    path.write_bytes(figures.png(figures.compare_chart(
        bars, random_level, "Chance of getting the shortest route")))
    print("saved", path.relative_to(ROOT))

    work = scaling.work(CHOSEN, data.distance_matrix())
    path = OUT / "scaling.png"
    path.write_bytes(figures.png(figures.scaling_chart(
        work, k, qaoa.MAX_K, "How the work grows with the number of provinces")))
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
