"""Draw the charts used in docs/compare.md, from the real code.

Runs brute force (the classical reference) and GM-QAOA (p = 2) for the docs' example,
and GM-QAOA on FakeFez for its noisy bar, then draws the charts the web app's Compare
tab shows (src/quantum/figures.py and web/compare_view.py). Takes about 20 seconds.
Run from the project root:

    python docs/make_compare_images.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import classical, data, scaling  # noqa: E402
from src.quantum import figures, grover, noise, qaoa  # noqa: E402
from web import compare_view  # noqa: E402

OUT = ROOT / "docs" / "images" / "compare"
CHOSEN = ["Siem Reap", "Battambang", "Kampot"]
P = 2  # layers, as in the web app


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = [data.START, *CHOSEN]
    table, k = data.distance_matrix().loc[names, names], len(CHOSEN)
    lengths = qaoa.route_lengths(table, k)
    shortest = min(lengths.values())

    km = classical.brute_force(CHOSEN, data.distance_matrix(), record_frames=False)[
        "best_cost_km"]
    bars = [("Brute force", 1.0, "classical", "always (exact)")]
    print(f"Brute force: {km:.1f} km")

    tours = grover.unique_tours(k)
    best_tours = [j for j, t in enumerate(tours) if lengths[t] <= shortest + qaoa.TIE_KM]
    gm = qaoa.run_gm_qaoa(table, k, P)
    bars.append(("GM-QAOA", gm["frames"][-1]["p_optimal"], "quantum", "per measurement"))
    fez = noise.run_device(noise.context(table, k, P, gm["angles"]), noise.FEZ)
    bars.append(("… on FakeFez (IBM Heron)",
                 fez["circuits"]["GM-QAOA"]["devices"][noise.FEZ]["p_optimal"], "noise",
                 "random: noise erased the result"))
    random_level = 2 * len(best_tours) / 2 ** (k * k)
    for label, p, _, _ in bars[1:]:
        print(f"{label}: {p:.4f}")

    path = OUT / "chance_of_shortest.png"
    path.write_bytes(figures.png(figures.compare_chart(
        bars, random_level, "Chance of getting the shortest route")))
    print("saved", path.relative_to(ROOT))

    work = scaling.work(CHOSEN, data.distance_matrix())
    uses = 2 * P + 1  # GM-QAOA runs Grover's circuit 2p + 1 times per run
    work["gm_qaoa"] = {x: uses * v for x, v in work["grover"].items()}
    work["gm_qaoa_ideal"] = {x: uses * v for x, v in work["grover_ideal"].items()}
    path = OUT / "scaling.png"
    path.write_bytes(figures.png(compare_view.scaling_chart(
        work, k, qaoa.MAX_K, "How the work grows with the number of provinces")))
    print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
