"""Draw the circuit images used in docs/qaoa.md, from the real code in src/quantum/qaoa.py.

The pictures come from src/quantum/figures.py, the same ones the web app shows.
Run from the project root after changing src/quantum/qaoa.py or src/quantum/grover.py:

    python docs/make_qaoa_images.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.quantum import figures  # noqa: E402

OUT = ROOT / "docs" / "images" / "qaoa"
K = 3
P = 2  # layers, as in the web app
CHOSEN = [data.START, "Siem Reap", "Battambang", "Kampot"]
FILES = {  # picture key -> file name used in docs/qaoa.md
    "overview": "gm_qaoa_overview",
    "mixer": "grover_mixer",
    "cost_single": "cost_layer_single",
    "cost_distance": "cost_layer_distance",
    "cost_penalty": "cost_layer_penalty",
    "standard_overview": "standard_qaoa_overview",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table = data.distance_matrix().loc[CHOSEN, CHOSEN]
    for key, _, figure in figures.qaoa_circuits(table, K, P):
        path = OUT / f"{FILES[key]}.png"
        path.write_bytes(figures.png(figure))
        print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
