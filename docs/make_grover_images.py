"""Draw the circuit images used in docs/grover.md, from the real code in src/quantum/grover.py.

The pictures come from src/quantum/figures.py, the same ones the web app shows.
Run from the project root after changing src/quantum/grover.py:

    python docs/make_grover_images.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.quantum import figures  # noqa: E402

OUT = ROOT / "docs" / "images" / "grover"
K = 3
FILES = {  # picture key -> file name used in docs/grover.md
    "overview": "grover_overview",
    "iteration": "grover_iteration",
    "oracle": "oracle_full",
    "oracle_block": "oracle_block_012",
    "diffuser": "diffuser",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for key, _, figure in figures.grover_circuits(K):
        path = OUT / f"{FILES[key]}.png"
        path.write_bytes(figures.png(figure))
        print("saved", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
