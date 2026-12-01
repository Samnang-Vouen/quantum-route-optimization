"""Draw the noise charts used in docs/noise.md, from the real code in src/quantum/noise.py.

Runs Grover and GM-QAOA (p = 2) for the docs' examples, then every
circuit on every device (noise.sweep), and draws the charts with src/quantum/figures.py.
Takes about 30 seconds. Run from the project root:

    python docs/make_noise_images.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402
from src.quantum import figures, noise, qaoa  # noqa: E402

OUT = ROOT / "docs" / "images" / "noise"
P = 2  # layers, as in the web app
EXAMPLES = {  # file prefix -> provinces after the start
    "k2": ["Siem Reap", "Battambang"],
    "k3": ["Siem Reap", "Battambang", "Kampot"],
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for prefix, chosen in EXAMPLES.items():
        names = [data.START, *chosen]
        table, k = data.distance_matrix().loc[names, names], len(chosen)
        gm = qaoa.run_gm_qaoa(table, k, P)
        sweep = noise.sweep(table, k, P, gm["angles"])
        levels, circuits, base = sweep["levels"], sweep["circuits"], sweep["baseline"]
        for key, title in (("p_optimal", "Chance of measuring the shortest tour"),
                           ("p_valid", "Chance of measuring a valid route")):
            series = {name: [c["devices"][noise.IDEAL][key], *[c["devices"][p][key] for p in levels]]
                      for name, c in circuits.items()}
            fez = (sweep["fez_error"], {name: c["devices"][noise.FEZ][key]
                                        for name, c in circuits.items()})
            chart = figures.noise_chart(levels, series, base[key], f"{title} ({k} provinces)", fez)
            path = OUT / f"{prefix}_{key}.png"
            path.write_bytes(figures.png(chart))
            print("saved", path.relative_to(ROOT))
        print(f"{prefix}: random {base}, FakeFez median cz error {sweep['fez_error']:.4f}")
        for name, c in circuits.items():
            cost = c["cost"]
            print(f"  {name}: {c['method']}, {cost['qubits']} qubits, {cost['two_qubit']:,} two-qubit, "
                  f"{cost['one_qubit']:,} one-qubit, depth {cost['depth']:,}")
            for device in (noise.IDEAL, *levels, noise.FEZ):
                v = c["devices"][device]
                print(f"    {noise.device_label(device):24s} valid {v['p_valid']:7.2%}  "
                      f"shortest {v['p_optimal']:7.2%}  f={v.get('survival')}")


if __name__ == "__main__":
    main()
