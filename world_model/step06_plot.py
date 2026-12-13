"""Plot saved closed-loop speed and distance; no simulation or planning."""
from pathlib import Path
import argparse
import csv
import os
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "artifacts/matplotlib-config")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "artifacts/step06/practice")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    for controller, color in [("coast", "#64748b"), ("mpc", "#2563eb")]:
        path = folder / f"{controller}_seed{args.seed}_steps.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with np.load(folder / f"{controller}_seed{args.seed}_initial.npz", allow_pickle=False) as data:
            ego, others = data["ego"], data["others"]
            initial_speed = float(np.linalg.norm(ego[3:5]))
            distance0 = float(np.min(np.linalg.norm(others[:, 1:3] - ego[1:3], axis=1))) if len(others) else None
        times = [0, *[float(r["t1"]) for r in rows]]
        axes[0].plot(times, [initial_speed, *[float(r["speed"]) for r in rows]], label=controller, color=color)
        if distance0 is not None:
            distances = [distance0, *[float(r["nearest_distance_m"]) for r in rows]]
            axes[1].plot(times, distances, label=controller, color=color)
            if rows[-1]["crashed"] == "True":
                axes[1].scatter(times[-1], distances[-1], color="#dc2626", marker="x", s=65,
                                label=f"{controller}: collision")
    axes[0].set(xlabel="Time (s)", ylabel="Ego speed (m/s)", title="Executed speed")
    axes[1].set(xlabel="Time (s)", ylabel="Nearest vehicle center distance (m)", title="Executed separation")
    for ax in axes:
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.suptitle(f"Lesson 06: controlled tutorial scenario, seed={args.seed}")
    path = folder / f"closed_loop_seed{args.seed}.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
