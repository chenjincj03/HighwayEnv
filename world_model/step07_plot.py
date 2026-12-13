"""Plot two model forecasts for ONE identical candidate, not observed futures."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "artifacts/matplotlib-config")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_closed_loop(folder, seed):
    """Actual executed states; unlike the paired audit, these are observations."""
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
    for label, color in [("physics", "#15803d"), ("mlp", "#2563eb")]:
        with (folder / label / f"mpc_seed{seed}_steps.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        with np.load(folder / label / f"mpc_seed{seed}_initial.npz", allow_pickle=False) as data:
            initial, others = data["ego"], data["others"]
            speed0 = float(np.linalg.norm(initial[3:5]))
            distance0 = float(np.min(np.linalg.norm(others[:, 1:3] - initial[1:3], axis=1))) if len(others) else None
        times = [0, *[float(r["t1"]) for r in rows]]
        axes[0].plot(times, [speed0, *[float(r["speed"]) for r in rows]], label=label, color=color)
        axes[1].plot(times, [float(initial[2]), *[float(r["y1"]) for r in rows]], label=label, color=color)
        if distance0 is not None:
            axes[2].plot(times, [distance0, *[float(r["nearest_distance_m"]) for r in rows]],
                         label=label, color=color)
        if rows[-1]["crashed"] == "True":
            endpoints = [float(rows[-1]["speed"]), float(rows[-1]["y1"]),
                         float(rows[-1]["nearest_distance_m"]) if distance0 is not None else None]
            for ax, value in zip(axes, endpoints):
                if value is not None:
                    ax.scatter(times[-1], value, color="#dc2626", marker="x", s=55,
                               zorder=5, label=f"{label}: collision")
    axes[0].set(ylabel="Executed speed (m/s)")
    axes[1].set(ylabel="Executed lateral position (m)")
    axes[1].axhline(0, color="#64748b", linestyle=":", linewidth=1)
    axes[2].set(ylabel="Nearest vehicle center distance (m)")
    for ax in axes:
        ax.set_xlabel("Execution time (s)")
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.suptitle(f"Executed closed loop: same initialization, different predictors (seed={seed})")
    output = folder / f"closed_loop_seed{seed}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "artifacts/step07/practice")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate", type=int)
    parser.add_argument("--closed-loop", action="store_true", help="Plot actual execution from stage=both")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    if args.closed_loop:
        plot_closed_loop(folder, args.seed)
        return
    with np.load(folder / "audit" / f"seed{args.seed}_paired_plans.npz", allow_pickle=False) as data:
        index = int(data["mlp_best"]) if args.candidate is None else args.candidate
        if not 0 <= index < len(data["actions"]):
            parser.error("Candidate index out of range")
        physics = data["physics_trajectories"][index].copy()
        learned = data["mlp_trajectories"][index].copy()
        origin = data["current"][1:3].copy()
    times = np.arange(len(physics)) * 0.2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    for ax, coordinate, label in [(axes[0], 1, "Longitudinal displacement (m)"),
                                   (axes[1], 2, "Lateral displacement (m)")]:
        ax.plot(times, physics[:, coordinate] - origin[coordinate - 1], label="Known kinematics", color="#15803d")
        ax.plot(times, learned[:, coordinate] - origin[coordinate - 1], label="Frozen MLP", color="#2563eb")
        ax.set(xlabel="Prediction horizon (s)", ylabel=label)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(f"Same initial state + same candidate {index}: two model forecasts (not future observations)")
    path = folder / "audit" / f"seed{args.seed}_plan{index}_predictions.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    main()
