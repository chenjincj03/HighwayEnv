"""Plot saved training history; does not train or evaluate models."""
from pathlib import Path
import argparse
import csv
import json
import os
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "artifacts" / "matplotlib-config")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "artifacts/step04/practice")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_relative_to(ROOT):
        parser.error("Plot output must stay inside this repository")
    with (folder / "history.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    epochs = [int(r["epoch"]) for r in rows]
    train = [float(r["train_loss"]) for r in rows]
    val = [float(r["validation_loss"]) for r in rows]
    selected = epochs.index(report["best_epoch"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, start, title in [(axes[0], 0, "All epochs"),
                              (axes[1], len(rows) // 2, "Later epochs (zoom)")]:
        ax.plot(epochs[start:], train[start:], label="Train", color="#2563eb")
        ax.plot(epochs[start:], val[start:], label="Validation", color="#ea580c")
        ax.axvline(epochs[selected], color="#475569", linestyle="--", linewidth=1)
        if selected >= start:
            ax.scatter([epochs[selected]], [val[selected]], color="#ea580c", zorder=5)
        ax.set(xlabel="Epoch", ylabel="MSE of standardized increments", title=title)
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(f"Lesson 04: checkpoint selected at epoch {epochs[selected]} (validation MSE)")
    output = folder / "learning_curve.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
