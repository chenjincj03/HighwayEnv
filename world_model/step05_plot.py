"""Plot existing rollout endpoint errors, without simulation or training."""
from pathlib import Path
import argparse
import json
import os
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ["MPLCONFIGDIR"] = str(ROOT / "artifacts/matplotlib-config")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "artifacts/step05/practice")
    args = parser.parse_args()
    folder = args.folder.resolve()
    if not folder.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(8, 5.3))
    for model, label, color in [
        ("mlp", "MLP rollout", "#2563eb"),
        ("constant_velocity", "Constant-velocity rollout", "#d97706"),
        ("bicycle", "Known-kinematics rollout", "#15803d"),
    ]:
        rows = sorted([r for r in report["metrics"] if r["model"] == model and r["mode"] == "rollout"],
                      key=lambda r: r["seconds"])
        ax.plot([r["seconds"] for r in rows], [r["all"]["mean_position_error_m"] for r in rows],
                marker="o", label=label, color=color)
    rows = sorted([r for r in report["metrics"] if r["model"] == "mlp" and r["mode"] == "reset_reference"],
                  key=lambda r: r["seconds"])
    ax.plot([r["seconds"] for r in rows], [r["all"]["mean_position_error_m"] for r in rows],
            marker="x", linestyle="--", color="#2563eb", label="MLP: true-state reset reference")
    diagnostic = sorted([r for r in report["metrics"] if r["model"] == "mlp" and r["mode"] == "motion_reset"],
                        key=lambda r: r["seconds"])
    if diagnostic:
        ax.plot([r["seconds"] for r in diagnostic],
                [r["all"]["mean_position_error_m"] for r in diagnostic],
                marker="s", linestyle="-.", color="#9333ea", label="MLP: motion reset (privileged diagnostic)")
    ax.set(xlabel="Endpoint time from start (s)", ylabel="Mean endpoint position error (m)",
           title=f"{report['split'].title()}: same {report['window_count']} start windows, recorded actions")
    ax.grid(alpha=0.2)
    ax.legend()
    ax.set_xticks([h * report["dt"] for h in report["horizon_steps"]])
    fig.text(0.5, 0.015, "Dashed line: one-step errors at later endpoints, NOT multi-step forecasts.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    output = folder / "rollout_errors.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
