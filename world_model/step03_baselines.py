"""One-step ego prediction from saved data, in physical units, without training.

Prediction functions receive only current features, actions and known configuration.
Targets and collision outcomes are used AFTER prediction for evaluation only.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

from step02_check import validate_dataset

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]


def predict_constant_velocity(current, dt):
    """Freeze velocity components and heading; ignore the commanded action."""
    predicted = current.copy()
    predicted[1:3] += current[3:5] * dt
    return predicted


def predict_bicycle(current, action, config):
    """Reimplement this repo's nominal modified-bicycle integration in NumPy.

    Known simulator parameters: LENGTH=5m, MIN/MAX_SPEED=-40/+40m/s.
    No collision response, impact correction, or background-driver model.
    The output vx/vy follow Vehicle.velocity's speed*heading convention;
    position integration uses heading+beta, just as Vehicle.step does.
    """
    sf, pf = config["simulation_frequency"], config["policy_frequency"]
    h = 1.0 / sf
    n = int(sf // pf)
    acceleration = float(np.interp(np.clip(action[0], -1, 1), [-1, 1],
                                   config["action"]["acceleration_range"]))
    steering = float(np.interp(np.clip(action[1], -1, 1), [-1, 1],
                               config["action"]["steering_range"]))
    position = current[1:3].copy()
    heading = float(np.arctan2(current[6], current[5]))
    # Project onto heading to preserve signed speed (including reverse motion).
    speed = float(current[3] * np.cos(heading) + current[4] * np.sin(heading))
    beta = float(np.arctan(0.5 * np.tan(steering)))
    for _ in range(n):
        if speed > 40:
            acceleration = min(acceleration, 40 - speed)
        elif speed < -40:
            acceleration = max(acceleration, -40 - speed)
        # Use OLD speed and heading for position and heading increments.
        position += speed * np.array([np.cos(heading + beta), np.sin(heading + beta)]) * h
        heading += speed * np.sin(beta) / 2.5 * h
        speed += acceleration * h
    predicted = current.copy()
    predicted[1:3] = position
    predicted[5:7] = [np.cos(heading), np.sin(heading)]
    predicted[3:5] = speed * predicted[5:7]
    return predicted


def errors(prediction, target):
    heading_pred = np.arctan2(prediction[6], prediction[5])
    heading_true = np.arctan2(target[6], target[5])
    difference = heading_pred - heading_true
    return dict(
        position_error_m=float(np.linalg.norm(prediction[1:3] - target[1:3])),
        velocity_error_mps=float(np.linalg.norm(prediction[3:5] - target[3:5])),
        heading_error_rad=float(abs(np.arctan2(np.sin(difference), np.cos(difference)))),
    )


def summarize(rows):
    if not rows:
        return dict(transitions=0, mean_position_error_m=None, position_rmse_m=None,
                    mean_velocity_error_mps=None, mean_heading_error_rad=None)
    p = np.array([r["position_error_m"] for r in rows])
    return dict(transitions=len(rows), mean_position_error_m=float(p.mean()),
                position_rmse_m=float(np.sqrt(np.mean(p ** 2))),
                mean_velocity_error_mps=float(np.mean([r["velocity_error_mps"] for r in rows])),
                mean_heading_error_rad=float(np.mean([r["heading_error_rad"] for r in rows])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/step02/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step03/practice"))
    parser.add_argument("--splits", nargs="+", choices=["train", "validation", "test"],
                        default=["train", "validation"])
    args = parser.parse_args()
    folder = (args.data if args.data.is_absolute() else ROOT / args.data).resolve()
    output = (args.out if args.out.is_absolute() else ROOT / args.out).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    validate_dataset(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    config = manifest["config"]
    if manifest["features"] != FEATURES:
        parser.error("Unexpected feature layout")
    if config["simulation_frequency"] % config["policy_frequency"] != 0:
        parser.error("This lesson needs an integer number of integration steps")
    if (config["action"]["type"] != "ContinuousAction" or
            config["action"].get("dynamical", False) or config["action"].get("speed_range")):
        parser.error("Unsupported dynamics configuration")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for record in manifest["episodes"]:
        if record["split"] not in args.splits:
            continue
        with np.load(folder / record["file"], allow_pickle=False) as data:
            # Slot 0 is the ego vehicle throughout this episode.
            states = data["entity_states"][:, 0]
            for t, action in enumerate(data["actions"]):
                current = states[t]
                dt = float(data["times"][t + 1] - data["times"][t])
                predictions = {
                    "constant_velocity": predict_constant_velocity(current, dt),
                    "bicycle": predict_bicycle(current, action, config),
                }
                # Access targets/events only after both predictions are produced.
                target = states[t + 1]
                for name, prediction in predictions.items():
                    rows.append(dict(
                        episode_id=record["episode_id"], step=t, split=record["split"], model=name,
                        crashed=bool(data["crashed"][t]), on_road=bool(data["on_road"][t]),
                        x_now=float(current[1]), y_now=float(current[2]),
                        u_accel=float(action[0]), u_steer=float(action[1]),
                        x_true=float(target[1]), y_true=float(target[2]),
                        x_pred=float(prediction[1]), y_pred=float(prediction[2]),
                        **errors(prediction, target),
                    ))
    metrics = {}
    for split in dict.fromkeys(args.splits):
        metrics[split] = {}
        for model in ["constant_velocity", "bicycle"]:
            selected = [r for r in rows if r["split"] == split and r["model"] == model]
            metrics[split][model] = {
                "all": summarize(selected),
                "noncollision": summarize([r for r in selected if not r["crashed"]]),
                "collision": summarize([r for r in selected if r["crashed"]]),
            }
            print(split, model, json.dumps(metrics[split][model], ensure_ascii=False))
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        task="one-step ego kinematic prediction", horizon_seconds=manifest["dt"],
        data=str(folder), selected_splits=args.splits, features=FEATURES,
        known_parameters=dict(vehicle_length_m=5, min_speed_mps=-40, max_speed_mps=40),
        notes=["No fitting, normalization or future-state inputs.",
               "Bicycle equations intentionally match nominal simulator dynamics.",
               "Collision events are used for evaluation grouping only; both groups and all rows are reported.",
               "Near-zero nominal error verifies integration/alignment, not learned world-model ability.",
               "Small tutorial data; transition-weighted metrics, not a generalization benchmark."],
        metrics=metrics,
    )
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved to", output)


if __name__ == "__main__":
    main()
