"""Lesson 04 sample construction and train-only scaling (NumPy, no training)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT_NAMES = ["vx", "vy", "cos_h", "sin_h", "u_accel", "u_steer"]
TARGET_NAMES = ["dx", "dy", "dvx", "dvy", "dcos_h", "dsin_h"]


def load_split(folder, split):
    """Only open episode payloads belonging to the requested split."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["features"] != ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]:
        raise ValueError("Unexpected feature order")
    chunks = {k: [] for k in ["current", "actions", "target", "episode_id", "step", "crashed", "on_road"]}
    for record in manifest["episodes"]:
        if record["split"] != split:
            continue
        path = (folder / record["file"]).resolve()
        if path.parent != folder.resolve():
            raise ValueError("Episode path escapes dataset")
        with np.load(path, allow_pickle=False) as data:
            if str(data["split"]) != split or int(data["episode_id"]) != record["episode_id"]:
                raise ValueError("Episode metadata mismatch")
            states = data["entity_states"][:, 0].copy()
            T = len(data["actions"])
            if states.shape != (T + 1, 7) or not np.all(states[:, 0] == 1):
                raise ValueError("Expected a continuously present ego vehicle")
            if not np.allclose(np.diff(data["times"]), 0.2):
                raise ValueError("This model is fixed to a 0.2-second prediction horizon")
            chunks["current"].append(states[:-1])
            chunks["target"].append(states[1:])
            chunks["actions"].append(data["actions"].copy())
            chunks["episode_id"].append(np.full(T, record["episode_id"], dtype=np.int64))
            chunks["step"].append(np.arange(T))
            chunks["crashed"].append(data["crashed"].copy())
            chunks["on_road"].append(data["on_road"].copy())
    if not chunks["current"]:
        raise ValueError(f"No episodes in {split}")
    batch = {k: np.concatenate(v) for k, v in chunks.items()}
    # Do not use absolute x/y as inputs: learn local changes rather than copy
    # a particular world's coordinate offset. Presence is always 1 for ego.
    batch["x"] = np.concatenate([batch["current"][:, 3:7], batch["actions"]], axis=1)
    batch["y"] = batch["target"][:, 1:7] - batch["current"][:, 1:7]
    if not np.isfinite(batch["x"]).all() or not np.isfinite(batch["y"]).all():
        raise ValueError("Nonfinite model features/labels")
    return batch, manifest


def fit_scaler(training_values):
    mean = training_values.mean(axis=0)
    raw_std = training_values.std(axis=0)  # population std, ddof=0
    # Constant columns must not cause division by zero.
    std = np.where(raw_std < 1e-8, 1.0, raw_std)
    return dict(mean=mean.tolist(), std=std.tolist(), raw_std=raw_std.tolist())


def normalize(values, scaler):
    return ((values - np.array(scaler["mean"])) / np.array(scaler["std"])).astype(np.float32)


def decode_delta(scaled_delta, current, scaler):
    delta = scaled_delta * np.array(scaler["std"]) + np.array(scaler["mean"])
    predicted = current.copy()
    predicted[:, 1:7] += delta
    return predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "artifacts/step02/practice")
    args = parser.parse_args()
    train, _ = load_split(args.data.resolve(), "train")
    print("Training transitions:", len(train["x"]))
    print("Input names:", INPUT_NAMES)
    print("Target names:", TARGET_NAMES)
    print("X shape:", train["x"].shape, "Y shape:", train["y"].shape)
    print("\nFIRST training transition")
    print("current:", train["current"][0])
    print("action:", train["actions"][0])
    print("next:", train["target"][0])
    print("X =", train["x"][0])
    print("Y = next[1:7] - current[1:7] =", train["y"][0])
    print("\nTrain-only X mean:", fit_scaler(train["x"])["mean"])
    print("Train-only X std:", fit_scaler(train["x"])["std"])
    print("Standardized first X:", normalize(train["x"][:1], fit_scaler(train["x"]))[0])


if __name__ == "__main__":
    main()
