"""Offline multi-step prediction with a FROZEN lesson-04 checkpoint.

Recorded future actions are known conditions. Future states are labels only in
free rollout; the separate reset reference intentionally receives true states.
No simulator calls, policy feedback, retraining, or refitting of scalers.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

from step04_data import ROOT, normalize, decode_delta
from step04_train import make_model
from step03_baselines import predict_constant_velocity, predict_bicycle, errors, summarize


def rollout(initial, actions, predict):
    """This function has NO ground-truth future argument. No teacher forcing."""
    current = initial.copy()
    inputs, predictions = [], []
    for action in actions:
        inputs.append(current.copy())
        current = predict(current, action)
        if not np.isfinite(current).all():
            raise RuntimeError("Rollout diverged to nonfinite values; no window was silently dropped")
        predictions.append(current.copy())
    return np.stack(inputs), np.stack(predictions)


def reset_reference(truth_current, actions, predict):
    """Each forecast covers ONLY 0.2 seconds, even at a later endpoint."""
    inputs = truth_current.copy()
    predictions = np.stack([predict(state, action) for state, action in zip(inputs, actions)])
    if not np.isfinite(predictions).all():
        raise RuntimeError("Nonfinite single-step reference")
    return inputs, predictions


def motion_reset_rollout(initial, true_motion, actions, predict):
    """Privileged diagnostic: correct vx/vy/cos/sin, NEVER correct position.

    true_motion contains only four motion features at each input time; it
    deliberately has no future x/y columns. This is not deployable rollout.
    """
    if true_motion.shape != (len(actions), 4):
        raise ValueError("Expected one true motion vector per action")
    current = initial.copy()
    inputs, predictions = [], []
    for motion, action in zip(true_motion, actions):
        current[3:7] = motion
        inputs.append(current.copy())
        current = predict(current, action)
        if not np.isfinite(current).all():
            raise RuntimeError("Nonfinite motion-reset diagnostic")
        predictions.append(current.copy())
    return np.stack(inputs), np.stack(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/step02/practice"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/step04/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step05/practice"))
    parser.add_argument("--split", choices=["train", "validation"], default="validation")
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10, 15])
    parser.add_argument("--motion-reset-diagnostic", action="store_true",
                        help="Also correct MLP input motion using truth, while accumulating predicted position")
    args = parser.parse_args()
    resolve = lambda p: (p if p.is_absolute() else ROOT / p).resolve()
    folder, model_folder, output = map(resolve, [args.data, args.model, args.out])
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    horizons = sorted(set(args.horizons))
    if not horizons or horizons[0] < 1:
        parser.error("Horizons must be positive step counts")
    H = max(horizons)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    training_report = json.loads((model_folder / "metrics.json").read_text(encoding="utf-8"))
    data_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if data_hash != training_report["data_manifest_sha256"]:
        parser.error("Use the dataset matching the saved checkpoint for this lesson")
    if abs(manifest["dt"] - 0.2) > 1e-10:
        parser.error("The checkpoint was trained for 0.2-second steps")
    scalers = json.loads((model_folder / "scalers.json").read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    checkpoint = torch.load(model_folder / "model.pt", map_location="cpu", weights_only=True)
    model = make_model(checkpoint["hidden"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    def predict_mlp(current, action):
        # Crucial: these features come from CURRENT, which is the previous
        # prediction during rollout, not a fresh true-state lookup.
        x = np.concatenate([current[3:7], action])[None]
        scaled_delta = model(torch.from_numpy(normalize(x, scalers["x"]))).numpy()
        return decode_delta(scaled_delta, current[None], scalers["y"])[0]

    predictors = dict(mlp=predict_mlp,
                      constant_velocity=lambda s, a: predict_constant_velocity(s, manifest["dt"]),
                      bicycle=lambda s, a: predict_bicycle(s, a, manifest["config"]))
    rows, windows, skipped = [], [], []
    output.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for record in manifest["episodes"]:
            if record["split"] != args.split:
                continue
            path = (folder / record["file"]).resolve()
            if path.parent != folder:
                raise ValueError("Episode path escapes dataset")
            with np.load(path, allow_pickle=False) as data:
                truth = data["entity_states"][:, 0].copy()
                actions = data["actions"].copy()
                crashes = data["crashed"].copy()
                ending = data["terminated"] | data["truncated"] | data["collector_cutoff"]
                T = len(actions)
                if truth.shape != (T + 1, 7) or not np.allclose(np.diff(data["times"]), 0.2):
                    raise ValueError("Invalid state/time layout")
                if not ending[-1] or ending[:-1].any():
                    raise ValueError("Episode boundary invalid")
                if T < H:
                    skipped.append(dict(episode_id=record["episode_id"], steps=T, needed=H))
                    continue
                # SAME start windows for every horizon, mode and predictor.
                for start in range(T - H + 1):
                    sequence = actions[start:start + H]
                    windows.append(dict(episode_id=record["episode_id"], start=start))
                    for name, predict in predictors.items():
                        free_inputs, free_predictions = rollout(truth[start], sequence, predict)
                        reference_inputs, reference_predictions = reset_reference(
                            truth[start:start + H], sequence, predict)
                        modes = [
                            ("rollout", free_inputs, free_predictions),
                            ("reset_reference", reference_inputs, reference_predictions),
                        ]
                        if args.motion_reset_diagnostic and name == "mlp":
                            diagnostic_inputs, diagnostic_predictions = motion_reset_rollout(
                                truth[start], truth[start:start + H, 3:7], sequence, predict)
                            modes.append(("motion_reset", diagnostic_inputs, diagnostic_predictions))
                        for mode, inputs, predicted in modes:
                            for k in range(H):
                                target = truth[start + k + 1]
                                row = dict(
                                    episode_id=record["episode_id"], start=start, model=name, mode=mode,
                                    horizon_step=k + 1, horizon_seconds=(k + 1) * manifest["dt"],
                                    input_x=float(inputs[k, 1]), input_y=float(inputs[k, 2]),
                                    true_input_x=float(truth[start + k, 1]),
                                    true_input_y=float(truth[start + k, 2]),
                                    u_accel=float(sequence[k, 0]), u_steer=float(sequence[k, 1]),
                                    x_pred=float(predicted[k, 1]), y_pred=float(predicted[k, 2]),
                                    x_true=float(target[1]), y_true=float(target[2]),
                                    orientation_norm=float(np.linalg.norm(predicted[k, 5:7])),
                                    window_contains_collision=bool(crashes[start:start + k + 1].any()),
                                    **errors(predicted[k], target),
                                )
                                for j, feature in enumerate(["vx", "vy", "cos_h", "sin_h"], start=3):
                                    row[f"input_{feature}"] = float(inputs[k, j])
                                    row[f"true_input_{feature}"] = float(truth[start + k, j])
                                    row[f"pred_{feature}"] = float(predicted[k, j])
                                rows.append(row)
    if not rows:
        raise ValueError("No episode is long enough for the maximum horizon")
    metrics = []
    for name in predictors:
        modes = ["rollout", "reset_reference"]
        if args.motion_reset_diagnostic and name == "mlp":
            modes.append("motion_reset")
        for mode in modes:
            for h in horizons:
                selected = [r for r in rows if r["model"] == name and r["mode"] == mode
                            and r["horizon_step"] == h]
                # Event labels group errors only; predictors never receive them.
                result = dict(model=name, mode=mode, horizon_step=h, seconds=h * manifest["dt"],
                              windows=len(selected), all=summarize(selected),
                              noncollision=summarize([r for r in selected if not r["window_contains_collision"]]),
                              collision=summarize([r for r in selected if r["window_contains_collision"]]),
                              mean_orientation_norm_deviation=float(np.mean(
                                  [abs(r["orientation_norm"] - 1) for r in selected])))
                metrics.append(result)
                print(f"{name:17s} {mode:15s} H={h:2d} ({h * manifest['dt']:.1f}s) "
                      f"windows={len(selected):2d} position_MAE={result['all']['mean_position_error_m']:.6f}m")
    for filename, records in [("predictions.csv", rows),
                              ("example.csv", [r for r in rows if r["episode_id"] == windows[0]["episode_id"]
                                               and r["start"] == windows[0]["start"] and r["model"] == "mlp"])]:
        with (output / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    report = dict(
        split=args.split, horizon_steps=horizons, dt=manifest["dt"], window_count=len(windows),
        window_protocol="all starts with a full max-horizon future; same starts at every horizon",
        windows=windows, skipped_episodes=skipped,
        checkpoint_epoch=training_report["best_epoch"],
        checkpoint_sha256=hashlib.sha256((model_folder / "model.pt").read_bytes()).hexdigest(),
        data_manifest_sha256=data_hash,
        scaler_sha256=hashlib.sha256((model_folder / "scalers.json").read_bytes()).hexdigest(),
        motion_reset_diagnostic=args.motion_reset_diagnostic,
        metrics=metrics, test_payloads_loaded=False,
        notes=["No training, scaler fitting, or simulator calls.",
               "Recorded future actions are provided to every method; this is conditional prediction, not action selection.",
               "Rollout reads the true state only at its start; reset_reference uses truth at every step.",
               "Reset-reference endpoint errors are ONE-STEP errors at later times, not H-step predictions.",
               "No projection of MLP cos/sin to the unit circle; orientation drift is measured separately.",
               "Windows overlap and are correlated; window count is not independent episode count.",
               "Endpoint errors, not trajectory ADE. Small tutorial dataset, not a generalization benchmark.",
               "Future event labels are only used to group metrics after prediction."],
    )
    if args.motion_reset_diagnostic:
        report["notes"].extend([
            "motion_reset is a PRIVILEGED diagnostic: true input vx/vy/cos/sin at every step, predicted x/y accumulated.",
            "It changes information supplied to the SAME model; it is not an improved deployable model.",
            "Position increments now match true-input one-step increments because this MLP excludes absolute x/y.",
            "Error differences are protocol-specific interventions, not additive causal contributions or percentages.",
        ])
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Example trace:", output / "example.csv")


if __name__ == "__main__":
    main()
