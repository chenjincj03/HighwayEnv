"""Lesson 09B: compare frozen predictors on identical validation conditions.

One-step errors use all 205 validation transitions. Free rollouts use the same
max-H=5 start windows for H=1,3,5: original episodes and new one-second probes
are reported separately. No simulator stepping, optimization or test loading.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch

from step03_baselines import errors, predict_bicycle, predict_constant_velocity, summarize
from step04_data import ROOT, fit_scaler, load_split
from step05_rollout import rollout
from step07_learned_mpc import FrozenMLP, sha

HORIZONS = [1, 3, 5]
DOMAINS = ["all", "original_validation", "new_validation"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def record_domain(record):
    source = record.get("source")
    if source == "original_lesson02":
        return "original_validation"
    if source == "new_empty_road_probe":
        return "new_validation"
    raise ValueError(f"Unknown episode source: {source}")


def validate_training(name, model_folder, data_folder, planned):
    """Check provenance, planned hyperparameters, and TRAIN-only saved scales."""
    report = read_json(model_folder / "metrics.json")
    if report["data_manifest_sha256"] != sha(data_folder / "manifest.json"):
        raise ValueError(f"{name}: model belongs to a different dataset")
    if (report["architecture"] != planned["architecture"] or report["optimizer"] != planned["optimizer"]
            or report["device"] != "cpu" or report["test_payloads_loaded"]):
        raise ValueError(f"{name}: model protocol mismatch")
    args = report["args"]
    if (args["epochs"] != planned["updates"] or args["lr"] != planned["lr"]
            or args["seed"] != planned["seeds"][0]):
        raise ValueError(f"{name}: training hyperparameters changed")
    train, _ = load_split(data_folder, "train")
    saved = read_json(model_folder / "scalers.json")
    # Recompute statistics ONLY as an integrity check; no saved scaler is changed.
    for field in ["x", "y"]:
        expected = fit_scaler(train[field])
        for key in expected:
            np.testing.assert_array_equal(saved[field][key], expected[key])
    if report["train_samples"] != len(train["x"]):
        raise ValueError("Training sample count mismatch")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/step09/data"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/step09/models"))
    parser.add_argument("--original", type=Path, default=Path("artifacts/step04/practice"))
    parser.add_argument("--base", type=Path, default=Path("artifacts/step02/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step09/prediction_comparison"))
    args = parser.parse_args()
    resolve = lambda p: (p if p.is_absolute() else ROOT / p).resolve()
    data, models, original, base, output = map(resolve, [args.data, args.models, args.original, args.base, args.out])
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    protocol = read_json(data / "protocol.json")
    if protocol["source_manifest_sha256"] != sha(base / "manifest.json"):
        raise ValueError("Base dataset differs from the coverage experiment")
    planned = protocol["planned_training"]
    reports = {arm: validate_training(arm, models / arm, data / arm, planned)
               for arm in ["narrow", "expanded"]}
    if reports["narrow"]["training_script_sha256"] != reports["expanded"]["training_script_sha256"]:
        raise ValueError("Two models used different training implementations")
    model_folders = dict(original=original, narrow=models / "narrow", expanded=models / "expanded")
    if read_json(original / "metrics.json")["data_manifest_sha256"] != sha(base / "manifest.json"):
        raise ValueError("Historical model belongs to another base dataset")
    val, manifest = load_split(data / "narrow", "validation")
    other_val, other_manifest = load_split(data / "expanded", "validation")
    for key in val:
        np.testing.assert_array_equal(val[key], other_val[key])
    if manifest["config"] != other_manifest["config"]:
        raise ValueError("Dynamics configurations differ")
    records = [r for r in manifest["episodes"] if r["split"] == "validation"]
    record_map = {r["episode_id"]: r for r in records}
    domains = np.array([record_domain(record_map[int(eid)]) for eid in val["episode_id"]])
    base_val, _ = load_split(base, "validation")
    for key in base_val:
        np.testing.assert_array_equal(val[key][domains == "original_validation"], base_val[key])
    # Hash only train/validation payloads, never the original test episode.
    inputs = [data / "protocol.json", base / "manifest.json"]
    for arm in ["narrow", "expanded"]:
        folder = data / arm
        inputs.append(folder / "manifest.json")
        for record in read_json(folder / "manifest.json")["episodes"]:
            if record["split"] not in ["train", "validation"]:
                raise ValueError("Unexpected split in coverage dataset")
            path = (folder / record["file"]).resolve()
            if path.parent != folder or sha(path) != record["sha256"]:
                raise ValueError("Dataset payload path/hash mismatch")
            inputs.append(path)
    for folder in model_folders.values():
        inputs.extend(folder / name for name in ["model.pt", "scalers.json", "metrics.json"])
    hashes_before = {str(p): sha(p) for p in inputs}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", dict(
        role="development validation comparison; no new training or closed-loop episodes",
        one_step="all common validation transitions; each predictor receives the same true CURRENT and action",
        rollout="free rollout: true state at start only; recorded future actions; same starts for every H/model",
        horizon_steps=HORIZONS, seconds_per_step=0.2,
        domain_groups=DOMAINS, metrics="physical-unit endpoint errors; means weight transitions/windows equally within group",
        input_hashes=hashes_before, comparison_script_sha256=sha(Path(__file__)),
        evaluator_hashes={name: sha(ROOT / "world_model" / name) for name in
                          ["step05_rollout.py", "step07_learned_mpc.py", "step03_baselines.py", "step04_data.py"]},
        checkpoint_epochs={name: read_json(folder / "metrics.json")["best_epoch"]
                           for name, folder in model_folders.items()}, test_payloads_loaded=False))
    torch.set_num_threads(1)
    frozen = {name: FrozenMLP(folder) for name, folder in model_folders.items()}
    config = manifest["config"]
    predictors = {name: (lambda s, a, model=model: model(s, a, config)) for name, model in frozen.items()}
    predictors.update(constant_velocity=lambda s, a: predict_constant_velocity(s, 0.2),
                      bicycle=lambda s, a: predict_bicycle(s, a, config))
    one_rows = []
    for name, predict in predictors.items():
        for i, (current, action, target) in enumerate(zip(val["current"], val["actions"], val["target"])):
            predicted = predict(current, action)
            if not np.isfinite(predicted).all():
                raise RuntimeError("Nonfinite one-step prediction; no sample dropped")
            row = dict(model=name, domain=str(domains[i]), episode_id=int(val["episode_id"][i]),
                       step=int(val["step"][i]), current_vx=float(current[3]), u_accel=float(action[0]),
                       u_steer=float(action[1]), x_pred=float(predicted[1]), y_pred=float(predicted[2]),
                       x_true=float(target[1]), y_true=float(target[2]),
                       orientation_norm_deviation=float(abs(np.linalg.norm(predicted[5:7]) - 1)),
                       **errors(predicted, target))
            one_rows.append(row)
    one_summary = []
    for name in predictors:
        for domain in DOMAINS + ["new_low_speed_strong_brake"]:
            selected = [r for r in one_rows if r["model"] == name and
                        (domain == "all" or r["domain"] == domain or
                         (domain == "new_low_speed_strong_brake" and r["domain"] == "new_validation"
                          and r["current_vx"] < 22 and r["u_accel"] <= -0.6))]
            one_summary.append(dict(model=name, domain=domain, **summarize(selected)))
    # Re-evaluating the same frozen model must match its training report's physical metrics.
    for arm in ["narrow", "expanded"]:
        found = next(r for r in one_summary if r["model"] == arm and r["domain"] == "all")
        for key, expected in reports[arm]["metrics"]["validation"]["mlp"]["all"].items():
            np.testing.assert_allclose(found[key], expected, rtol=1e-6, atol=1e-10)
    rollout_rows, windows, skipped = [], [], []
    H = max(HORIZONS)
    for record in records:
        path = data / "narrow" / record["file"]
        with np.load(path, allow_pickle=False) as d:
            truth, actions = d["entity_states"][:, 0].copy(), d["actions"].copy()
            ending = d["terminated"] | d["truncated"] | d["collector_cutoff"]
            if not ending[-1] or ending[:-1].any():
                raise ValueError("Invalid episode boundary")
        if len(actions) < H:
            skipped.append(dict(episode_id=record["episode_id"], transitions=len(actions), required=H))
            continue
        for start in range(len(actions) - H + 1):
            domain = record_domain(record)
            windows.append(dict(episode_id=record["episode_id"], start=start, domain=domain))
            for name, predict in predictors.items():
                step_inputs, predictions = rollout(truth[start], actions[start:start + H], predict)
                np.testing.assert_array_equal(step_inputs[1:], predictions[:-1])
                # At H=1, free rollout and the corresponding true-current one-step query agree.
                expected = next(r for r in one_rows if r["model"] == name and
                                r["episode_id"] == record["episode_id"] and r["step"] == start)
                np.testing.assert_allclose(predictions[0, 1:3], [expected["x_pred"], expected["y_pred"]], rtol=0, atol=1e-10)
                for k in range(H):
                    predicted = predictions[k]
                    rollout_rows.append(dict(
                        model=name, domain=domain, episode_id=record["episode_id"], start=start,
                        horizon_step=k + 1, seconds=(k + 1) * 0.2,
                        input_x=float(step_inputs[k, 1]), input_y=float(step_inputs[k, 2]),
                        input_vx=float(step_inputs[k, 3]), input_vy=float(step_inputs[k, 4]),
                        input_cos_h=float(step_inputs[k, 5]), input_sin_h=float(step_inputs[k, 6]),
                        u_accel=float(actions[start + k, 0]), u_steer=float(actions[start + k, 1]),
                        x_pred=float(predicted[1]), y_pred=float(predicted[2]),
                        x_true=float(truth[start + k + 1, 1]), y_true=float(truth[start + k + 1, 2]),
                        orientation_norm_deviation=float(abs(np.linalg.norm(predicted[5:7]) - 1)),
                        **errors(predicted, truth[start + k + 1])))
    rollout_summary = []
    for name in predictors:
        for domain in DOMAINS:
            for h in HORIZONS:
                selected = [r for r in rollout_rows if r["model"] == name and r["horizon_step"] == h
                            and (domain == "all" or r["domain"] == domain)]
                result = summarize(selected)
                result["windows"] = result.pop("transitions")
                rollout_summary.append(dict(model=name, domain=domain, horizon_step=h, seconds=h * 0.2, **result))
    if hashes_before != {str(p): sha(p) for p in inputs}:
        raise RuntimeError("Frozen input files changed")
    for filename, rows in [("one_step_predictions.csv", one_rows), ("one_step_summary.csv", one_summary),
                           ("rollout_predictions.csv", rollout_rows), ("rollout_summary.csv", rollout_summary)]:
        write_csv(output / filename, rows)
    write_json(output / "metrics.json", dict(
        one_step=one_summary, rollout=rollout_summary, windows=windows, skipped_episodes=skipped,
        common_validation_identical=True, saved_scalers_match_train_statistics=True,
        frozen_files_unchanged=True, test_payloads_loaded=False, closed_loop_episodes=0,
        notes=["Original frozen model used the old checkpoint-selection protocol; historical reference only.",
               "Narrow/expanded have equal train counts and shared validation, with their own TRAIN-fitted scales.",
               "Do not compare standardized losses across models: output scales imply different physical error weights.",
               "Validation selects checkpoints, so this is not an independent test or a safety claim.",
               "Original/new validation groups are kept separate; pooled metrics depend on their sample mix.",
               "Rollout H=1 uses max-H-compatible starts, not all one-step samples; do not equate their means.",
               "New probes cover 1 second only. This comparison does not validate the full 2-second MPC horizon.",
               "Original rollout windows overlap; window count is not independent episode count.",
               "Coverage changes jointly with speed/actions and train-fitted scaling; no factor-specific causal claim.",
               "Only one training seed and small development data. Prediction gains need separate closed-loop evaluation."]))
    print("ONE STEP: model domain n position_m velocity_mps heading_rad")
    for r in one_summary:
        if r["domain"] in ["original_validation", "new_validation"]:
            print(f"{r['model']:17s} {r['domain']:20s} {r['transitions']:3d} "
                  f"{r['mean_position_error_m']:.6f} {r['mean_velocity_error_mps']:.6f} {r['mean_heading_error_rad']:.6f}")
    print("\nFREE ROLLOUT H=5 (1 second): model domain windows endpoint_position_m")
    for r in rollout_summary:
        if r["domain"] in ["original_validation", "new_validation"] and r["horizon_step"] == 5:
            print(f"{r['model']:17s} {r['domain']:20s} {r['windows']:3d} {r['mean_position_error_m']:.6f}")
    print("\nChecks: common validation identical; scalers match TRAIN only; frozen files unchanged.")
    print("No test payloads; no closed-loop episodes. Saved to", output)


if __name__ == "__main__":
    main()
