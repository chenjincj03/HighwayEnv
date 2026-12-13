"""Frozen-policy development evaluation across a predeclared 2x2 scene matrix.

Both prediction models use the same MPC budget, weights and scene setup. Results
are development evidence, not a held-out safety benchmark or causal diagnosis.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
import torch

from step07_learned_mpc import FrozenMLP, sha
from step06_mpc import ROOT, WEIGHTS, run_episode

SCENES = [
    dict(id="S0", gap=35.0, leader_speed=18.0, label="baseline"),
    dict(id="S1", gap=20.0, leader_speed=18.0, label="shorter_gap"),
    dict(id="S2", gap=35.0, leader_speed=12.0, label="slower_leader"),
    dict(id="S3", gap=20.0, leader_speed=12.0, label="shorter_gap_slower_leader"),
]


def summarize_log(folder, seed, duration):
    """Metrics from executed states, not predicted candidate scores."""
    with (folder / f"mpc_seed{seed}_steps.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    collision = any(r["crashed"] == "True" for r in rows)
    offroad = any(r["on_road"] == "False" for r in rows)
    reached_limit = rows[-1]["truncated"] == "True" and float(rows[-1]["t1"]) >= duration - 1e-8
    completed = reached_limit and not collision and not offroad
    outcome = ("collision+offroad" if collision and offroad else "collision" if collision
               else "offroad" if offroad else "completed" if completed else "incomplete")
    times = np.array([float(r["t1"]) for r in rows])
    y = np.array([float(r["y1"]) for r in rows])
    actions = np.array([[float(r["u_accel"]), float(r["u_steer"])] for r in rows])
    changes = np.diff(np.vstack([np.zeros(2), actions]), axis=0)
    with np.load(folder / f"mpc_seed{seed}_initial.npz", allow_pickle=False) as data:
        initial, others = data["ego"], data["others"]
        initial_distance = float(np.min(np.linalg.norm(others[:, 1:3] - initial[1:3], axis=1)))
    metrics = dict(
        outcome=outcome, completed=completed, collision=collision, offroad=offroad,
        duration_reached=reached_limit, collector_cutoff=rows[-1]["collector_cutoff"] == "True",
        transitions=len(rows), seconds=float(times[-1]),
        distance_m=float(rows[-1]["x1"]) - float(initial[1]),
        mean_speed_mps=float(np.mean([float(r["speed"]) for r in rows])),
        max_abs_lateral_m=float(np.max(np.abs(y))), lane_rmse_m=float(np.sqrt(np.mean(y ** 2))),
        min_center_distance_m=min(initial_distance, min(float(r["nearest_distance_m"]) for r in rows)),
        action_change_rms=float(np.sqrt(np.mean(np.sum(changes ** 2, axis=1)))),
        mean_one_step_position_error_m=float(np.mean([float(r["one_step_position_error_m"]) for r in rows])),
        planning_mean_ms=float(np.mean([float(r["planning_ms"]) for r in rows])),
        planning_p95_ms=float(np.percentile([float(r["planning_ms"]) for r in rows], 95)),
    )
    failure = None
    for i, r in enumerate(rows):
        if r["crashed"] == "True" or r["on_road"] == "False":
            failure = dict(first_event_step=int(r["step"]), first_event_time=float(r["t1"]),
                           collision=r["crashed"] == "True", offroad=r["on_road"] == "False",
                           context_steps=rows[max(0, i - 4):i + 1])
            break
    return metrics, failure


def aggregate(records):
    """Counts and equal-episode means; never pool frames from unequal runs."""
    if not records:
        raise ValueError("Empty evaluation group")
    return dict(
        runs=len(records), completed=sum(r["completed"] for r in records),
        collisions=sum(r["collision"] for r in records), offroad=sum(r["offroad"] for r in records),
        incomplete=sum(r["outcome"] == "incomplete" for r in records),
        mean_episode_speed_mps=float(np.mean([r["mean_speed_mps"] for r in records])),
        mean_episode_lane_rmse_m=float(np.mean([r["lane_rmse_m"] for r in records])),
        minimum_center_distance_m=min(r["min_center_distance_m"] for r in records),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/step04/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step08/practice"))
    parser.add_argument("--cases", nargs="+", choices=[s["id"] for s in SCENES], default=[s["id"] for s in SCENES])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--duration", type=float, default=8)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=64)
    args = parser.parse_args()
    if (args.duration <= 0 or args.max_steps < 1 or args.horizon < 1 or args.candidates < 8
            or any(s < 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.cases)) != len(args.cases)):
        parser.error("Invalid evaluation budget or repeated cases/seeds")
    resolve = lambda p: (p if p.is_absolute() else ROOT / p).resolve()
    model_folder, output = map(resolve, [args.model, args.out])
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    torch.set_num_threads(1)
    predictor = FrozenMLP(model_folder)
    hashes = {name: sha(model_folder / name) for name in ["model.pt", "scalers.json"]}
    scenes = [s for s in SCENES if s["id"] in args.cases]
    protocol = dict(
        evaluation_role="development matrix, not held-out test",
        full_scene_matrix=SCENES, selected_scenes=scenes, seeds=args.seeds,
        horizon=args.horizon, candidates=args.candidates, duration=args.duration,
        max_steps=args.max_steps, target_speed_mps=25, initial_ego_speed_mps=25,
        weights=WEIGHTS, checkpoint_epoch=predictor.report["best_epoch"], frozen_hashes=hashes,
        success_definition="Reached environment duration without any recorded ego collision or offroad event",
        prediction_models=["physics", "mlp"],
        implementation_hashes={name: sha(ROOT / "world_model" / name) for name in
                               ["step08_evaluate.py", "step07_learned_mpc.py", "step06_mpc.py", "step03_baselines.py"]},
    )
    output.mkdir(parents=True, exist_ok=False)
    protocol_path = output / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    records, failures = [], []
    for scene in scenes:
        case_folder = output / "cases" / scene["id"]
        case_folder.mkdir(parents=True)
        case_records = []
        config = SimpleNamespace(scenario="following", duration=args.duration, max_steps=args.max_steps,
                                 horizon=args.horizon, candidates=args.candidates, target_speed=25.0,
                                 gap=scene["gap"], leader_speed=scene["leader_speed"])
        for label, transition in [("physics", None), ("mlp", predictor)]:
            folder = case_folder / label
            folder.mkdir()
            for seed in args.seeds:
                run_episode("mpc", seed, config, folder, predict=transition)
                metrics, failure = summarize_log(folder, seed, args.duration)
                record = dict(case=scene["id"], gap=scene["gap"], leader_speed=scene["leader_speed"],
                              prediction_model=label, seed=seed, **metrics,
                              log=str((folder / f"mpc_seed{seed}_steps.csv").relative_to(output)))
                records.append(record)
                case_records.append(record)
                if failure is not None:
                    failures.append(dict(case=scene["id"], prediction_model=label, seed=seed,
                                         log=record["log"], **failure))
                print("EVAL:", json.dumps({k: record[k] for k in
                                           ["case", "prediction_model", "seed", "outcome", "seconds",
                                            "mean_speed_mps", "max_abs_lateral_m"]}), flush=True)
        # Check paired initial states, not merely matching seed labels.
        for seed in args.seeds:
            with np.load(case_folder / "physics" / f"mpc_seed{seed}_initial.npz") as a, \
                    np.load(case_folder / "mlp" / f"mpc_seed{seed}_initial.npz") as b:
                np.testing.assert_array_equal(a["ego"], b["ego"])
                np.testing.assert_array_equal(a["others"], b["others"])
        # Compatible with lesson-07's actual-execution plot reader.
        (case_folder / "metrics.json").write_text(json.dumps(
            dict(args=vars(config), episodes=case_records), indent=2), encoding="utf-8")
    after = {name: sha(model_folder / name) for name in hashes}
    if after != hashes:
        raise RuntimeError("Checkpoint/scaler changed during frozen evaluation")
    grouped = []
    for scene in scenes:
        for label in ["physics", "mlp"]:
            group = [r for r in records if r["case"] == scene["id"] and r["prediction_model"] == label]
            grouped.append(dict(case=scene["id"], prediction_model=label, **aggregate(group)))
    totals = {label: aggregate([r for r in records if r["prediction_model"] == label])
              for label in ["physics", "mlp"]}
    for filename, rows in [("episodes.csv", records), ("scenario_summary.csv", grouped)]:
        with (output / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (output / "failure_examples.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    report = dict(protocol_sha256=sha(protocol_path), frozen_files_unchanged=True, totals=totals,
                  cases=grouped, failure_example_count=len(failures), test_payloads_loaded=False,
                  notes=["A complete run is not a safety proof; fixed small scenes and one seed are insufficient.",
                         "Collision and offroad counts may overlap; do not sum them as exclusive failure counts.",
                         "All episode metrics are retained, including early failures. Means weight episodes equally.",
                         "Center distance is not clearance. Action-change RMS is dimensionless, not physical jerk.",
                         "Different action trajectories give different prediction-error query distributions.",
                         "Changing seeds mostly varies candidate sampling/world offset, not traffic behavior diversity.",
                         "A difficult scene may expose model, candidate budget, objective, or feasibility limits; failure logs alone do not isolate causes.",
                         "Any subsequent tuning makes these development scenes; a fresh held-out suite is needed for final evaluation."])
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TOTALS:", json.dumps(totals), flush=True)
    print("Saved to", output)


if __name__ == "__main__":
    main()
