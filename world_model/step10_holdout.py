"""Predeclare new constant-leader conditions, then evaluate frozen predictors.

prepare writes a sealed protocol WITHOUT stepping an environment. run refuses
changed models/code or an already started output. inspect never simulates.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.dont_write_bytecode = True
import numpy as np
import torch
from step06_mpc import ROOT, WEIGHTS, run_episode
from step07_learned_mpc import FrozenMLP, sha
from step08_evaluate import aggregate, summarize_log
from highway_env.road.lane import AbstractLane

MODELS = dict(original="artifacts/step04/practice", narrow="artifacts/step09/models/narrow",
              expanded="artifacts/step09/models/expanded")
SCENES = [dict(id=f"H{i}", gap=gap, leader_speed=speed)
          for i, (gap, speed) in enumerate((g, v) for g in [25.0, 30.0, 40.0] for v in [14.0, 16.0])]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def center_diagnostic(rows, initial_y, half_width):
    ys = np.array([initial_y, *[float(r["y1"]) for r in rows]])
    return dict(center_left_target_lane=bool(np.any(np.abs(ys) > half_width)),
                center_outside_sample_fraction=float(np.mean(np.abs(ys[1:]) > half_width)))


def prepare(folder):
    models = {name: dict(folder=relative, hashes={f: sha(ROOT / relative / f)
              for f in ["model.pt", "scalers.json", "metrics.json"]}) for name, relative in MODELS.items()}
    code = [ROOT / "world_model" / name for name in
            ["step10_holdout.py", "step03_baselines.py", "step04_data.py", "step04_train.py",
             "step06_mpc.py", "step07_learned_mpc.py", "step08_evaluate.py"]]
    code += sorted((ROOT / "highway_env").rglob("*.py"))
    protocol = dict(
        role="predeclared new-parameter holdout for the already frozen configurations",
        scenes=SCENES, planning_seeds=[101, 102], prediction_models=["physics", *MODELS],
        models=models, duration=8.0, max_steps=40, horizon=10, candidates=64, target_speed=25.0,
        initial_ego_speed=25.0, weights=WEIGHTS, lane_half_width_m=AbstractLane.DEFAULT_WIDTH / 2,
        primary="completed: duration reached without recorded ego collision or offroad",
        secondary="completed_center_within_target_lane: completed AND ego center |y|<=2m at all sampled initial/end states",
        expected_trials=48, unique_parameter_conditions=6, training_seed_count=1,
        code_hashes={str(p.relative_to(ROOT)): sha(p) for p in code},
        versions=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__),
        limitations=["Designed using development experience, but outcomes not inspected before this protocol.",
                     "Local gap/speed parameter transfer within the same constant-leader environment, not broad driving generalization.",
                     "Planning seeds change candidate sampling/world offset; not independent training runs or new traffic behaviors.",
                     "Secondary lane diagnostic uses sampled centers only: no body footprint or continuous-time guarantee.",
                     "Six conditions, two seeds; no population safety-rate estimate or significance claim.",
                     "All methods/conditions retained; no tuning on these results. Later use for tuning makes them development data."])
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "protocol.json", protocol)
    (folder / "protocol.sha256").write_text(sha(folder / "protocol.json") + "\n", encoding="utf-8")
    print("Prepared ONLY; no environment stepped.")
    print("6 conditions x 2 planning seeds x 4 predictors = 48 trials")
    print("Protocol SHA-256:", sha(folder / "protocol.json"))


def run(folder):
    protocol_path = folder / "protocol.json"
    seal = (folder / "protocol.sha256").read_text().strip()
    if sha(protocol_path) != seal:
        raise ValueError("Protocol changed after preparation")
    p = read_json(protocol_path)
    for relative, expected in p["code_hashes"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Frozen code changed: {relative}")
    for model in p["models"].values():
        for filename, expected in model["hashes"].items():
            if sha(ROOT / model["folder"] / filename) != expected:
                raise ValueError("Frozen model/scaler/report changed")
    if p["weights"] != WEIGHTS or p["versions"] != dict(python=sys.version, numpy=np.__version__, torch=torch.__version__):
        raise ValueError("Runtime/weights differ from preparation")
    # Refuse repeat/partial restart; don't silently select completed trials.
    with (folder / "RUN_STARTED.json").open("x", encoding="utf-8") as f:
        json.dump(dict(protocol_sha256=seal), f)
    torch.set_num_threads(1)
    predictors = {"physics": None, **{name: FrozenMLP(ROOT / item["folder"]) for name, item in p["models"].items()}}
    records, failures = [], []
    with (folder / "progress.jsonl").open("x", encoding="utf-8") as progress:
        for scene in p["scenes"]:
            args = SimpleNamespace(scenario="following", duration=p["duration"], max_steps=p["max_steps"],
                                   horizon=p["horizon"], candidates=p["candidates"], target_speed=p["target_speed"],
                                   gap=scene["gap"], leader_speed=scene["leader_speed"])
            for seed in p["planning_seeds"]:
                reference = None
                for name, predictor in predictors.items():
                    trial = folder / "cases" / scene["id"] / name
                    trial.mkdir(parents=True, exist_ok=True)
                    with (trial / f"seed{seed}_console.txt").open("w", encoding="utf-8") as output:
                        with contextlib.redirect_stdout(output):
                            run_episode("mpc", seed, args, trial, predict=predictor)
                    metrics, failure = summarize_log(trial, seed, p["duration"])
                    with np.load(trial / f"mpc_seed{seed}_initial.npz", allow_pickle=False) as initial, \
                            np.load(trial / f"mpc_seed{seed}_first_plans.npz", allow_pickle=False) as first:
                        current = [initial["ego"].copy(), initial["others"].copy(), first["actions"].copy()]
                    if reference is None:
                        reference = current
                    else:
                        for a, b in zip(reference, current):
                            np.testing.assert_array_equal(a, b)
                    rows = read_csv(trial / f"mpc_seed{seed}_steps.csv")
                    diagnostic = center_diagnostic(rows, current[0][2], p["lane_half_width_m"])
                    record = dict(case=scene["id"], gap=scene["gap"], leader_speed=scene["leader_speed"],
                                  seed=seed, variant=name, **metrics, **diagnostic,
                                  completed_center_within_target_lane=metrics["completed"] and not diagnostic["center_left_target_lane"],
                                  source_log=str((trial / f"mpc_seed{seed}_steps.csv").relative_to(folder)))
                    records.append(record)
                    if failure:
                        failures.append(dict(case=scene["id"], seed=seed, variant=name, **failure))
                    progress.write(json.dumps(record) + "\n")
                    progress.flush()
                    print(f"{len(records):2d}/48 {scene['id']} seed={seed} {name:8s} "
                          f"{record['outcome']:10s} center_left={record['center_left_target_lane']}", flush=True)
    if len(records) != p["expected_trials"]:
        raise RuntimeError("Missing trials")
    for relative, expected in p["code_hashes"].items():
        assert sha(ROOT / relative) == expected
    for model in p["models"].values():
        for filename, expected in model["hashes"].items():
            assert sha(ROOT / model["folder"] / filename) == expected
    assert sha(protocol_path) == seal
    totals = {}
    for name in predictors:
        group = [r for r in records if r["variant"] == name]
        totals[name] = dict(**aggregate(group), center_left_runs=sum(r["center_left_target_lane"] for r in group),
                            completed_center_within_target_lane=sum(r["completed_center_within_target_lane"] for r in group))
    paired = []
    for scene in p["scenes"]:
        for seed in p["planning_seeds"]:
            a = next(r for r in records if r["case"] == scene["id"] and r["seed"] == seed and r["variant"] == "narrow")
            b = next(r for r in records if r["case"] == scene["id"] and r["seed"] == seed and r["variant"] == "expanded")
            paired.append(dict(case=scene["id"], seed=seed, narrow_completed=a["completed"], expanded_completed=b["completed"],
                               completion_difference=int(b["completed"]) - int(a["completed"])))
    with (folder / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(folder / "failure_examples.json", failures)
    write_json(folder / "metrics.json", dict(protocol_sha256=seal, totals=totals, paired_narrow_expanded=paired,
               trials=48, unique_parameter_conditions=6, planning_seeds=2, training_seeds=1,
               frozen_files_unchanged=True, matched_initial_states_and_first_candidates=True,
               test_payloads_loaded=False, evaluation_scope=p["role"]))
    inspect(folder)


def inspect(folder):
    r = read_json(folder / "metrics.json")
    if sha(folder / "protocol.json") != r["protocol_sha256"]:
        raise ValueError("Result/protocol mismatch")
    print("variant completed collision offroad center_left completed_center_within_lane")
    for name, m in r["totals"].items():
        print(f"{name:8s} {m['completed']:2d}/{m['runs']} {m['collisions']:9d} {m['offroad']:7d} "
              f"{m['center_left_runs']:11d} {m['completed_center_within_target_lane']:2d}/{m['runs']}")
    d = [x["completion_difference"] for x in r["paired_narrow_expanded"]]
    print("Expanded vs narrow paired completion: wins/ties/losses", d.count(1), d.count(0), d.count(-1))
    print("6 parameter conditions, 2 planning seeds, ONE training seed; not 12 independent traffic scenarios.")
    print("Saved to", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "run", "inspect"], default="prepare")
    parser.add_argument("--out", type=Path, default=Path("artifacts/step10/holdout"))
    args = parser.parse_args()
    folder = (args.out if args.out.is_absolute() else ROOT / args.out).resolve()
    if not folder.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    dict(prepare=prepare, run=run, inspect=inspect)[args.stage](folder)
