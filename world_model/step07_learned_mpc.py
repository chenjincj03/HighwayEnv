"""Lesson 07: paired candidate audit, then optionally learned-model closed loop.

Frozen checkpoint; same candidates/cost at the audited snapshot. Physics scores
are a reference, NOT labels from counterfactual simulator executions.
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

from step04_data import ROOT, load_split, normalize, decode_delta
from step04_train import make_model
from step06_mpc import (WEIGHTS, make_environment, current_snapshot, make_candidates,
                        evaluate_candidates, run_episode)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrozenMLP:
    """Same inputs, scalers and unprojected outputs as lessons 04/05."""
    def __init__(self, folder):
        self.folder = folder
        self.scalers = json.loads((folder / "scalers.json").read_text(encoding="utf-8"))
        self.report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        self.model = make_model(checkpoint["hidden"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def __call__(self, current, action, config):
        if abs(1 / config["policy_frequency"] - 0.2) > 1e-10:
            raise ValueError("Checkpoint requires 0.2-second control steps")
        x = np.concatenate([current[3:7], action])[None]
        scaled_delta = self.model(torch.from_numpy(normalize(x, self.scalers["x"]))).numpy()
        return decode_delta(scaled_delta, current[None], self.scalers["y"])[0]


def audit_snapshot(seed, args, predictor, action_min, action_max, output):
    env, config = make_environment(seed, args.duration, args.gap, args.leader_speed,
                                   args.scenario == "following")
    try:
        current, others = current_snapshot(env.unwrapped)
        before = (env.unwrapped.time, env.unwrapped.steps)
        # Generate ONCE. Both models score precisely these same arrays.
        candidates = make_candidates(current, None, args.horizon, args.candidates,
                                     np.random.default_rng(seed + 2_000_000))
        physics = evaluate_candidates(current, others, np.zeros(2), candidates, config, args.target_speed)
        learned = evaluate_candidates(current, others, np.zeros(2), candidates, config, args.target_speed, predictor)
        if before != (env.unwrapped.time, env.unwrapped.steps):
            raise RuntimeError("Audit must not advance the simulator")
        i_physics, i_mlp = physics["index"], learned["index"]
        rows = []
        for i, sequence in enumerate(candidates):
            outside = np.any((sequence < action_min) | (sequence > action_max), axis=1)
            physics_path, mlp_path = physics["trajectories"][i], learned["trajectories"][i]
            rows.append(dict(
                candidate=i, selected_physics=i == i_physics, selected_mlp=i == i_mlp,
                first_u_accel=float(sequence[0, 0]), first_u_steer=float(sequence[0, 1]),
                physics_cost=float(physics["costs"][i]), mlp_cost=float(learned["costs"][i]),
                outside_train_action_steps=int(outside.sum()),
                endpoint_model_disagreement_m=float(np.linalg.norm(physics_path[-1, 1:3] - mlp_path[-1, 1:3])),
                mlp_endpoint_orientation_norm=float(np.linalg.norm(mlp_path[-1, 5:7])),
            ))
        with (output / f"seed{seed}_candidate_scores.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(output / f"seed{seed}_paired_plans.npz", actions=candidates,
                            current=current, others=others,
                            physics_trajectories=physics["trajectories"], mlp_trajectories=learned["trajectories"],
                            physics_costs=physics["costs"], mlp_costs=learned["costs"],
                            physics_best=i_physics, mlp_best=i_mlp,
                            train_action_min=action_min, train_action_max=action_max)
        summary = dict(
            seed=seed, physics_choice=rows[i_physics], mlp_choice=rows[i_mlp],
            same_selected_index=i_physics == i_mlp,
            same_first_action=bool(np.array_equal(candidates[i_physics, 0], candidates[i_mlp, 0])),
            physics_reference_cost_gap=float(physics["costs"][i_mlp] - physics["costs"][i_physics]),
        )
        print("PAIRED AUDIT:", json.dumps(summary, ensure_ascii=False), flush=True)
        return summary
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/step04/practice"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/step02/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step07/practice"))
    parser.add_argument("--stage", choices=["audit", "both"], default="audit")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--scenario", choices=["following", "empty"], default="following")
    parser.add_argument("--duration", type=float, default=8)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--target-speed", type=float, default=25)
    parser.add_argument("--gap", type=float, default=35)
    parser.add_argument("--leader-speed", type=float, default=18)
    args = parser.parse_args()
    resolve = lambda p: (p if p.is_absolute() else ROOT / p).resolve()
    model_folder, data_folder, output = map(resolve, [args.model, args.data, args.out])
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    if (args.horizon < 1 or args.candidates < 8 or args.max_steps < 1 or args.duration <= 0
            or args.gap <= 6 or args.target_speed < 0 or args.leader_speed < 0
            or any(s < 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds)):
        parser.error("Invalid task/budget settings")
    torch.set_num_threads(1)
    predictor = FrozenMLP(model_folder)
    if sha(data_folder / "manifest.json") != predictor.report["data_manifest_sha256"]:
        parser.error("Use the dataset corresponding to this checkpoint")
    # Read TRAIN only for range diagnostics. No refitting of saved normalization.
    train, _ = load_split(data_folder, "train")
    action_min, action_max = train["actions"].min(axis=0), train["actions"].max(axis=0)
    before_hash = {name: sha(model_folder / name) for name in ["model.pt", "scalers.json"]}
    output.mkdir(parents=True, exist_ok=False)
    audit_folder = output / "audit"
    audit_folder.mkdir()
    audits = [audit_snapshot(seed, args, predictor, action_min, action_max, audit_folder)
              for seed in args.seeds]
    episodes = []
    if args.stage == "both":
        for label, transition in [("physics", None), ("mlp", predictor)]:
            episode_folder = output / label
            episode_folder.mkdir()
            for seed in args.seeds:
                # Same setup, cost, budget, RNG seed; after actions diverge,
                # states and warm starts naturally diverge as well.
                summary, _ = run_episode("mpc", seed, args, episode_folder, predict=transition)
                summary["prediction_model"] = label
                episodes.append(summary)
                print("CLOSED LOOP:", json.dumps(summary, ensure_ascii=False), flush=True)
    after_hash = {name: sha(model_folder / name) for name in before_hash}
    if before_hash != after_hash:
        raise RuntimeError("Frozen checkpoint/scalers unexpectedly changed")
    report = dict(
        task="paired candidate model comparison and optional closed-loop learned MPC",
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        checkpoint_epoch=predictor.report["best_epoch"], frozen_file_hashes=before_hash,
        files_unchanged=True, train_action_min=action_min.tolist(), train_action_max=action_max.tolist(),
        weights=WEIGHTS, audits=audits, episodes=episodes, test_payloads_loaded=False,
        implementation_hashes={name: sha(ROOT / "world_model" / name) for name in
                               ["step07_learned_mpc.py", "step06_mpc.py", "step03_baselines.py"]},
        limitations=["Controlled straight-road tutorial scene, not a driving benchmark.",
                     "Audit holds current state, candidates, weights and surrounding-vehicle prediction fixed.",
                     "Physics-reference cost is not a true counterfactual simulator outcome or perfect safety oracle.",
                     "Closed-loop states and warm starts can diverge; candidate sets are only paired at the audited initial state.",
                     "Action min/max flags indicate range extrapolation, not a formal OOD or failure detector.",
                     "MLP has no surrounding-vehicle inputs; no unit-circle projection, clipping of predicted states or safety fallback added.",
                     "Differences may involve extrapolation, multi-step error, or inconsistent predicted features; audit alone does not prove a cause.",
                     "No retraining or normalization fitting. No real future state resets in planning.",
                     "Finite penalties/candidate search and one small scene do not establish safety or generalization."],
    )
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved to", output)


if __name__ == "__main__":
    main()
