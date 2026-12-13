"""Collect small, episode-separated datasets with persistent entity identities.

This lesson uses privileged simulator kinematics, not learned perception.
The scripted behavior is for data exploration, not an expert driving policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import highway_env
import numpy as np

from step02_check import validate_dataset

FEATURES = ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]
PROFILES = ["coast", "accelerate", "brake", "turn_right", "turn_left", "block_random"]


def snapshot(raw, observation, vehicles):
    """Keep reset-time object references in fixed slots, independent of row sorting.

    IDs 0..N-1 are local to an episode. Vehicle 0 is always the ego vehicle.
    This fixed-population collector rejects spawned/despawned entities explicitly.
    """
    if {id(v) for v in raw.road.vehicles} != {id(v) for v in vehicles}:
        raise RuntimeError("Vehicle population changed; this lesson needs fixed population")
    states = np.array([[v.to_dict()[f] for f in FEATURES] for v in vehicles], dtype=np.float64)
    # Use the SAME selection API as KinematicObservation.observe, rather than
    # assuming the nth observed row belongs to the nth simulation vehicle.
    nearby = raw.road.close_objects_to(
        raw.vehicle, raw.PERCEPTION_DISTANCE,
        count=raw.observation_type.vehicles_count - 1,
        see_behind=True, sort=True, vehicles_only=True,
    )
    by_object = {id(v): i for i, v in enumerate(vehicles)}
    observed_ids = np.full(len(observation), -1, dtype=np.int64)
    for row, vehicle in enumerate([raw.vehicle, *nearby]):
        observed_ids[row] = by_object[id(vehicle)]
    # Each call returns new arrays. Old samples cannot change on the next step.
    return states, observation.copy(), observed_ids


def behavior(profile, step, rng, held_action):
    fixed = {"coast": [0, 0], "accelerate": [0.3, 0], "brake": [-0.3, 0],
             "turn_right": [0, 0.1], "turn_left": [0, -0.1]}
    if profile in fixed:
        return np.array(fixed[profile], dtype=np.float32)
    # Hold random controls for 3 decision steps; avoid independent jitter each step.
    if step % 3 == 0:
        held_action[:] = [rng.uniform(-0.5, 0.5), rng.uniform(-0.1, 0.1)]
    return held_action.copy()


def collect_episode(config, episode_id, seed, split, max_steps, output, profile):
    env = gym.make("highway-v0", config=config)
    rng = np.random.default_rng(seed + 1_000_000)
    try:
        observation, _ = env.reset(seed=seed)
        raw = env.unwrapped
        vehicles = [raw.vehicle, *[v for v in raw.road.vehicles if v is not raw.vehicle]]
        states, observations, ids = [], [], []
        actions, controls, applied, rewards = [], [], [], []
        terminateds, truncateds, cutoffs, crashes, on_roads = [], [], [], [], []
        times = [float(raw.time)]
        s, o, identity = snapshot(raw, observation, vehicles)
        states.append(s)
        observations.append(o)
        ids.append(identity)
        held = np.zeros(2, dtype=np.float32)
        for step in range(max_steps):
            action = behavior(profile, step, rng, held)
            physical = raw.action_type.get_action(action)
            # A fresh action array also avoids sharing info['action'] across steps.
            next_observation, reward, terminated, truncated, _ = env.step(action.copy())
            cutoff = step + 1 == max_steps and not (terminated or truncated)
            s, o, identity = snapshot(raw, next_observation, vehicles)
            states.append(s)
            observations.append(o)
            ids.append(identity)
            times.append(float(raw.time))
            actions.append(action.copy())
            controls.append([physical["acceleration"], physical["steering"]])
            applied.append([raw.vehicle.action["acceleration"], raw.vehicle.action["steering"]])
            rewards.append(float(reward))
            terminateds.append(bool(terminated))
            truncateds.append(bool(truncated))
            cutoffs.append(bool(cutoff))
            crashes.append(bool(raw.vehicle.crashed))
            on_roads.append(bool(raw.vehicle.on_road))
            # Save the final transition BEFORE ending the episode.
            if terminated or truncated or cutoff:
                break
        filename = f"episode_{episode_id:03d}.npz"
        np.savez_compressed(
            output / filename,
            episode_id=np.int64(episode_id), seed=np.int64(seed), split=np.array(split),
            entity_ids=np.arange(len(vehicles), dtype=np.int64),
            entity_states=np.stack(states), observations=np.stack(observations),
            observed_entity_ids=np.stack(ids), times=np.array(times),
            actions=np.stack(actions), requested_controls=np.array(controls),
            applied_controls_last_substep=np.array(applied), rewards=np.array(rewards),
            terminated=np.array(terminateds), truncated=np.array(truncateds),
            collector_cutoff=np.array(cutoffs), crashed=np.array(crashes), on_road=np.array(on_roads),
        )
        reason = "+".join(name for name, flag in [
            ("terminated", terminateds[-1]), ("truncated", truncateds[-1]),
            ("collector_cutoff", cutoffs[-1])] if flag)
        result = dict(file=filename, episode_id=episode_id, seed=seed, split=split,
                      profile=profile, transitions=len(actions), seconds=times[-1], end_reason=reason)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        return result, raw.config
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/step02/practice"))
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--vehicles", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--profile", choices=PROFILES, default="block_random")
    args = parser.parse_args()
    output = (args.out if args.out.is_absolute() else ROOT / args.out).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    if args.episodes < 3 or args.max_steps < 1 or args.vehicles < 0 or args.seed < 0:
        parser.error("Need >=3 episodes, >=1 steps, >=0 vehicles and >=0 seed")
    output.mkdir(parents=True, exist_ok=False)
    config = dict(
        lanes_count=2, initial_lane_id=0, vehicles_count=args.vehicles,
        duration=5, offroad_terminal=True, simulation_frequency=15, policy_frequency=5,
        action=dict(type="ContinuousAction", acceleration_range=[-3, 3], steering_range=[-0.2, 0.2]),
        observation=dict(type="Kinematics", vehicles_count=5, features=FEATURES,
                         absolute=True, normalize=False, clip=False, see_behind=True,
                         order="sorted", include_obstacles=False),
    )
    # For the six-episode tutorial: 4 train, 1 validation, 1 test.
    # Split whole episodes, never randomly split neighboring frames.
    n_train = max(1, int(args.episodes * 0.7))
    n_validation = max(1, int(args.episodes * 0.15))
    if n_train + n_validation >= args.episodes:
        n_train = args.episodes - n_validation - 1
    records = []
    for i in range(args.episodes):
        split = "train" if i < n_train else "validation" if i < n_train + n_validation else "test"
        record, resolved_config = collect_episode(
            config, i, args.seed + i, split, args.max_steps, output, args.profile)
        records.append(record)
    revision = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
    manifest = dict(
        schema_version=1, features=FEATURES, dt=0.2, episodes=records, config=resolved_config,
        source=str(Path(highway_env.__file__).resolve()), source_commit=revision.stdout.strip(),
        source_commit_error=revision.stderr.strip() if revision.returncode else None,
        collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(python=sys.version, highway_env=highway_env.__version__,
                      gymnasium=gym.__version__, numpy=np.__version__),
        limitation="Small scripted tutorial dataset; splits are not a generalization benchmark. "
                   "Entity states are privileged kinematic features, not a full Markov state. "
                   "IDs are episode-local; fixed vehicle population only.",
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    report = validate_dataset(output)
    (output / "validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Validated:", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
