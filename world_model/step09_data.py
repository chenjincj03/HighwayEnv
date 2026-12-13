"""Lesson 09A: paired data-coverage intervention, without model training.

Both arms retain the original training/validation episodes. Equal numbers of
new train transitions are collected on an empty straight road. Common new
validation episodes are generated once and copied byte-for-byte into both arms.
No original test payload is opened. All outputs must stay inside the repo.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
from step02_collect import FEATURES, ROOT, gym, highway_env, np, snapshot
from step03_baselines import predict_bicycle
from step04_data import load_split

STEPS = 5
SPEEDS = dict(narrow=[24.6, 24.8, 25.0, 25.2, 25.4],
              expanded=[12.0, 16.0, 20.0, 24.0, 28.0],
              validation=[14.0, 18.0, 22.0, 26.0])
ACCELS = dict(narrow=[-0.4, -0.2, 0.0, 0.3, 0.49],
              expanded=[-1.0, -0.6, 0.0, 0.3, 0.5],
              validation=[-0.9, -0.3, 0.4])
STEERS = dict(narrow=[0.0, 0.08, -0.08], expanded=[0.0, 0.12, -0.12],
              validation=[0.0, 0.09, -0.09])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def environment_config():
    return dict(
        lanes_count=2, initial_lane_id=0, vehicles_count=0, duration=1.0,
        offroad_terminal=True, simulation_frequency=15, policy_frequency=5,
        action=dict(type="ContinuousAction", acceleration_range=[-3, 3], steering_range=[-0.2, 0.2]),
        observation=dict(type="Kinematics", vehicles_count=5, features=FEATURES,
                         absolute=True, normalize=False, clip=False, see_behind=True,
                         order="sorted", include_obstacles=False))


def collect_one(folder, config, eid, seed, split, speed, accel, steer):
    """Set an initial state BEFORE snapshot 0; all later labels use env.step."""
    env = gym.make("highway-v0", config=config)
    try:
        env.reset(seed=seed)
        raw = env.unwrapped
        rng = np.random.default_rng(seed + 300_000)
        raw.vehicle.speed = float(speed + rng.uniform(-0.2, 0.2))
        raw.vehicle.heading = float(rng.uniform(-0.02, 0.02))
        # Middle of the two-lane road allows left/right motion in short probes.
        # Absolute x/y are excluded from our local dynamics model's inputs.
        raw.vehicle.position[1] = 2.0
        observation = raw.observation_type.observe()
        vehicles = [raw.vehicle]
        state, observation, ids = snapshot(raw, observation, vehicles)
        states, observations, identities, times = [state], [observation], [ids], [float(raw.time)]
        fields = {k: [] for k in ["actions", "requested_controls", "applied_controls_last_substep",
                                   "rewards", "terminated", "truncated", "collector_cutoff",
                                   "crashed", "on_road"]}
        action = np.array([accel, steer], dtype=np.float32)
        for t in range(STEPS):
            physical = raw.action_type.get_action(action)
            observation, reward, terminated, truncated, _ = env.step(action.copy())
            cutoff = t + 1 == STEPS and not (terminated or truncated)
            state, observation, ids = snapshot(raw, observation, vehicles)
            states.append(state)
            observations.append(observation)
            identities.append(ids)
            times.append(float(raw.time))
            values = dict(actions=action.copy(), requested_controls=[physical["acceleration"], physical["steering"]],
                          applied_controls_last_substep=[raw.vehicle.action["acceleration"], raw.vehicle.action["steering"]],
                          rewards=float(reward), terminated=bool(terminated), truncated=bool(truncated),
                          collector_cutoff=bool(cutoff), crashed=bool(raw.vehicle.crashed), on_road=bool(raw.vehicle.on_road))
            for key, value in values.items():
                fields[key].append(value)
            # Keep the terminal transition; never continue across an ending.
            if terminated or truncated or cutoff:
                break
        filename = f"episode_{eid:03d}.npz"
        np.savez_compressed(folder / filename, episode_id=np.int64(eid), seed=np.int64(seed),
                            split=np.array(split), entity_ids=np.array([0], dtype=np.int64),
                            entity_states=np.stack(states), observations=np.stack(observations),
                            observed_entity_ids=np.stack(identities), times=np.array(times),
                            **{k: np.array(v) for k, v in fields.items()})
        return dict(file=filename, episode_id=eid, seed=seed, split=split,
                    profile="constant_control_coverage_probe", transitions=len(fields["actions"]),
                    seconds=times[-1], nominal_initial_speed=speed,
                    actual_initial_speed=float(np.linalg.norm(states[0][0, 3:5])),
                    normalized_action=action.tolist(), source="new_empty_road_probe")
    finally:
        env.close()


def validate_arm(folder):
    """Train/validation-only variant: lesson-02 checker requires a test split."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    seen_ids, seen_seeds = set(), set()
    max_physics_error = 0.0
    for record in manifest["episodes"]:
        if record["episode_id"] in seen_ids or record["seed"] in seen_seeds:
            raise ValueError("Duplicate episode/seed within a dataset")
        seen_ids.add(record["episode_id"])
        seen_seeds.add(record["seed"])
        path = (folder / record["file"]).resolve()
        if path.parent != folder.resolve() or sha(path) != record["sha256"]:
            raise ValueError("Episode path/hash mismatch")
        with np.load(path, allow_pickle=False) as d:
            T = record["transitions"]
            assert int(d["seed"]) == record["seed"] and str(d["split"]) == record["split"]
            assert int(d["episode_id"]) == record["episode_id"]
            assert d["entity_states"].shape == (T + 1, len(d["entity_ids"]), 7)
            assert d["actions"].shape == (T, 2) and np.all(np.abs(d["actions"]) <= 1)
            assert np.allclose(np.diff(d["times"]), 0.2)
            assert np.allclose(d["requested_controls"], d["actions"] * [3, 0.2])
            ending = d["terminated"] | d["truncated"] | d["collector_cutoff"]
            assert ending[-1] and not ending[:-1].any()
            assert not (d["collector_cutoff"] & (d["terminated"] | d["truncated"])).any()
            assert np.array_equal(d["terminated"], d["crashed"] | ~d["on_road"])
            if record.get("source") == "new_empty_road_probe":
                assert T == STEPS and not d["crashed"].any() and d["on_road"].all()
                assert np.all(d["observed_entity_ids"][:, 0] == 0)
                assert np.all(d["observed_entity_ids"][:, 1:] == -1)
                assert np.allclose(d["observations"][:, 0], d["entity_states"][:, 0], atol=1e-4, rtol=1e-6)
                for t in range(T):
                    pred = predict_bicycle(d["entity_states"][t, 0], d["actions"][t], manifest["config"])
                    max_physics_error = max(max_physics_error, float(np.max(np.abs(pred - d["entity_states"][t + 1, 0]))))
    if max_physics_error > 1e-8:
        raise ValueError("New probe labels disagree with nominal physics")
    batches = {split: load_split(folder, split)[0] for split in ["train", "validation"]}
    return dict(transitions={s: len(b["x"]) for s, b in batches.items()},
                max_new_label_physics_abs_error=max_physics_error,
                boundaries_valid=True, split_seeds_disjoint=True, payload_hashes_valid=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("artifacts/step02/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step09/data"))
    args = parser.parse_args()
    resolve = lambda p: (p if p.is_absolute() else ROOT / p).resolve()
    base, output = map(resolve, [args.base, args.out])
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    original = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if (original["dt"] != 0.2 or original["features"] != FEATURES
            or original["config"]["simulation_frequency"] != 15
            or original["config"]["policy_frequency"] != 5
            or original["config"]["action"]["acceleration_range"] != [-3, 3]
            or original["config"]["action"]["steering_range"] != [-0.2, 0.2]):
        parser.error("Base dataset must use the lesson-02 feature/control convention")
    # Never open/copy the original test episode payloads.
    retained = [r for r in original["episodes"] if r["split"] in ["train", "validation"]]
    frozen_paths = [base / "manifest.json", *[base / r["file"] for r in retained]]
    for filename in ["model.pt", "scalers.json"]:
        path = ROOT / "artifacts/step04/practice" / filename
        if path.exists():
            frozen_paths.append(path)
    hashes_before = {str(p): sha(p) for p in frozen_paths}
    output.mkdir(parents=True, exist_ok=False)
    config = environment_config()
    protocol = dict(
        phase="09A data only; no training or closed-loop tuning",
        hypothesis="Broader current-state/action coverage may improve extrapolation and closed-loop planning",
        source_manifest_sha256=sha(base / "manifest.json"), preserved_hashes=hashes_before,
        grids=dict(speeds=SPEEDS, normalized_accelerations=ACCELS, normalized_steering=STEERS),
        steps_per_probe=STEPS, dt=0.2, speed_jitter=[-0.2, 0.2], initial_heading_jitter=[-0.02, 0.02],
        initial_y=2.0, config=config, train_seeds_start=10000, validation_seeds_start=20000,
        expected_new_train_per_arm=375, expected_new_validation=180,
        planned_training=dict(architecture=[6, 32, 32, 6], optimizer="Adam", lr=0.001,
                              updates=300, seeds=[0], scaler_fit="each arm TRAIN only",
                              checkpoint_selection="minimum validation standardized MSE within each arm"),
        planned_comparison="Compare physical-unit errors on identical validation transitions; later fixed MPC development scenes",
        limitations=["The treatment jointly changes speed/action coverage, not either factor in isolation.",
                     "Narrow is a training-like control, not an exact sample from the old traffic distribution.",
                     "New probes contain no traffic/collision response; original crash transitions remain in both arms.",
                     "Short constant-control probes do not exhaust planner states/actions or their joint distribution.",
                     "Shared validation is used for checkpoint selection, not held-out final testing.",
                     "Each arm has different train-fitted output scales: standardized losses are not comparable across arms."],
        test_payloads_loaded=False, collector_sha256=sha(Path(__file__)),
        simulator_source_sha256={name: sha(ROOT / name) for name in
                                 ["highway_env/vehicle/kinematics.py", "highway_env/envs/common/action.py"]},
        versions=dict(python=sys.version, numpy=np.__version__, highway_env=highway_env.__version__))
    # Declare the grids and intended experiment BEFORE generating any new labels.
    write_json(output / "protocol.json", protocol)
    shared = output / "shared_validation"
    shared.mkdir()
    shared_records = []
    for i, (v, a, s) in enumerate(itertools.product(SPEEDS["validation"], ACCELS["validation"], STEERS["validation"])):
        shared_records.append(collect_one(shared, config, 2000 + i, 20000 + i, "validation", v, a, s))
    validations = {}
    for arm in ["narrow", "expanded"]:
        folder = output / arm
        folder.mkdir()
        records = []
        for original_record in retained:
            path = (base / original_record["file"]).resolve()
            if path.parent != base:
                raise ValueError("Base episode path escapes dataset")
            shutil.copyfile(path, folder / path.name)
            records.append(dict(original_record, source="original_lesson02", sha256=sha(path)))
        for i, (v, a, s) in enumerate(itertools.product(SPEEDS[arm], ACCELS[arm], STEERS[arm])):
            record = collect_one(folder, config, 1000 + i, 10000 + i, "train", v, a, s)
            records.append(dict(record, sha256=sha(folder / record["file"])))
        for record in shared_records:
            shutil.copyfile(shared / record["file"], folder / record["file"])
            records.append(dict(record, sha256=sha(shared / record["file"])))
        write_json(folder / "manifest.json", dict(schema_version=1, features=FEATURES, dt=0.2,
                   config=config, episodes=records, arm=arm, protocol_sha256=sha(output / "protocol.json"),
                   limitation="Train/validation only; no test payloads. Original episodes retain their background vehicles."))
        validations[arm] = validate_arm(folder)
        print(arm, json.dumps(validations[arm]), flush=True)
    narrow_val, _ = load_split(output / "narrow", "validation")
    expanded_val, _ = load_split(output / "expanded", "validation")
    for key in narrow_val:
        np.testing.assert_array_equal(narrow_val[key], expanded_val[key])
    for r in json.loads((output / "narrow/manifest.json").read_text())["episodes"]:
        if r["split"] == "validation":
            assert sha(output / "narrow" / r["file"]) == sha(output / "expanded" / r["file"])
    assert validations["narrow"]["transitions"] == validations["expanded"]["transitions"]
    assert hashes_before == {str(p): sha(p) for p in frozen_paths}
    write_json(output / "validation.json", dict(arms=validations, validation_payloads_identical=True,
               original_files_unchanged=True, test_payloads_loaded=False))
    print("Common validation identical; original files unchanged; no test payloads loaded.")
    print("Saved to", output)


if __name__ == "__main__":
    main()
