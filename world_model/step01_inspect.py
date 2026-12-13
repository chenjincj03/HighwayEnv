"""Lesson 01: intervene on actions and inspect the simulator, without training.

Run from an activated HighwayEnv environment. See README.md next to this file.
This is an interface experiment, not a world model or a training data collector.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

# The source repository may be read-only during this lesson.
sys.dont_write_bytecode = True
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=Path("artifacts/step01/run"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--vehicles", type=int, default=0,
                        help="Background vehicles; start at 0, then repeat with 8.")
    args = parser.parse_args()
    repo = args.repo.resolve()
    if not (repo / "highway_env" / "__init__.py").is_file():
        parser.error("--repo must point to the HighwayEnv repository root")
    if args.steps < 1 or args.vehicles < 0:
        parser.error("steps must be positive; vehicles must be nonnegative")
    # Resolve relative outputs against the project, regardless of shell cwd.
    args.out = (args.out if args.out.is_absolute() else repo / args.out).resolve()
    if not args.out.is_relative_to(repo):
        parser.error("--out must stay inside the selected repository")
    # Fail rather than silently overwrite a previous experiment.
    args.out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(repo))

    import gymnasium as gym
    import highway_env
    import numpy as np

    config = {
        "lanes_count": 2,
        "initial_lane_id": 0,
        "vehicles_count": args.vehicles,
        "duration": 5,
        "offroad_terminal": True,
        "simulation_frequency": 15,
        "policy_frequency": 5,
        "action": {
            "type": "ContinuousAction",
            "acceleration_range": [-3.0, 3.0],
            "steering_range": [-0.2, 0.2],
        },
        "observation": {
            "type": "Kinematics",
            "vehicles_count": max(args.vehicles + 1, 5),
            "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
            "absolute": True,
            "normalize": False,
            "clip": False,
            "see_behind": True,
            "order": "sorted",
        },
    }
    cases = {"A_coast": [0.0, 0.0], "B_accelerate": [0.3, 0.0],
             "C_steer": [0.0, 0.1]}
    summaries = []
    reference_initial = None
    resolved_config = None

    for name, command in cases.items():
        env = gym.make("highway-v0", config=config)
        try:
            obs, _ = env.reset(seed=args.seed)
            raw = env.unwrapped
            resolved_config = raw.config
            action = np.array(command, dtype=np.float32)
            # Snapshot every initial vehicle to check the intervention is controlled.
            initial = np.array([[*v.position, v.speed, v.heading]
                                for v in raw.road.vehicles])
            if reference_initial is None:
                reference_initial = initial.copy()
            np.testing.assert_allclose(initial, reference_initial, rtol=0, atol=1e-10)
            observations = [obs.copy()]
            rows = []
            ego = raw.vehicle
            x0, y0 = map(float, ego.position)
            speed0 = float(ego.speed)
            heading0 = float(ego.heading)
            print(f"{name}: initial speed={speed0:.3f}, obs={obs.shape}")

            for step in range(args.steps):
                before = {"t0": raw.time, "x0": float(ego.position[0]),
                          "y0": float(ego.position[1]), "speed0": float(ego.speed),
                          "heading0": float(ego.heading)}
                sim_steps0 = raw.steps
                mapped = raw.action_type.get_action(action)
                obs, reward, terminated, truncated, _ = env.step(action)
                dt = float(raw.time - before["t0"])
                assert abs(dt - 0.2) < 1e-8, "Unexpected control time interval"
                assert raw.steps - sim_steps0 == 3, "Unexpected integration count"
                observations.append(obs.copy())
                rows.append({"step": step, **before, "t1": raw.time, "dt": dt,
                             "u_accel": float(action[0]), "u_steer": float(action[1]),
                             "requested_acceleration": float(mapped["acceleration"]),
                             "requested_steering": float(mapped["steering"]),
                             "applied_acceleration": float(ego.action["acceleration"]),
                             "applied_steering": float(ego.action["steering"]),
                             "x1": float(ego.position[0]), "y1": float(ego.position[1]),
                             "speed1": float(ego.speed), "heading1": float(ego.heading),
                             "reward": float(reward), "crashed": bool(ego.crashed),
                             "on_road": bool(ego.on_road),
                             "terminated": bool(terminated), "truncated": bool(truncated)})
                if terminated or truncated:
                    break

            with (args.out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            np.savez_compressed(args.out / f"{name}_observations.npz",
                                observations=np.stack(observations),
                                initial_vehicle_states=initial)
            summary = {"case": name, "steps": len(rows), "seconds": float(raw.time),
                       "dx": float(ego.position[0] - x0),
                       "dy": float(ego.position[1] - y0),
                       "dv": float(ego.speed - speed0),
                       "dheading": float(ego.heading - heading0),
                       "terminated": rows[-1]["terminated"],
                       "truncated": rows[-1]["truncated"]}
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False))
        finally:
            env.close()

    # Trust only this explicitly selected source directory for this read-only call.
    # Do not change the user's global Git configuration.
    revision = subprocess.run(["git", "-c", f"safe.directory={repo.as_posix()}",
                               "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=False)
    metadata = {"python": sys.version, "executable": sys.executable,
                "source": highway_env.__file__, "source_commit": revision.stdout.strip(),
                "source_commit_error": revision.stderr.strip() if revision.returncode else None,
                "highway_env": highway_env.__version__, "gymnasium": gym.__version__,
                "numpy": np.__version__, "seed": args.seed, "config": resolved_config,
                "cases": summaries,
                "note": "Privileged simulator state used for diagnosis; no learned model."}
    (args.out / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
