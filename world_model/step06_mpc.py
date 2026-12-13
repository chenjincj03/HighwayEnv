"""Lesson 06: random-shooting MPC with known dynamics and closed-loop execution.

Scope: straight two-lane road, fixed target lane, one constant-speed leader.
Planner receives CURRENT privileged kinematics, never env or true future states.
Illustrative penalties are not safety guarantees or optimized benchmark weights.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import highway_env
from highway_env.vehicle.kinematics import Vehicle
import numpy as np

from step03_baselines import predict_bicycle

FEATURES = ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"]
WEIGHTS = dict(speed=0.2, lane=4.0, heading=5.0, control=0.05,
               smoothness=0.2, headway=0.3, collision=10000.0, offroad=10000.0)


def current_snapshot(raw):
    ego = np.array([raw.vehicle.to_dict()[f] for f in FEATURES], dtype=np.float64)
    others = np.array([[v.to_dict()[f] for f in FEATURES]
                       for v in raw.road.vehicles if v is not raw.vehicle], dtype=np.float64)
    return ego, others.reshape(-1, 7)


def make_candidates(current, previous_plan, horizon, count, rng):
    """Eight reproducible templates/warm start, then sampled two-step blocks."""
    plans = [np.tile([u, 0.0], (horizon, 1)) for u in [0, 0.3, -0.3, -0.6, -1.0]]
    warm = np.zeros((horizon, 2)) if previous_plan is None else np.vstack(
        [previous_plan[1:], previous_plan[-1:]])
    plans.append(warm)
    heading = np.arctan2(current[6], current[5])
    steering = np.clip(-0.3 * current[2] - 1.5 * heading, -0.4, 0.4)
    plans.extend(np.tile([u, steering], (horizon, 1)) for u in [0, 0.3])
    for _ in range(count - len(plans)):
        blocks = rng.uniform([-1.0, -0.12], [0.5, 0.12], ((horizon + 1) // 2, 2))
        plans.append(np.repeat(blocks, 2, axis=0)[:horizon])
    return np.array(plans, dtype=np.float64)


def score_plan(initial, others, actions, previous_action, config, target_speed, predict=None):
    """Pure prediction/scoring: no environment object and no env.step call.

    Ego uses the lesson-03 model. Others use constant current vx/vy.
    Collision cost uses buffered axis-aligned bounding envelopes, not the
    simulator's full collision response or continuous-time collision checking.
    """
    dt = 1 / config["policy_frequency"]
    current = initial.copy()
    trajectory = [current.copy()]
    costs = {name: 0.0 for name in WEIGHTS}
    prior = previous_action.copy()
    for k, action in enumerate(actions):
        current = (predict_bicycle(current, action, config) if predict is None
                   else predict(current, action, config))
        if not np.isfinite(current).all():
            raise RuntimeError("Predictor produced nonfinite states; no silent fallback")
        trajectory.append(current.copy())
        heading = float(np.arctan2(current[6], current[5]))
        speed = float(current[3] * np.cos(heading) + current[4] * np.sin(heading))
        # 5m x 2m vehicles; enclosing AABB accounts approximately for yaw.
        half_x = 2.5 * abs(np.cos(heading)) + abs(np.sin(heading))
        half_y = 2.5 * abs(np.sin(heading)) + abs(np.cos(heading))
        components = dict(
            speed=(speed - target_speed) ** 2,
            lane=current[2] ** 2,  # fixed lane-0 center is y=0
            heading=heading ** 2,
            control=float(np.sum(action ** 2)),
            smoothness=float(np.sum((action - prior) ** 2)),
            headway=0.0, collision=0.0,
            offroad=float(current[2] - half_y < -1.8 or current[2] + half_y > 5.8),
        )
        for other in others:
            other_pos = other[1:3] + other[3:5] * ((k + 1) * dt)
            dx, dy = other_pos - current[1:3]
            other_half_x = 2.5 * abs(other[5]) + abs(other[6])
            other_half_y = 2.5 * abs(other[6]) + abs(other[5])
            longitudinal_extent = half_x + other_half_x
            lateral_extent = half_y + other_half_y
            components["collision"] += float(
                abs(dx) < longitudinal_extent + 0.5 and abs(dy) < lateral_extent + 0.3)
            if dx > 0 and abs(dy) < lateral_extent + 0.3:
                clearance = dx - longitudinal_extent
                desired = 2.0 + 1.2 * max(speed, 0.0)
                components["headway"] += max(desired - clearance, 0.0) ** 2
        for name, value in components.items():
            costs[name] += WEIGHTS[name] * float(value) * dt
        prior = action
    return float(sum(costs.values())), costs, np.stack(trajectory)


def evaluate_candidates(current, others, previous_action, actions, config, target_speed, predict=None):
    """Score an already generated action set, enabling paired model comparisons."""
    evaluated = [score_plan(current, others, sequence, previous_action, config, target_speed, predict)
                 for sequence in actions]
    costs = np.array([item[0] for item in evaluated])
    best = int(np.argmin(costs))
    return dict(index=best, actions=actions, costs=costs,
                breakdowns=[item[1] for item in evaluated],
                trajectories=np.stack([item[2] for item in evaluated]))


def choose_plan(current, others, previous_action, previous_plan, rng, config,
                horizon=10, candidates=64, target_speed=25.0, predict=None):
    actions = make_candidates(current, previous_plan, horizon, candidates, rng)
    return evaluate_candidates(current, others, previous_action, actions, config, target_speed, predict)


def make_environment(seed, duration, gap, leader_speed, with_leader):
    config = dict(
        lanes_count=2, initial_lane_id=0, vehicles_count=0, duration=duration,
        offroad_terminal=True, simulation_frequency=15, policy_frequency=5,
        action=dict(type="ContinuousAction", acceleration_range=[-3, 3], steering_range=[-0.2, 0.2]),
        observation=dict(type="Kinematics", vehicles_count=5, features=FEATURES,
                         absolute=True, normalize=False, clip=False, see_behind=True),
    )
    env = gym.make("highway-v0", config=config)
    env.reset(seed=seed)
    raw = env.unwrapped
    # Explicit task setup, not the default random-traffic HighwayEnv benchmark.
    if with_leader:
        leader = Vehicle(raw.road, raw.vehicle.position + [gap, 0], heading=0, speed=leader_speed)
        raw.road.vehicles.append(leader)
    return env, config


def run_episode(controller, seed, args, output, predict=None):
    env, config = make_environment(seed, args.duration, args.gap, args.leader_speed,
                                   args.scenario == "following")
    rng = np.random.default_rng(seed + 2_000_000)
    previous_action = np.zeros(2)
    previous_plan = None
    rows = []
    try:
        initial, initial_others = current_snapshot(env.unwrapped)
        first_path = output / f"{controller}_seed{seed}_initial.npz"
        np.savez_compressed(first_path, ego=initial, others=initial_others)
        for step in range(args.max_steps):
            raw = env.unwrapped
            current, others = current_snapshot(raw)
            before_time, before_integrations = raw.time, raw.steps
            started = time.perf_counter()
            if controller == "mpc":
                decision = choose_plan(current, others, previous_action, previous_plan, rng, config,
                                       args.horizon, args.candidates, args.target_speed, predict)
                best = decision["index"]
                previous_plan = decision["actions"][best].copy()
                action = previous_plan[0].copy()  # execute ONLY the first action
                forecast = decision["trajectories"][best, 1]
                selected_cost = float(decision["costs"][best])
                if step == 0:
                    prefix = output / f"mpc_seed{seed}_first"
                    np.savez_compressed(str(prefix) + "_plans.npz", **{
                        k: decision[k] for k in ["actions", "costs", "trajectories"]}, selected_index=best)
                    with Path(str(prefix) + "_candidates.csv").open("w", newline="", encoding="utf-8") as f:
                        writer = csv.DictWriter(f, fieldnames=["candidate", "chosen", "first_u_accel",
                                                              "first_u_steer", "total", *WEIGHTS])
                        writer.writeheader()
                        for i, sequence in enumerate(decision["actions"]):
                            writer.writerow(dict(candidate=i, chosen=i == best,
                                                 first_u_accel=sequence[0, 0], first_u_steer=sequence[0, 1],
                                                 total=decision["costs"][i], **decision["breakdowns"][i]))
            else:
                action = np.zeros(2)
                forecast = predict_bicycle(current, action, config)
                selected_cost, best = None, None
            planning_ms = (time.perf_counter() - started) * 1000
            if raw.time != before_time or raw.steps != before_integrations:
                raise RuntimeError("Planning must not advance the real environment")
            _, reward, terminated, truncated, _ = env.step(action.astype(np.float32).copy())
            after, after_others = current_snapshot(raw)
            cutoff = step + 1 == args.max_steps and not (terminated or truncated)
            rows.append(dict(
                controller=controller, seed=seed, step=step, t0=before_time, t1=float(raw.time),
                x0=float(current[1]), y0=float(current[2]), x1=float(after[1]), y1=float(after[2]),
                speed=float(raw.vehicle.speed), u_accel=float(action[0]), u_steer=float(action[1]),
                selected_candidate=best, selected_cost=selected_cost, planning_ms=planning_ms,
                predicted_x1=float(forecast[1]), predicted_y1=float(forecast[2]),
                one_step_position_error_m=float(np.linalg.norm(forecast[1:3] - after[1:3])),
                nearest_distance_m=float(np.min(np.linalg.norm(after_others[:, 1:3] - after[1:3], axis=1)))
                                   if len(after_others) else None,
                reward=float(reward), crashed=bool(raw.vehicle.crashed), on_road=bool(raw.vehicle.on_road),
                terminated=bool(terminated), truncated=bool(truncated), collector_cutoff=bool(cutoff),
            ))
            previous_action = action.copy()
            if terminated or truncated or cutoff:
                break
        with (output / f"{controller}_seed{seed}_steps.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = dict(controller=controller, seed=seed, steps=len(rows), seconds=rows[-1]["t1"],
                       distance_m=rows[-1]["x1"] - initial[1],
                       mean_speed_mps=float(np.mean([r["speed"] for r in rows])),
                       crashed=rows[-1]["crashed"], on_road=rows[-1]["on_road"],
                       terminated=rows[-1]["terminated"], truncated=rows[-1]["truncated"],
                       collector_cutoff=rows[-1]["collector_cutoff"],
                       mean_planning_ms=float(np.mean([r["planning_ms"] for r in rows])))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        return summary, raw.config
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/step06/practice"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--controllers", nargs="+", choices=["coast", "mpc"], default=["coast", "mpc"])
    parser.add_argument("--scenario", choices=["following", "empty"], default="following")
    parser.add_argument("--duration", type=float, default=8)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--candidates", type=int, default=64)
    parser.add_argument("--target-speed", type=float, default=25)
    parser.add_argument("--gap", type=float, default=35)
    parser.add_argument("--leader-speed", type=float, default=18)
    args = parser.parse_args()
    if (args.horizon < 1 or args.candidates < 8 or args.max_steps < 1 or args.duration <= 0
            or args.gap <= 6 or args.target_speed < 0 or args.leader_speed < 0
            or any(s < 0 for s in args.seeds) or len(set(args.seeds)) != len(args.seeds)
            or len(set(args.controllers)) != len(args.controllers)):
        parser.error("Invalid task/budget settings; need >=8 candidates and unique nonnegative seeds")
    output = (args.out if args.out.is_absolute() else ROOT / args.out).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for seed in args.seeds:
        for controller in args.controllers:
            summary, config = run_episode(controller, seed, args, output)
            summaries.append(summary)
    report = dict(
        task="straight-road privileged-state following with random-shooting MPC",
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, config=config,
        horizon_seconds=args.horizon / config["policy_frequency"], weights=WEIGHTS, episodes=summaries,
        source=str(Path(highway_env.__file__).resolve()), versions=dict(highway_env=highway_env.__version__,
                                                                     gymnasium=gym.__version__, numpy=np.__version__),
        limitations=["Controlled tutorial scene, not the standard random-traffic benchmark.",
                     "Current privileged kinematics; no future truth or simulator branching during planning.",
                     "Leader uses a fixed constant-speed Vehicle; empty scene has no leader.",
                     "Target lane center y=0; no route planner, perception errors, or learned prediction.",
                     "Finite sampled candidates and soft penalties do not guarantee feasibility or safety.",
                     "AABB buffers and discrete checks approximate collision risk, not exact collision dynamics.",
                     "Seeds vary sampling and initial world offset, not diverse traffic behavior.",
                     "Illustrative fixed weights; not tuned to maximize this evaluation result.",
                     "Physics score is distinct from the environment reward; both are logged separately."],
    )
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved to", output)


if __name__ == "__main__":
    main()
