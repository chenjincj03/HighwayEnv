"""Lesson 09C: audit and compare saved closed-loop development evaluations.

Reuses lesson-08 logs and success criteria. Checks model identity, fixed planning
protocol, paired initial states/first candidate sets, and physics regression.
No training, simulation, or counterfactual safety claim.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from step07_learned_mpc import ROOT, sha
from step08_evaluate import SCENES, WEIGHTS, aggregate, summarize_log


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/step09/closed_loop"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/step09/models"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/step08/practice"))
    parser.add_argument("--original", type=Path, default=Path("artifacts/step04/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step09/closed_loop_comparison"))
    args = parser.parse_args()
    resolve = lambda p: (p if p.is_absolute() else ROOT / p).resolve()
    runs, models, reference, original, output = map(resolve, [args.runs, args.models, args.reference, args.original, args.out])
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    folders = dict(original=reference, narrow=runs / "narrow", expanded=runs / "expanded")
    model_folders = dict(original=original, narrow=models / "narrow", expanded=models / "expanded")
    protocols = {name: read_json(folder / "protocol.json") for name, folder in folders.items()}
    expected = dict(selected_scenes=SCENES, full_scene_matrix=SCENES, seeds=[0], horizon=10,
                    candidates=64, duration=8, max_steps=40, target_speed_mps=25,
                    initial_ego_speed_mps=25, weights=WEIGHTS, prediction_models=["physics", "mlp"])
    for name, protocol in protocols.items():
        for field, value in expected.items():
            if protocol[field] != value:
                raise ValueError(f"{name}: fixed lesson-09C protocol mismatch: {field}")
        for field in ["success_definition", "implementation_hashes", "evaluation_role"]:
            if protocol[field] != protocols["original"][field]:
                raise ValueError(f"{name}: evaluation implementation/criterion changed: {field}")
        if protocol["frozen_hashes"] != {f: sha(model_folders[name] / f) for f in ["model.pt", "scalers.json"]}:
            raise ValueError(f"{name}: evaluation used a different model/scaler")
        metrics = read_json(folders[name] / "metrics.json")
        if metrics["protocol_sha256"] != sha(folders[name] / "protocol.json") or not metrics["frozen_files_unchanged"]:
            raise ValueError(f"{name}: invalid evaluation integrity report")
    inputs, executions = [], {}
    for name, folder in folders.items():
        inputs.extend(folder / file for file in ["protocol.json", "metrics.json", "episodes.csv"])
        inputs.extend(model_folders[name] / file for file in ["model.pt", "scalers.json"])
        saved = read_csv(folder / "episodes.csv")
        index = {(r["case"], r["prediction_model"], int(r["seed"])): r for r in saved}
        keys = {(s["id"], model, 0) for s in SCENES for model in ["physics", "mlp"]}
        if len(saved) != len(keys) or set(index) != keys:
            raise ValueError(f"{name}: missing or duplicate trials")
        for case, model, seed in sorted(keys):
            trial = folder / "cases" / case / model
            log = trial / f"mpc_seed{seed}_steps.csv"
            inputs.extend([log, trial / f"mpc_seed{seed}_initial.npz", trial / f"mpc_seed{seed}_first_plans.npz"])
            # Recompute all metrics from executed states; don't trust a summary alone.
            metrics, failure = summarize_log(trial, seed, protocols[name]["duration"])
            r = index[(case, model, seed)]
            for field, value in metrics.items():
                if isinstance(value, str) or isinstance(value, bool):
                    if r[field] != str(value):
                        raise ValueError(f"{name}/{case}/{model}: saved {field} differs from log")
                else:
                    np.testing.assert_allclose(float(r[field]), value, rtol=1e-12, atol=1e-12)
            executions[(name, case, model)] = dict(metrics=metrics, failure=failure, log=log, folder=trial)
    hashes = {str(path): sha(path) for path in inputs}
    for scene in SCENES:
        case = scene["id"]
        canonical = executions[("original", case, "physics")]
        base_steps = read_csv(canonical["log"])
        with np.load(canonical["folder"] / "mpc_seed0_initial.npz", allow_pickle=False) as initial, \
                np.load(canonical["folder"] / "mpc_seed0_first_plans.npz", allow_pickle=False) as first:
            for name in folders:
                for model in ["physics", "mlp"]:
                    trial = executions[(name, case, model)]
                    with np.load(trial["folder"] / "mpc_seed0_initial.npz", allow_pickle=False) as paired, \
                            np.load(trial["folder"] / "mpc_seed0_first_plans.npz", allow_pickle=False) as plans:
                        np.testing.assert_array_equal(initial["ego"], paired["ego"])
                        np.testing.assert_array_equal(initial["others"], paired["others"])
                        np.testing.assert_array_equal(first["actions"], plans["actions"])
                # Known-physics controller must reproduce the old trace, except wall-clock timings.
                repeated = read_csv(executions[(name, case, "physics")]["log"])
                clean = lambda rows: [{k: v for k, v in r.items() if k != "planning_ms"} for r in rows]
                if clean(base_steps) != clean(repeated):
                    raise ValueError(f"{name}/{case}: physics reference behavior changed")
    results, failures = [], []
    for scene in SCENES:
        case = scene["id"]
        for variant, run_name, model in [("physics", "original", "physics"), ("original", "original", "mlp"),
                                          ("narrow", "narrow", "mlp"), ("expanded", "expanded", "mlp")]:
            trial = executions[(run_name, case, model)]
            results.append(dict(case=case, variant=variant, seed=0, **trial["metrics"], source_log=str(trial["log"])))
            if trial["failure"] is not None:
                failures.append(dict(case=case, variant=variant, seed=0, source_log=str(trial["log"]), **trial["failure"]))
    totals = {variant: aggregate([r for r in results if r["variant"] == variant])
              for variant in ["physics", "original", "narrow", "expanded"]}
    if hashes != {str(path): sha(path) for path in inputs}:
        raise RuntimeError("Input file changed during comparison")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write_json(output / "metrics.json", dict(
        episodes=results, totals=totals, matched_planning_protocol=True, matched_initial_states=True,
        matched_first_candidate_sets=True, physics_trace_regression_passed=True,
        frozen_files_unchanged=True, test_payloads_loaded=False, new_simulation_episodes=0,
        input_hashes=hashes, comparison_script_sha256=sha(Path(__file__)),
        notes=["Development scenes S0-S3 and one seed only; not an independent final test.",
               "Historical original model had a different checkpoint-selection set; causal comparison is narrow vs expanded.",
               "Only initial candidate pools are guaranteed identical: later states/warm starts differ after action divergence.",
               "Closed-loop one-step errors use different executed queries and cannot isolate predictor accuracy.",
               "A completion is duration reached with no observed ego collision/offroad, not a general safety guarantee.",
               "Center distance is not bumper clearance or continuous-time minimum distance.",
               "Timings are descriptive only; repeated runs may execute concurrently.",
               "No retuning of model, cost weights, horizon or candidate budget during this comparison."]))
    write_json(output / "failure_examples.json", failures)
    print("case variant   outcome      seconds speed_mps max_abs_y_m min_center_m pred_error_m")
    for r in results:
        print(f"{r['case']:4s} {r['variant']:9s} {r['outcome']:12s} {r['seconds']:6.2f} "
              f"{r['mean_speed_mps']:9.3f} {r['max_abs_lateral_m']:11.3f} "
              f"{r['min_center_distance_m']:12.3f} {r['mean_one_step_position_error_m']:12.4f}")
    for variant, total in totals.items():
        print(f"{variant}: completed {total['completed']}/{total['runs']}; collision {total['collisions']}; "
              f"offroad {total['offroad']}; incomplete {total['incomplete']}")
    print("Checks: matched protocol/initial states/first candidates; physics traces reproduced; files unchanged.")
    print("Saved to", output)


if __name__ == "__main__":
    main()
