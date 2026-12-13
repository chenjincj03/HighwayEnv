"""Display a compact saved evaluation table; no new simulation."""
from pathlib import Path
import argparse
import csv
import json
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def inspect_case(folder, case, seed):
    print(f"\nCASE DETAIL: {case}, seed={seed}")
    runs = {}
    for model in ["physics", "mlp"]:
        base = folder / "cases" / case / model
        with (base / f"mpc_seed{seed}_first_candidates.csv").open(encoding="utf-8") as f:
            candidates = list(csv.DictReader(f))
        chosen = next(r for r in candidates if r["chosen"] == "True")
        free = sum(float(r["collision"]) == 0 for r in candidates)
        free_both = sum(float(r["collision"]) == 0 and float(r["offroad"]) == 0 for r in candidates)
        print(f"{model}: first-plan candidates={len(candidates)}, zero collision penalty={free}, "
              f"zero collision+offroad penalty={free_both}")
        print("  selected:", {k: chosen[k] for k in
                               ["candidate", "first_u_accel", "first_u_steer", "total", "collision", "offroad"]})
        with (base / f"mpc_seed{seed}_steps.csv").open(encoding="utf-8") as f:
            runs[model] = list(csv.DictReader(f))
    for physics, mlp in zip(runs["physics"], runs["mlp"]):
        if any(physics[k] != mlp[k] for k in ["u_accel", "u_steer"]):
            print("First executed-action difference:")
            for name, r in [("physics", physics), ("mlp", mlp)]:
                print(" ", name, {k: r[k] for k in ["step", "t0", "x0", "y0", "u_accel", "u_steer"]})
            break
    else:
        print("No action difference in the shared executed prefix.")
    failures = json.loads((folder / "failure_examples.json").read_text(encoding="utf-8"))
    for item in failures:
        if item["case"] == case and item["seed"] == seed:
            print("Observed failure:", {k: item[k] for k in
                                         ["prediction_model", "first_event_time", "collision", "offroad"]})
    print("Zero-penalty counts use each model's prediction/proxy, not counterfactual execution or feasibility proof.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "artifacts/step08/practice")
    parser.add_argument("--case", choices=["S0", "S1", "S2", "S3"], help="Inspect one case's decisions")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    folder = args.folder.resolve()
    with (folder / "episodes.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print("case model   seed outcome             seconds speed_mps max_abs_y_m min_center_m")
    for r in rows:
        print(f"{r['case']:4s} {r['prediction_model']:7s} {r['seed']:4s} {r['outcome']:19s} "
              f"{float(r['seconds']):7.2f} {float(r['mean_speed_mps']):9.3f} "
              f"{float(r['max_abs_lateral_m']):11.3f} {float(r['min_center_distance_m']):12.3f}")
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    for model, result in report["totals"].items():
        print(f"{model}: completed {result['completed']}/{result['runs']}; "
              f"collision {result['collisions']}; offroad {result['offroad']}; incomplete {result['incomplete']}")
    failures = json.loads((folder / "failure_examples.json").read_text(encoding="utf-8"))
    if failures:
        first = failures[0]
        print("First recorded failure:", {k: first[k] for k in
                                           ["case", "prediction_model", "seed", "first_event_step", "first_event_time", "log"]})
    else:
        print("No observed failures in this selected suite; this does not establish general safety.")
    if args.case:
        inspect_case(folder, args.case, args.seed)


if __name__ == "__main__":
    main()
