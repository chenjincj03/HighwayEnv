"""Inspect a saved MPC decision; no simulation or new planning."""
from pathlib import Path
import argparse
import csv
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "artifacts/step06/practice")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    folder = args.folder.resolve()
    prefix = folder / f"mpc_seed{args.seed}_first"
    with np.load(str(prefix) + "_plans.npz", allow_pickle=False) as data:
        chosen = int(data["selected_index"])
        print("Candidate actions shape:", data["actions"].shape)
        print("Candidate trajectories shape:", data["trajectories"].shape)
        print("Selected candidate (zero-based):", chosen)
        print("First 3 planned actions:\n", data["actions"][chosen, :3])
        planned_first = data["actions"][chosen, 0].copy()
    with Path(str(prefix) + "_candidates.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for index in dict.fromkeys([0, chosen]):
        print("\nCandidate", index, "(lower total is better)")
        print(rows[index])
    with (folder / f"mpc_seed{args.seed}_steps.csv").open(encoding="utf-8") as f:
        steps = list(csv.DictReader(f))
    actual = np.array([float(steps[0]["u_accel"]), float(steps[0]["u_steer"])])
    np.testing.assert_allclose(actual, planned_first)
    print("\nFirst executed action:", actual)
    print("First execution time:", steps[0]["t0"], "->", steps[0]["t1"])
    print("Second planning time:", steps[1]["t0"] if len(steps) > 1 else "no second decision")
    print("Recorded decisions:", len(steps))


if __name__ == "__main__":
    main()
