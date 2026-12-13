"""Read a paired model audit; no simulation or model calls."""
from pathlib import Path
import argparse
import json
import sys

sys.dont_write_bytecode = True
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "artifacts/step07/practice")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    folder = args.folder.resolve()
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    audit = next(r for r in report["audits"] if r["seed"] == args.seed)
    with np.load(folder / "audit" / f"seed{args.seed}_paired_plans.npz", allow_pickle=False) as data:
        print("Shared candidate shape:", data["actions"].shape)
        print("Shared initial ego:", data["current"])
        print("Physics selected:", int(data["physics_best"]))
        print("MLP selected:", int(data["mlp_best"]))
        for index in dict.fromkeys([int(data["physics_best"]), int(data["mlp_best"])]):
            print("\nCandidate", index)
            print("First action:", data["actions"][index, 0])
            print("Physics cost:", data["physics_costs"][index])
            print("MLP cost:", data["mlp_costs"][index])
            print("Physics endpoint x/y:", data["physics_trajectories"][index, -1, 1:3])
            print("MLP endpoint x/y:", data["mlp_trajectories"][index, -1, 1:3])
            print("Endpoint disagreement (m):", np.linalg.norm(
                data["physics_trajectories"][index, -1, 1:3] - data["mlp_trajectories"][index, -1, 1:3]))
        print("\nTraining action min:", data["train_action_min"])
        print("Training action max:", data["train_action_max"])
    print("\nSame selected index:", audit["same_selected_index"])
    print("Same first action:", audit["same_first_action"])
    print("Physics-reference cost gap:", audit["physics_reference_cost_gap"])
    print("Frozen checkpoint/scalers unchanged:", report["files_unchanged"])
    print("Closed-loop episodes:", len(report["episodes"]))


if __name__ == "__main__":
    main()
