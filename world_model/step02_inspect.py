"""Read ONE saved transition. No simulation, training, or file writes."""
from pathlib import Path
import argparse
import sys

sys.dont_write_bytecode = True
import numpy as np


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=root / "artifacts/step02/practice")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--step", type=int, default=0)
    parser.add_argument("--entity", type=int, help="Also follow this episode-local entity ID")
    args = parser.parse_args()
    path = args.folder / f"episode_{args.episode:03d}.npz"
    with np.load(path, allow_pickle=False) as data:
        t = args.step
        T = len(data["actions"])
        if not 0 <= t < T:
            parser.error(f"step must be between 0 and {T - 1}")
        print("File:", path.resolve())
        print("Episode / seed / split:", int(data["episode_id"]), int(data["seed"]), str(data["split"]))
        print("Transitions:", T)
        print("entity_states shape:", data["entity_states"].shape)
        print("observations shape:", data["observations"].shape)
        print("actions shape:", data["actions"].shape)
        print("\nONE transition, index", t)
        print("time:", data["times"][t:t + 2])
        print("ego before [presence,x,y,vx,vy,cos_h,sin_h]:", data["entity_states"][t, 0])
        print("normalized action:", data["actions"][t])
        print("requested [acceleration(m/s^2), steering(rad)]:", data["requested_controls"][t])
        print("ego after:", data["entity_states"][t + 1, 0])
        print("current/next observed entity IDs:", data["observed_entity_ids"][t:t + 2])
        print("current transition ending flags:", {
            k: bool(data[k][t]) for k in ["terminated", "truncated", "collector_cutoff"]})
        print("\nFINAL transition ending flags:", {
            k: bool(data[k][-1]) for k in
            ["terminated", "truncated", "collector_cutoff", "crashed", "on_road"]})
        if args.entity is not None:
            slots = np.flatnonzero(data["entity_ids"] == args.entity)
            if len(slots) != 1:
                parser.error(f"Unknown entity ID {args.entity}; available: {data['entity_ids']}")
            slot = int(slots[0])
            print(f"\nFOLLOW entity ID={args.entity}, fixed state slot={slot}")
            for frame in [t, t + 1]:
                print(f"frame={frame}, time={data['times'][frame]:.1f}s")
                print("  kinematic features:", data["entity_states"][frame, slot])
                rows = np.flatnonzero(data["observed_entity_ids"][frame] == args.entity)
                if len(rows):
                    row = int(rows[0])
                    print(f"  observed row={row}, features:", data["observations"][frame, row])
                else:
                    print("  absent from observation (range/selection limit), but exists in simulator")


if __name__ == "__main__":
    main()
