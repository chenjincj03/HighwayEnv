"""Inspect lesson-09 train CURRENT state/action coverage; no training or simulation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from step04_data import ROOT, INPUT_NAMES, load_split


def coverage(batch):
    x = batch["x"]
    # Predeclared coarse diagnostic: not a formal OOD or safety test.
    low_speed = x[:, 0] < 22.0
    strong_brake = x[:, 4] <= -0.6
    return dict(transitions=len(x), minimum=x.min(axis=0).tolist(), maximum=x.max(axis=0).tolist(),
                current_vx_below_22=int(low_speed.sum()), action_accel_at_most_minus_06=int(strong_brake.sum()),
                low_speed_AND_strong_brake=int((low_speed & strong_brake).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/step09/data"))
    parser.add_argument("--base", type=Path, default=Path("artifacts/step02/practice"))
    args = parser.parse_args()
    resolve = lambda p: (p if p.is_absolute() else ROOT / p).resolve()
    folder, base = map(resolve, [args.data, args.base])
    groups = [("original", base), ("narrow", folder / "narrow"), ("expanded", folder / "expanded")]
    reports = {}
    for name, path in groups:
        batch, manifest = load_split(path, "train")
        reports[name] = coverage(batch)
        print(name, json.dumps(reports[name]))
        if name == "expanded":
            records = {r["episode_id"]: r for r in manifest["episodes"]}
            selected = next(i for i, (eid, u) in enumerate(zip(batch["episode_id"], batch["actions"]))
                            if records[int(eid)].get("source") == "new_empty_road_probe" and u[0] == -1 and u[1] == 0)
            eid = int(batch["episode_id"][selected])
            r = records[eid]
            with np.load(path / r["file"], allow_pickle=False) as d:
                states = d["entity_states"][:, 0]
                heading = np.arctan2(states[:, 6], states[:, 5])
                speed = states[:, 3] * np.cos(heading) + states[:, 4] * np.sin(heading)
                print("\nExpanded low-speed braking example:", r["file"])
                print("state_count:", len(states), "action_count:", len(d["actions"]))
                print("speed_at_all_states_mps:", speed.tolist())
                print("vx_used_as_CURRENT:", states[:-1, 3].tolist())
                print("actions:", d["actions"].tolist())
    a, _ = load_split(folder / "narrow", "validation")
    b, _ = load_split(folder / "expanded", "validation")
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    print("\nCommon validation transitions:", len(a["x"]))
    print("Validation arrays identical: True")
    print("Input order:", INPUT_NAMES)
    print("No model training; no test payloads loaded.")


if __name__ == "__main__":
    main()
