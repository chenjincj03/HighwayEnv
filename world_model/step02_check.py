"""Validate saved lesson-02 data without running the simulator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_dataset(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    seeds, episode_ids, filenames = set(), set(), set()
    counts = dict(train=0, validation=0, test=0)
    total = 0
    for record in manifest["episodes"]:
        filename = record["file"]
        path = (folder / filename).resolve()
        require(path.parent == folder.resolve(), "Episode path escapes dataset")
        require(filename not in filenames, "Duplicate episode file")
        filenames.add(filename)
        with np.load(path, allow_pickle=False) as data:
            seed, eid, split = int(data["seed"]), int(data["episode_id"]), str(data["split"])
            require(seed not in seeds and eid not in episode_ids, "Episode/seed reused across splits")
            require((seed, eid, split) == (record["seed"], record["episode_id"], record["split"]),
                    "Manifest identity mismatch")
            seeds.add(seed)
            episode_ids.add(eid)
            require(split in counts, "Unknown split")
            counts[split] += 1
            T = len(data["actions"])
            require(T > 0 and T == record["transitions"], "Transition count mismatch")
            states, obs, visible = data["entity_states"], data["observations"], data["observed_entity_ids"]
            ids = data["entity_ids"]
            require(states.shape == (T + 1, len(ids), 7), "State shape mismatch")
            require(np.array_equal(ids, np.arange(len(ids))), "Invalid episode-local IDs")
            require(obs.shape == (T + 1, manifest["config"]["observation"]["vehicles_count"], 7),
                    "Observation shape mismatch")
            require(visible.shape == obs.shape[:2], "Observed ID shape mismatch")
            require(np.all(visible[:, 0] == 0), "Ego ID changed")
            require(np.all((visible >= -1) & (visible < len(ids))), "Unknown observed ID")
            require(np.array_equal(visible >= 0, obs[:, :, 0] > 0.5), "Presence/ID mismatch")
            require(data["times"].shape == (T + 1,), "Time shape mismatch")
            require(np.allclose(np.diff(data["times"]), manifest["dt"]), "Invalid time interval")
            for key in ["actions", "requested_controls", "applied_controls_last_substep"]:
                require(data[key].shape == (T, 2), f"{key}: shape mismatch")
            for key in ["rewards", "terminated", "truncated", "collector_cutoff", "crashed", "on_road"]:
                require(data[key].shape == (T,), f"{key}: shape mismatch")
            for key in ["entity_states", "observations", "actions", "requested_controls", "rewards", "times"]:
                require(np.isfinite(data[key]).all(), f"{key}: nonfinite data")
            require(np.max(np.abs(data["actions"])) <= 1, "Action out of range")
            require(np.allclose(data["requested_controls"], data["actions"] * [3, 0.2]),
                    "Normalized/physical action mismatch")
            ending = data["terminated"] | data["truncated"] | data["collector_cutoff"]
            require(not np.any(ending[:-1]) and bool(ending[-1]), "Crossed or missing episode boundary")
            require(not np.any(data["collector_cutoff"] & (data["terminated"] | data["truncated"])),
                    "Collector cutoff must be separate from environment ending")
            require(np.array_equal(data["terminated"], data["crashed"] | ~data["on_road"]),
                    "Termination cause mismatch for this configuration")
            for t in range(T + 1):
                selected = visible[t][visible[t] >= 0]
                require(len(np.unique(selected)) == len(selected), "Entity duplicated in an observation")
                require(np.allclose(obs[t, visible[t] >= 0], states[t, selected], atol=1e-4, rtol=1e-6),
                        "Observation row matched to wrong persistent entity")
            total += T
    require(all(counts.values()), "Each split must contain at least one episode")
    require(filenames == {p.name for p in folder.glob("episode_*.npz")}, "Unlisted/missing episode")
    return dict(episodes=len(episode_ids), transitions=total, split_counts=counts,
                episode_boundaries_valid=True, entity_alignment_valid=True,
                times_and_actions_valid=True, split_seeds_disjoint=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(validate_dataset(parser.parse_args().folder), indent=2))
