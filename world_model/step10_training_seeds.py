"""Predeclared paired training-seed repetitions on fixed development data.

Reuses seed-0 models, trains seeds 1/2 from scratch, evaluates identical true
CURRENT/action queries. Does not run the simulator or use holdout outcomes.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
from step03_baselines import errors, summarize
from step04_data import ROOT, load_split, fit_scaler
from step07_learned_mpc import FrozenMLP, sha

ARMS = ["narrow", "expanded"]
SEEDS = [0, 1, 2]
METRICS = ["mean_position_error_m", "mean_velocity_error_mps", "mean_heading_error_rad"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(folder):
    frozen = {}
    for arm in ARMS:
        data = ROOT / "artifacts/step09/data" / arm
        manifest = read(data / "manifest.json")
        paths = [data / "manifest.json", *[data / r["file"] for r in manifest["episodes"]
                                           if r["split"] in ["train", "validation"]]]
        paths += [ROOT / "artifacts/step09/models" / arm / f for f in ["model.pt", "scalers.json", "metrics.json"]]
        frozen.update({str(p.relative_to(ROOT)): sha(p) for p in paths})
    for name in ["step10_training_seeds.py", "step03_baselines.py", "step04_data.py", "step04_train.py",
                 "step06_mpc.py", "step07_learned_mpc.py"]:
        path = ROOT / "world_model" / name
        frozen[str(path.relative_to(ROOT))] = sha(path)
    p = dict(
        role="paired training-initialization stability on FIXED development validation",
        arms=ARMS, training_seeds=SEEDS, reuse_seed0=True, new_training_runs=4,
        data_root="artifacts/step09/data", seed0_root="artifacts/step09/models",
        architecture=[6, 32, 32, 6], updates=300, lr=0.001, device="cpu",
        checkpoint_selection="minimum own TRAIN-standardized validation MSE within each run",
        comparison="physical-unit errors on identical validation CURRENT/action pairs; no best-seed selection",
        domains=["original_validation", "new_validation", "new_low_speed_strong_brake"],
        tie_tolerance=1e-12, frozen_hashes=frozen,
        versions=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__),
        limitations=["Full-batch deterministic MLP without dropout: training seed mainly changes weight initialization.",
                     "Same seed pairs the raw network initialization, not the physical input/output function under different scalers.",
                     "Three seeds are a small stability check; no significance or universal robustness claim.",
                     "Same validation data selects checkpoints; this is NOT a new independent test.",
                     "No new scene, data split, hyperparameter search, or closed-loop evaluation in this experiment.",
                     "Coverage and train-fitted loss weights still change together; this does not identify the degradation mechanism."])
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "protocol.json", p)
    (folder / "protocol.sha256").write_text(sha(folder / "protocol.json") + "\n", encoding="utf-8")
    print("Prepared: seeds 0/1/2; 4 new CPU training runs; seed0 reused; no training yet.")


def check_frozen(p):
    for name, expected in p["frozen_hashes"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(f"Frozen evidence changed: {name}")


def run(folder):
    p = read(folder / "protocol.json")
    seal = (folder / "protocol.sha256").read_text().strip()
    if sha(folder / "protocol.json") != seal:
        raise ValueError("Protocol changed after preparation")
    check_frozen(p)
    if p["versions"] != dict(python=sys.version, numpy=np.__version__, torch=torch.__version__):
        raise ValueError("Runtime changed")
    with (folder / "RUN_STARTED.json").open("x", encoding="utf-8") as f:
        json.dump(dict(protocol_sha256=seal), f)
    logs = folder / "logs"
    logs.mkdir()
    for seed in p["training_seeds"]:
        if seed == 0:
            continue
        for arm in p["arms"]:
            destination = folder / "models" / f"seed{seed}" / arm
            with (logs / f"seed{seed}_{arm}.txt").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-B", str(ROOT / "world_model/step04_train.py"),
                                "--data", str(ROOT / p["data_root"] / arm), "--out", str(destination),
                                "--epochs", str(p["updates"]), "--hidden", "32", "--lr", str(p["lr"]),
                                "--seed", str(seed)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            print(f"Trained seed={seed} arm={arm}", flush=True)
    torch.set_num_threads(1)
    val, manifest = load_split(ROOT / p["data_root"] / "narrow", "validation")
    other, _ = load_split(ROOT / p["data_root"] / "expanded", "validation")
    for field in val:
        np.testing.assert_array_equal(val[field], other[field])
    by_id = {r["episode_id"]: r for r in manifest["episodes"]}
    is_old = np.array([by_id[int(eid)]["source"] == "original_lesson02" for eid in val["episode_id"]])
    masks = dict(original_validation=is_old, new_validation=~is_old,
                 new_low_speed_strong_brake=(~is_old) & (val["x"][:, 0] < 22) & (val["actions"][:, 0] <= -0.6))
    details, summaries, model_hashes = [], [], {}
    for seed in p["training_seeds"]:
        for arm in p["arms"]:
            path = ROOT / p["seed0_root"] / arm if seed == 0 else folder / "models" / f"seed{seed}" / arm
            report = read(path / "metrics.json")
            assert report["args"]["seed"] == seed and report["architecture"] == p["architecture"]
            assert report["args"]["epochs"] == p["updates"] and report["args"]["lr"] == p["lr"]
            assert report["data_manifest_sha256"] == sha(ROOT / p["data_root"] / arm / "manifest.json")
            assert report["training_script_sha256"] == sha(ROOT / "world_model/step04_train.py")
            assert report["train_samples"] == 438 and report["validation_samples"] == 205
            train, _ = load_split(ROOT / p["data_root"] / arm, "train")
            scales = read(path / "scalers.json")
            for field in ["x", "y"]:
                expected = fit_scaler(train[field])
                for key in expected:
                    np.testing.assert_array_equal(scales[field][key], expected[key])
            predictor = FrozenMLP(path)
            model_hashes[f"seed{seed}/{arm}"] = {f: sha(path / f) for f in ["model.pt", "scalers.json", "metrics.json"]}
            rows = []
            for i, (current, action, target) in enumerate(zip(val["current"], val["actions"], val["target"])):
                predicted = predictor(current, action, manifest["config"])
                assert np.isfinite(predicted).all()
                rows.append(dict(training_seed=seed, arm=arm, episode_id=int(val["episode_id"][i]),
                                 step=int(val["step"][i]), domain="original_validation" if is_old[i] else "new_validation",
                                 x_pred=float(predicted[1]), y_pred=float(predicted[2]),
                                 x_true=float(target[1]), y_true=float(target[2]), **errors(predicted, target)))
            details.extend(rows)
            for domain, mask in masks.items():
                result = summarize([r for r, selected in zip(rows, mask) if selected])
                summaries.append(dict(training_seed=seed, arm=arm, domain=domain, best_epoch=report["best_epoch"], **result))
            for key, expected in report["metrics"]["validation"]["mlp"]["all"].items():
                np.testing.assert_allclose(summarize(rows)[key], expected, rtol=1e-6, atol=1e-10)
    stats, pairs = [], []
    for domain in p["domains"]:
        for metric in METRICS:
            for arm in p["arms"]:
                values = [r[metric] for r in summaries if r["arm"] == arm and r["domain"] == domain]
                stats.append(dict(arm=arm, domain=domain, metric=metric, seeds=len(values),
                                  mean=float(np.mean(values)), sample_std=float(np.std(values, ddof=1))))
            differences = []
            for seed in p["training_seeds"]:
                a = next(r for r in summaries if r["training_seed"] == seed and r["arm"] == "narrow" and r["domain"] == domain)
                b = next(r for r in summaries if r["training_seed"] == seed and r["arm"] == "expanded" and r["domain"] == domain)
                differences.append(b[metric] - a[metric])
            eps = p["tie_tolerance"]
            pairs.append(dict(domain=domain, metric=metric, expanded_minus_narrow=differences,
                              expanded_better_seeds=sum(d < -eps for d in differences),
                              ties=sum(abs(d) <= eps for d in differences),
                              expanded_worse_seeds=sum(d > eps for d in differences)))
    check_frozen(p)
    assert sha(folder / "protocol.json") == seal
    csv_write(folder / "predictions.csv", details)
    csv_write(folder / "per_seed.csv", summaries)
    csv_write(folder / "across_seeds.csv", stats)
    write(folder / "metrics.json", dict(protocol_sha256=seal, per_seed=summaries, across_seeds=stats,
          paired_differences=pairs, models=model_hashes, frozen_inputs_unchanged=True, common_validation_identical=True,
          scaler_statistics_match_train=True, new_training_runs=4, total_training_seeds=3,
          std_definition="sample SD of three seed-wise mean errors; not standard error or confidence interval",
          closed_loop_episodes=0, test_payloads_loaded=False))
    inspect(folder)


def inspect(folder):
    r = read(folder / "metrics.json")
    assert sha(folder / "protocol.json") == r["protocol_sha256"]
    print("seed arm      domain                   position_m velocity_mps heading_rad best_epoch")
    for row in r["per_seed"]:
        if row["domain"] != "new_low_speed_strong_brake":
            print(f"{row['training_seed']:4d} {row['arm']:8s} {row['domain']:24s} {row['mean_position_error_m']:.6f} "
                  f"{row['mean_velocity_error_mps']:.6f} {row['mean_heading_error_rad']:.6f} {row['best_epoch']}")
    print("\nPaired direction counts: expanded better / tied / worse")
    for row in r["paired_differences"]:
        if row["domain"] != "new_low_speed_strong_brake":
            print(row["domain"], row["metric"], row["expanded_better_seeds"], row["ties"], row["expanded_worse_seeds"])
    print("Three initialization seeds on the SAME development validation; no new closed-loop or generalization evidence.")
    print("Saved to", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "run", "inspect"], default="prepare")
    parser.add_argument("--out", type=Path, default=Path("artifacts/step10/training_seeds"))
    args = parser.parse_args()
    folder = (args.out if args.out.is_absolute() else ROOT / args.out).resolve()
    if not folder.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    dict(prepare=prepare, run=run, inspect=inspect)[args.stage](folder)
