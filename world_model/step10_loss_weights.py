"""Fixed-update paired ablation of physical output-error weighting.

All cells train afresh for exactly 300 updates. No checkpoint selection, no
scene evaluation. Dataset-specific input/output scaling stays unchanged.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
import numpy as np
import torch
from torch.nn import functional as F
from step04_data import ROOT, load_split, fit_scaler, normalize, decode_delta
from step04_train import make_model
from step03_baselines import errors, summarize
from step07_learned_mpc import sha

ARMS, LOSSES, SEEDS = ["narrow", "expanded"], ["native", "common_reference"], [0, 1, 2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def objective(prediction, target, own_std, reference_std, kind):
    if kind == "native":
        return F.mse_loss(prediction, target)
    if kind != "common_reference":
        raise ValueError(kind)
    # Means cancel. Preserve the model's own z representation, reweight errors.
    return (((prediction - target) * own_std / reference_std) ** 2).mean()


def prepare(folder):
    reference, _ = load_split(ROOT / "artifacts/step02/practice", "train")
    reference_scale = fit_scaler(reference["y"])
    frozen = {}
    for data in [ROOT / "artifacts/step02/practice", *[ROOT / "artifacts/step09/data" / a for a in ARMS]]:
        manifest = read(data / "manifest.json")
        paths = [data / "manifest.json", *[data / r["file"] for r in manifest["episodes"]
                                           if r["split"] == "train" or (data.name != "practice" and r["split"] == "validation")]]
        frozen.update({str(p.relative_to(ROOT)): sha(p) for p in paths})
    for seed in SEEDS:
        for arm in ARMS:
            model = ROOT / "artifacts/step09/models" / arm if seed == 0 else ROOT / f"artifacts/step10/training_seeds/models/seed{seed}" / arm
            for filename in ["history.csv", "model.pt", "scalers.json", "metrics.json"]:
                path = model / filename
                frozen[str(path.relative_to(ROOT))] = sha(path)
    for name in ["step10_loss_weights.py", "step04_data.py", "step04_train.py", "step03_baselines.py",
                 "step06_mpc.py", "step07_learned_mpc.py"]:
        path = ROOT / "world_model" / name
        frozen[str(path.relative_to(ROOT))] = sha(path)
    p = dict(role="development mechanism probe: change loss weights at fixed 300 updates",
             arms=ARMS, losses=LOSSES, seeds=SEEDS, training_runs=12,
             hidden=32, updates=300, lr=0.001, device="cpu", checkpoint_selection="none; fixed final update 300",
             reference_source="original 63 TRAIN transitions; no validation used for reference fitting",
             common_reference_std=reference_scale["std"], reference_train_samples=len(reference["x"]),
             data_root="artifacts/step09/data", frozen_hashes=frozen,
             versions=dict(python=sys.version, numpy=np.__version__, torch=torch.__version__),
             limitations=["All 12 cells retrained; older best-validation checkpoints are not used as fixed-epoch controls.",
                          "Only loss weighting differs within an arm/seed pair; X/Y scalers and raw initialization are identical.",
                          "The reference weights come from the old training distribution, not a unique or neutral choice.",
                          "Effect at one update budget does not establish asymptotic optima or a unique cause of older results.",
                          "Same known development validation, 3 initialization seeds; no new generalization or closed-loop result."])
    folder.mkdir(parents=True, exist_ok=False)
    write(folder / "protocol.json", p)
    (folder / "protocol.sha256").write_text(sha(folder / "protocol.json") + "\n", encoding="utf-8")
    print("Prepared: 2 data arms x 2 loss choices x 3 seeds = 12 new fixed-epoch training runs.")


def check_frozen(p):
    for relative, expected in p["frozen_hashes"].items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Frozen file changed: {relative}")


def init_hash(model):
    h = hashlib.sha256()
    for name, parameter in model.state_dict().items():
        h.update(name.encode())
        h.update(parameter.detach().numpy().tobytes())
    return h.hexdigest()


def run(folder):
    p = read(folder / "protocol.json")
    seal = (folder / "protocol.sha256").read_text().strip()
    assert sha(folder / "protocol.json") == seal
    check_frozen(p)
    assert p["versions"] == dict(python=sys.version, numpy=np.__version__, torch=torch.__version__)
    with (folder / "RUN_STARTED.json").open("x", encoding="utf-8") as f:
        json.dump(dict(protocol_sha256=seal), f)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    batches = {arm: load_split(ROOT / p["data_root"] / arm, "train")[0] for arm in ARMS}
    val, manifest = load_split(ROOT / p["data_root"] / "narrow", "validation")
    other, _ = load_split(ROOT / p["data_root"] / "expanded", "validation")
    for key in val:
        np.testing.assert_array_equal(val[key], other[key])
    by_id = {r["episode_id"]: r for r in manifest["episodes"]}
    old = np.array([by_id[int(eid)]["source"] == "original_lesson02" for eid in val["episode_id"]])
    summaries, predictions, histories, cells = [], [], [], []
    for seed in SEEDS:
        for arm in ARMS:
            train = batches[arm]
            scales = dict(x=fit_scaler(train["x"]), y=fit_scaler(train["y"]))
            x = torch.from_numpy(normalize(train["x"], scales["x"]))
            y = torch.from_numpy(normalize(train["y"], scales["y"]))
            own_std = torch.tensor(scales["y"]["std"], dtype=torch.float32)
            ref_std = torch.tensor(p["common_reference_std"], dtype=torch.float32)
            for kind in LOSSES:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                model = make_model(p["hidden"]).cpu()
                initial_sha = init_hash(model)
                optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])
                for epoch in range(p["updates"] + 1):
                    if epoch:
                        model.train()
                        optimizer.zero_grad()
                        loss = objective(model(x), y, own_std, ref_std, kind)
                        assert torch.isfinite(loss)
                        loss.backward()
                        optimizer.step()
                    if epoch % 50 == 0:
                        model.eval()
                        with torch.inference_mode():
                            z = model(x)
                            histories.append(dict(seed=seed, arm=arm, loss=kind, epoch=epoch,
                               train_native_mse=float(objective(z, y, own_std, ref_std, "native")),
                               train_common_reference_mse=float(objective(z, y, own_std, ref_std, "common_reference"))))
                if kind == "native":
                    prior = ROOT / "artifacts/step09/models" / arm if seed == 0 else ROOT / f"artifacts/step10/training_seeds/models/seed{seed}" / arm
                    with (prior / "history.csv").open(encoding="utf-8") as f:
                        last = list(csv.DictReader(f))[-1]
                    assert int(last["epoch"]) == 300
                    np.testing.assert_allclose(histories[-1]["train_native_mse"], float(last["train_loss"]), rtol=1e-6, atol=1e-9)
                model.eval()
                with torch.inference_mode():
                    z = model(torch.from_numpy(normalize(val["x"], scales["x"]))).numpy()
                predicted = decode_delta(z, val["current"], scales["y"])
                assert np.isfinite(predicted).all()
                rows = [dict(seed=seed, arm=arm, loss=kind, episode_id=int(val["episode_id"][i]),
                             step=int(val["step"][i]), domain="old" if old[i] else "new",
                             x_pred=float(predicted[i, 1]), y_pred=float(predicted[i, 2]),
                             x_true=float(target[1]), y_true=float(target[2]), **errors(predicted[i], target))
                        for i, target in enumerate(val["target"])]
                predictions.extend(rows)
                for domain in ["old", "new"]:
                    summaries.append(dict(seed=seed, arm=arm, loss=kind, domain=domain,
                                          **summarize([r for r in rows if r["domain"] == domain])))
                output = folder / "models" / f"seed{seed}" / arm / kind
                output.mkdir(parents=True)
                torch.save(dict(model_state_dict=model.state_dict(), hidden=p["hidden"], input_dim=6, output_dim=6), output / "model.pt")
                write(output / "scalers.json", scales)
                cell = dict(seed=seed, arm=arm, loss=kind, checkpoint_epoch=300, initial_weights_sha256=initial_sha,
                            physical_loss_weights=(1 / np.square(scales["y"]["std"] if kind == "native" else p["common_reference_std"])).tolist(),
                            final_model_sha256=sha(output / "model.pt"), scalers_sha256=sha(output / "scalers.json"))
                cells.append(cell)
                write(output / "run.json", cell)
                print(f"{len(cells)}/12 seed={seed} {arm} {kind} fixed epoch=300", flush=True)
    for seed in SEEDS:
        assert len({c["initial_weights_sha256"] for c in cells if c["seed"] == seed}) == 1
    for seed in SEEDS:
        for arm in ARMS:
            selected = [c for c in cells if c["seed"] == seed and c["arm"] == arm]
            assert selected[0]["scalers_sha256"] == selected[1]["scalers_sha256"]
    gaps = []
    for seed in SEEDS:
        for domain in ["old", "new"]:
            for kind in LOSSES:
                a = next(r for r in summaries if (r["seed"], r["domain"], r["loss"], r["arm"]) == (seed, domain, kind, "narrow"))
                b = next(r for r in summaries if (r["seed"], r["domain"], r["loss"], r["arm"]) == (seed, domain, kind, "expanded"))
                gaps.append(dict(seed=seed, domain=domain, loss=kind,
                                 expanded_minus_narrow_position_m=b["mean_position_error_m"] - a["mean_position_error_m"]))
    check_frozen(p)
    assert sha(folder / "protocol.json") == seal
    csv_write(folder / "per_seed.csv", summaries)
    csv_write(folder / "predictions.csv", predictions)
    csv_write(folder / "history.csv", histories)
    write(folder / "metrics.json", dict(protocol_sha256=seal, per_seed=summaries, cells=cells, position_gaps=gaps,
          paired_initial_weights_identical=True, within_arm_scalers_identical=True,
          native_final_train_loss_matches_prior_history=True, frozen_inputs_unchanged=True,
          fixed_checkpoint_epoch=300, validation_used_for_selection=False, test_payloads_loaded=False, closed_loop_episodes=0))
    inspect(folder)


def inspect(folder):
    m = read(folder / "metrics.json")
    assert sha(folder / "protocol.json") == m["protocol_sha256"]
    print("seed arm loss domain position_m velocity_mps heading_rad")
    for r in m["per_seed"]:
        print(r["seed"], r["arm"], r["loss"], r["domain"],
              *(f"{r[k]:.6f}" for k in ["mean_position_error_m", "mean_velocity_error_mps", "mean_heading_error_rad"]))
    print("All cells fixed to update300; no validation checkpoint selection or new closed-loop tests.")
    print("Saved to", folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "run", "inspect"], default="prepare")
    parser.add_argument("--out", type=Path, default=Path("artifacts/step10/loss_weights"))
    args = parser.parse_args()
    folder = (args.out if args.out.is_absolute() else ROOT / args.out).resolve()
    if not folder.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    dict(prepare=prepare, run=run, inspect=inspect)[args.stage](folder)
