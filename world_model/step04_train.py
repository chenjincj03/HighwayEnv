"""Train a small one-step ego residual MLP; no test-set fitting or evaluation."""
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
from torch import nn

from step04_data import ROOT, INPUT_NAMES, TARGET_NAMES, load_split, fit_scaler, normalize, decode_delta
from step03_baselines import predict_constant_velocity, predict_bicycle, errors, summarize


def make_model(hidden):
    return nn.Sequential(nn.Linear(6, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("artifacts/step02/practice"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/step04/practice"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.hidden < 1 or args.lr <= 0 or args.seed < 0:
        parser.error("Invalid epochs/hidden/lr/seed")
    folder = (args.data if args.data.is_absolute() else ROOT / args.data).resolve()
    output = (args.out if args.out.is_absolute() else ROOT / args.out).resolve()
    if not output.is_relative_to(ROOT):
        parser.error("Output must stay inside this repository")
    train, manifest = load_split(folder, "train")
    val, _ = load_split(folder, "validation")
    # Only TRAIN arrays are used to fit BOTH input and target statistics.
    scalers = dict(x=fit_scaler(train["x"]), y=fit_scaler(train["y"]))
    output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = make_model(args.hidden).cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()
    x_train = torch.from_numpy(normalize(train["x"], scalers["x"]))
    y_train = torch.from_numpy(normalize(train["y"], scalers["y"]))
    x_val = torch.from_numpy(normalize(val["x"], scalers["x"]))
    y_val = torch.from_numpy(normalize(val["y"], scalers["y"]))
    history, best_loss, best_epoch, best_weights = [], float("inf"), 0, None
    # Full batch: only 63 training transitions in this tutorial dataset.
    for epoch in range(args.epochs + 1):
        if epoch > 0:
            model.train()
            optimizer.zero_grad()
            prediction = model(x_train)
            loss = loss_fn(prediction, y_train)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            train_loss = float(loss_fn(model(x_train), y_train))
            validation_loss = float(loss_fn(model(x_val), y_val))
        if not np.isfinite([train_loss, validation_loss]).all():
            raise RuntimeError("Training produced nonfinite loss")
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=validation_loss))
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch == 0 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:3d} train_loss={train_loss:.6f} validation_loss={validation_loss:.6f}", flush=True)
    model.load_state_dict(best_weights)
    model.eval()
    rows, metrics = [], {}
    with torch.inference_mode():
        for split, batch in [("train", train), ("validation", val)]:
            scaled = model(torch.from_numpy(normalize(batch["x"], scalers["x"]))).numpy()
            predicted = decode_delta(scaled, batch["current"], scalers["y"])
            for i, current in enumerate(batch["current"]):
                forecasts = dict(
                    mlp=predicted[i],
                    constant_velocity=predict_constant_velocity(current, manifest["dt"]),
                    bicycle=predict_bicycle(current, batch["actions"][i], manifest["config"]),
                )
                for name, forecast in forecasts.items():
                    rows.append(dict(
                        split=split, model=name, episode_id=int(batch["episode_id"][i]),
                        step=int(batch["step"][i]), crashed=bool(batch["crashed"][i]),
                        x_pred=float(forecast[1]), y_pred=float(forecast[2]),
                        x_true=float(batch["target"][i, 1]), y_true=float(batch["target"][i, 2]),
                        **errors(forecast, batch["target"][i]),
                    ))
            metrics[split] = {}
            for name in ["mlp", "constant_velocity", "bicycle"]:
                selected = [r for r in rows if r["split"] == split and r["model"] == name]
                metrics[split][name] = dict(
                    all=summarize(selected),
                    noncollision=summarize([r for r in selected if not r["crashed"]]),
                    collision=summarize([r for r in selected if r["crashed"]]),
                )
                print(split, name, "all:", json.dumps(metrics[split][name]["all"]))
    torch.save(dict(model_state_dict=best_weights, hidden=args.hidden, input_dim=6, output_dim=6), output / "model.pt")
    (output / "scalers.json").write_text(json.dumps(scalers, indent=2), encoding="utf-8")
    for filename, data in [("history.csv", history), ("predictions.csv", rows)]:
        with (output / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    report = dict(
        task="0.2-second single-step ego residual regression", device="cpu",
        input_names=INPUT_NAMES, target_names=TARGET_NAMES,
        architecture=[6, args.hidden, args.hidden, 6], train_samples=len(train["x"]),
        validation_samples=len(val["x"]), best_epoch=best_epoch,
        selection_criterion="minimum validation MSE over 6 TRAIN-standardized target increments",
        best_validation_loss=best_loss, initial_validation_loss=history[0]["validation_loss"],
        optimizer="Adam", args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        data_manifest_sha256=hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest(),
        training_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
        test_payloads_loaded=False, metrics=metrics,
        limitations=["6 tutorial episodes are not a generalization benchmark.",
                     "Only ego inputs: background vehicles/collision interactions are unobserved by the model.",
                     "cos/sin outputs are unconstrained; no unit-circle projection or multi-step rollout yet.",
                     "Absolute x/y excluded: a local motion assumption, not a model of all road-dependent behavior.",
                     "All transitions retained, with collision and noncollision metrics also reported.",
                     "Validation selects the checkpoint; test is not evaluated."],
    )
    (output / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Best epoch:", best_epoch, "Saved to:", output)


if __name__ == "__main__":
    main()
