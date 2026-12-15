"""PI demonstrations, actor pretraining and paired closed-loop KAN evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .building import Building, DAY, DIGEST, STEP
from .evaluate import design, expression, simplify
from .pilot import write_csv
from .train import Policy, PROTOCOL, evaluate, train
from .weekly import episode, load_policy


def validate_design(folder, cfg):
    source = folder.parent / cfg["source"]
    if json.loads((source / "config.json").read_text()) != PROTOCOL or cfg["model_sha256"] != DIGEST:
        raise ValueError("Source model or training protocol mismatch")
    used = set()
    for experiment in cfg["prior_weather_experiments"]:
        earlier = json.loads((folder.parent / experiment / "config.json").read_text())
        if "train_days" in earlier:
            starts = earlier["train_days"] + earlier["validation_days"] + earlier["test_days"]
            duration = earlier["steps"] * STEP // DAY
        elif "test_start_days" in earlier and "duration_days" in earlier:
            starts, duration = earlier["test_start_days"], earlier["duration_days"]
        elif "start_day" in earlier:
            starts, duration = [earlier["start_day"]], earlier["duration_days"]
        else:
            continue
        for start in starts:
            used.update(range(start - 1, start + duration))
    for day in cfg["test_start_days"]:
        window = set(range(day - 1, day + cfg["test_duration_days"]))
        if used.intersection(window):
            raise ValueError(f"Overlap with test week {day} including warmup")
        used.update(window)


def demonstrations(building, folder):
    arrays = {}
    for split, days in (("train", PROTOCOL["train_days"]), ("validation", PROTOCOL["validation_days"])):
        states, targets = [], []
        for day in days:
            building.reset(day)
            for _ in range(PROTOCOL["steps"]):
                states.append(building.state())
                targets.append(building.step()["modulation"])
        arrays[split + "_x"] = np.asarray(states, dtype=np.float32)
        arrays[split + "_y"] = np.asarray(targets, dtype=np.float32)
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez(folder / "pi-demonstrations.npz", **arrays)


def fit(folder, settings, device):
    torch.manual_seed(settings["seed"])
    actor = Policy("KAN").actor.to(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=settings["lr"])
    with np.load(folder / "pi-demonstrations.npz") as data:
        x = torch.from_numpy(data["train_x"]).to(device)
        y = torch.from_numpy(data["train_y"]).to(device)
        for _ in range(settings["epochs"]):
            loss = torch.mean(((1 + actor(x).tanh()) / 2 - y).square())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        actor.cpu()
        diagnostics = {}
        for split in ("train", "validation"):
            x = data[split + "_x"]
            y = data[split + "_y"]
            with torch.no_grad():
                predicted = (1 + actor(torch.from_numpy(x)).tanh().numpy()) / 2
            diagnostics[split] = dict(rows=len(y), imitation_rmse=float(np.sqrt(np.mean((predicted-y)**2))),
                                      persistence_rmse=float(np.sqrt(np.mean(((1+x[:, 2])/2-y)**2))))
    diagnostics["device"] = torch.cuda.get_device_name(device) if device.startswith("cuda") else "cpu"
    torch.save(actor.state_dict(), folder / "checkpoints" / "imitation.pt")
    (folder / "fit.json").write_text(json.dumps(diagnostics, indent=2))
    print(diagnostics, flush=True)


def imitation_weights(folder):
    return torch.load(folder / "checkpoints" / "imitation.pt", map_location="cpu", weights_only=True)


def run_test(building, folder, cfg, seed):
    controllers = {}
    formula_text = None
    if seed is None:
        copied = Policy("KAN")
        copied.actor.load_state_dict(imitation_weights(folder))
        controllers.update(PI=None, hold=lambda x: (1 + float(x[2])) / 2, BC=copied.command)
    else:
        direct = load_policy(folder.parent / cfg["source"], "KAN", seed)
        warm = load_policy(folder, "KAN", seed)
        # Extract on the same training/validation days as the original pilot.
        train_x = np.concatenate([evaluate(building, d, warm.command)[0] for d in PROTOCOL["train_days"][:3]])
        val_x = np.concatenate([evaluate(building, d, warm.command)[0] for d in PROTOCOL["validation_days"]])
        weights, errors = simplify(warm, train_x, val_x)
        formula_text = dict(expression=expression(weights), **errors)
        def rule(state):
            return float((1 + np.tanh(design(state[None])[0] @ weights)) / 2)
        controllers.update(direct=direct.command, warm=warm.command, formula=rule)
    summary = []
    for name, command in controllers.items():
        for day in cfg["test_start_days"]:
            rows, metrics = episode(building, day, cfg["test_duration_days"], command)
            metrics.update({key: sum(row[key] for row in rows) for key in ("overheating_kh", "underheating_kh")})
            np.testing.assert_allclose(metrics["discomfort_kh"], metrics["overheating_kh"]+metrics["underheating_kh"])
            record = dict(controller=name, seed=seed, day=day, **metrics)
            record["peak_c"] = max(row["zone_c"] for row in rows)
            summary.append(record)
            write_csv(folder / f"trace-{name}-{seed}-{day}.csv", rows)
    write_csv(folder / f"results-{seed}.csv", summary)
    if formula_text:
        (folder / f"rule-{seed}.json").write_text(json.dumps(formula_text))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("stage", choices=("demos", "fit", "train", "test"))
    parser.add_argument("--seed", type=int, choices=PROTOCOL["seeds"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    cfg = json.loads((args.folder / "config.json").read_text())
    validate_design(args.folder, cfg)
    torch.set_num_threads(1)
    (args.folder / "checkpoints").mkdir(exist_ok=True)
    if args.stage == "fit":
        fit(args.folder, cfg["imitation"], args.device)
        return
    if args.stage == "train" and args.seed is None:
        parser.error("--seed required to train PPO")
    building = Building()
    try:
        if args.stage == "demos":
            demonstrations(building, args.folder)
        elif args.stage == "train":
            train(building, args.folder, "KAN", args.seed, initial_actor=imitation_weights(args.folder))
        else:
            run_test(building, args.folder, cfg, args.seed)
    finally:
        building.close()


if __name__ == "__main__":
    main()
