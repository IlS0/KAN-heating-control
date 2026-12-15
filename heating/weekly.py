"""Evaluate frozen heating policies on new weeks and ablate room-temperature feedback."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from .building import Building, DAY, DIGEST, STEP
from .evaluate import design, expression, TERMS
from .pilot import totals, write_csv
from .train import Policy, penalty


def episode(building, start, days, command):
    building.reset(start)
    rows = []
    for _ in range(days * DAY // STEP):
        action = None if command is None else command(building.state())
        rows.append(building.step(action))
    metrics = totals(rows)
    metrics["penalty"] = penalty(metrics)
    return rows, metrics


def best_constant(building, config, folder):
    scores = []
    for action in config["constant_candidates"]:
        score = 0.0
        for day in config["constant_validation_days"]:
            _, metrics = episode(building, day, config["constant_validation_duration_days"], lambda _: action)
            score += metrics["penalty"]
        scores.append(dict(modulation=action, validation_penalty=score))
    write_csv(folder / "validation.csv", scores)
    return min(scores, key=lambda row: (row["validation_penalty"], row["modulation"]))["modulation"]


def load_policy(source, kind, seed):
    policy = Policy(kind)
    weights = torch.load(source / "checkpoints" / f"{kind}-{seed}.pt", map_location="cpu", weights_only=True)
    policy.load_state_dict(weights)
    policy.eval()
    return policy


def frozen_formula(config, seed, source):
    weights = np.zeros(1 + len(TERMS))
    for index, value in config["formulas"][str(seed)].items():
        weights[int(index)] = value
    if expression(weights) not in (source / "formulas.md").read_text():
        raise ValueError(f"Coefficients do not match the published rule for seed {seed}")
    return lambda x: float((1 + np.tanh(design(x[None])[0] @ weights)) / 2)


def fixed_room(policy, state):
    observed = state.copy()
    observed[0] = 0.0  # x1 = (21 °C - 21 °C) / 3 K
    return policy.command(observed)


def run(folder):
    config = json.loads((folder / "config.json").read_text())
    ablation = "weekly_experiment" in config
    if ablation:
        reference = folder.parent / config["weekly_experiment"]
        config = json.loads((reference / "config.json").read_text())
    if config["model_sha256"] != DIGEST or config["warmup_pi_days"] != 1:
        raise ValueError("This runner expects the frozen BOPTEST case with one PI warmup day")
    source = folder.parent / config["source"]
    torch.set_num_threads(1)
    building = Building()
    try:
        controllers = []
        if ablation:
            for seed in config["seeds"]:
                controllers.append(("fixed_room", seed, partial(fixed_room, load_policy(source, "KAN", seed))))
        else:
            action = best_constant(building, config, folder)
            controllers = [("PI", None, None), ("constant", None, lambda _: action)]
            for seed in config["seeds"]:
                for kind in ("MLP", "KAN"):
                    controllers.append((kind, seed, load_policy(source, kind, seed).command))
                controllers.append(("formula", seed, frozen_formula(config, seed, source)))

        results = []
        for name, seed, command in controllers:
            for day in config["test_start_days"]:
                rows, metrics = episode(building, day, config["duration_days"], command)
                results.append(dict(controller=name, seed=seed, day=day, **metrics))
                write_csv(folder / f"{name}-{seed}-{day}.csv", rows)
            print(name, seed, flush=True)
        write_csv(folder / "weekly.csv", results)
    finally:
        building.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
