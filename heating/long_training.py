"""Extend PPO with recoverable optimizer and random-generator state."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from .building import Building
from .pilot import write_csv
from .train import Policy, PROTOCOL, training_checks
from .weekly import episode


def save_state(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run(folder, seed, training_limit=None):
    config = json.loads((folder / "config.json").read_text())
    source = folder.parent / config["source"]
    if json.loads((source / "config.json").read_text()) != PROTOCOL:
        raise ValueError("Original training configuration changed")
    kind = config["architecture"]
    budget = config["episode_budget"]
    limit = budget if training_limit is None else training_limit
    if not 0 < limit <= budget or limit % config["validation_every"]:
        raise ValueError("The training limit must end at a scheduled validation")
    torch.set_num_threads(1)
    directory = folder / "checkpoints"
    directory.mkdir(exist_ok=True)
    path = directory / f"resume-{kind}-{seed}.pt"
    resume = torch.load(path, weights_only=True) if path.exists() else None
    if resume and resume["config"] != config:
        raise ValueError("Checkpoint belongs to a different experiment")
    history = resume["history"] if resume else []
    best = resume["best"] if resume else None
    reference = resume["reference"] if resume else None
    source_log = source / f"validation-{kind}-{seed}.csv"
    if source_log.is_file():
        with source_log.open() as stream:
            pilot = {int(r["episode"]): float(r["validation_penalty"]) for r in csv.DictReader(stream)}
    else:
        pilot = {}
    building = Building()
    try:
        for row, policy, optimizer, rng in training_checks(
                building, kind, seed, limit, resume=resume, validation_every=config["validation_every"]):
            n, score = row["episode"], row["validation_penalty"]
            if n in pilot:
                np.testing.assert_allclose(score, pilot[n], rtol=1e-6, atol=1e-6)
            if best is None or score < best["score"]:
                best = dict(episode=n, score=score, policy=deepcopy(policy.state_dict()))
            if n == config["reference_budget"]:
                reference = best
            history.append(row)
            save_state(path, dict(config=config, episode=n, policy=policy.state_dict(), optimizer=optimizer.state_dict(),
                                  weather_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                                  history=history, reference=reference, best=best))
            write_csv(folder / f"validation-{kind}-{seed}.csv", history)
            print(seed, n, round(score, 2), flush=True)
        if limit != budget:
            return
        write_csv(folder / f"validation-{kind}-{seed}.csv", history)
        results = []
        policy = Policy(kind)
        for label, model in (("pilot", reference), ("extended", best)):
            policy.load_state_dict(model["policy"])
            for day in config["test_start_days"]:
                _, metrics = episode(building, day, config["test_duration_days"], policy.command)
                results.append(dict(budget=label, selected_episode=model["episode"], seed=seed, day=day, **metrics))
        write_csv(folder / f"test-{seed}.csv", results)
    finally:
        building.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=PROTOCOL["seeds"])
    parser.add_argument("--training-limit", type=int, help="Pause at a validation episode; rerun to resume.")
    args = parser.parse_args()
    run(args.folder, args.seed, args.training_limit)
