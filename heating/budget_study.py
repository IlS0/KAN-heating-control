"""Extend the original simulator runs from their last checkpoint, keeping both budgets intact."""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .architecture_study import config, load, make_actor, policy_for
from .building import Building
from .long_training import save_state
from .paired_rl import files
from .paired_rl_test import convert, formula_entry, test_weeks
from .pilot import write_csv
from .train import Policy, PROTOCOL, evaluate, training_checks


def run(job):
    folder, name, seed = job
    settings = config(folder)
    source = folder.parent / settings["source"]
    previous = config(source)
    directory, origin = files(source, name, seed)
    arm = None if name == "MLP" else config(directory)
    path = folder / "checkpoints" / f"{name}-{seed}.pt"
    initial = load(origin)
    if initial["episode"] != settings["start"] or initial["config"] != (arm or name):
        raise ValueError(f"Unexpected source checkpoint {origin}")
    state = load(path) if path.exists() else initial
    history = list(state["history"])
    best = state["best"]
    building = Building()
    try:
        for row, policy, optimizer, rng in training_checks(
            building, "KAN" if arm else "MLP", seed, settings["end"], resume=state,
            validation_every=settings["validation_every"], actor_factory=(lambda: make_actor(arm, seed)) if arm else None
        ):
            score = row["validation_penalty"]
            if not np.isfinite(score):
                raise ValueError(f"Nonfinite validation for {name} seed {seed}")
            history.append(row)
            if score < best["score"]:
                best = dict(episode=row["episode"], score=score, policy=deepcopy(policy.state_dict()))
            state = dict(episode=row["episode"], history=history, policy=policy.state_dict(), best=best,
                         optimizer=optimizer.state_dict(), weather_rng=rng.bit_generator.state,
                         torch_rng=torch.get_rng_state())
            save_state(path, state)
            if row["episode"] % 128 == 0:
                print(name, seed, row["episode"], flush=True)
        if state["episode"] != settings["end"]:
            raise ValueError("Incomplete continuation")
        write_csv(folder / f"validation-{name}-{seed}.csv", history)
        policy = policy_for(arm, seed) if arm else Policy("MLP")
        policy.eval()
        rows = []
        for budget, checkpoint in [(settings["start"], initial), (settings["end"], state)]:
            for label, saved in [("last", checkpoint), ("best", checkpoint["best"])]:
                policy.load_state_dict(saved["policy"])
                rows.extend(test_weeks(building, previous, settings["test_group"], label, seed, budget, policy.command))
            if arm and budget == settings["end"]:
                states = np.concatenate([evaluate(building, d, policy.command)[0] for d in PROTOCOL["validation_days"]])
                with torch.no_grad():
                    targets = (1 + policy.actor(torch.from_numpy(states)).tanh().numpy()) / 2
                convert(policy.actor, previous["symbolic"])
                rule, detail = formula_entry(policy.actor, states, targets)
                detail["episode"] = checkpoint["best"]["episode"]
                (folder / f"formula-{name}-{seed}.json").write_text(json.dumps(detail))
                rows.extend(test_weeks(building, previous, settings["test_group"], "formula", seed, budget, rule))
        write_csv(folder / f"test-{name}-{seed}.csv", rows)
        print("finished", name, seed, flush=True)
    finally:
        building.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    cfg = config(args.folder)
    (args.folder / "checkpoints").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    jobs = [(args.folder, n, s) for n in cfg["actors"] for s in cfg["seeds"]]
    with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(run, jobs))
