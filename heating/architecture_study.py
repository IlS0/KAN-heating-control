"""Screen KAN architectures with paired PPO runs and extend selected seeds."""
import argparse
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .architectures import SplineNetwork
from .building import Building
from .long_training import save_state
from .pilot import write_csv
from .train import Policy, PROTOCOL, training_checks

REFERENCE = "4-1_k5"


def config(folder):
    return json.loads((folder / "config.json").read_text())


def archive(folder, name, seed):
    study = config(folder)
    if name == REFERENCE:
        return folder.parent / study["reference_run"] / "checkpoints" / f"resume-KAN-{seed}.pt"
    return folder.parent / study["variants"][name] / "checkpoints" / f"resume-KAN-{seed}.pt"


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def parameters(arm):
    return sum(i * o * arm["knots"] + o for i, o in zip(arm["widths"], arm["widths"][1:]))


def make_actor(arm, seed):
    if "library" in arm:
        from .library_actors import LibraryActor
        return LibraryActor(arm, seed)
    return SplineNetwork(arm["widths"], arm["knots"])


def policy_for(arm, seed=1):
    policy = Policy("KAN")
    if arm["name"] != REFERENCE:
        policy.actor = make_actor(arm, seed)
    return policy


def train_seed(job):
    folder, name, seed, budget = job
    study = config(folder)
    arm_dir = folder.parent / study["variants"][name]
    arm = config(arm_dir)
    path = archive(folder, name, seed)
    state = load(path) if path.exists() else None
    if name == REFERENCE:
        if state is None or state["episode"] < budget:
            raise RuntimeError("Reproduce reference_run with heating.long_training first")
        return
    if state and state["config"] != arm:
        raise ValueError(f"Checkpoint mismatch: {path}")
    if state and state["episode"] >= budget:
        return
    torch.set_num_threads(1)
    path.parent.mkdir(exist_ok=True)
    history = state["history"] if state else []
    best = state["best"] if state else None
    building = Building()
    try:
        for row, policy, optimizer, rng in training_checks(
                building, "KAN", seed, budget, resume=state, validation_every=study["validation_every"],
                actor_factory=lambda: make_actor(arm, seed)):
            score = row["validation_penalty"]
            if best is None or score < best["score"]:
                best = dict(episode=row["episode"], score=score, policy=deepcopy(policy.state_dict()))
            history.append(row)
            save_state(path, dict(config=arm, episode=row["episode"], policy=policy.state_dict(),
                                  optimizer=optimizer.state_dict(), weather_rng=rng.bit_generator.state,
                                  torch_rng=torch.get_rng_state(), best=best, history=history))
        write_csv(arm_dir / f"validation-KAN-{seed}.csv", history)
        print(name, seed, budget, round(best["score"], 2), flush=True)
    finally:
        building.close()


def ranking(folder):
    study = config(folder)
    results = []
    for name, directory in study["variants"].items():
        scores = []
        for seed in study["seeds"]:
            hist = load(archive(folder, name, seed))["history"]
            screen = [r for r in hist if r["episode"] <= study["screen_episodes"]]
            expected = range(study["validation_every"], study["screen_episodes"] + 1, study["validation_every"])
            if [r["episode"] for r in screen] != list(expected):
                raise ValueError(f"Incomplete screening history for {name} seed {seed}")
            scores.append(min(r["validation_penalty"] for r in screen))
        arm = config(folder.parent / directory)
        size = arm["trainable_parameters"] if "library" in arm else parameters(arm)
        results.append((float(np.mean(scores)), size, name, scores))
    return sorted(results)


def finalists(folder):
    study = config(folder)
    if "libraries" in study:
        ranks = ranking(folder)
        return [next(r[2] for r in ranks if config(folder.parent / study["variants"][r[2]])["library"] == lib)
                for lib in study["libraries"]]
    return [REFERENCE] + [r[2] for r in ranking(folder) if r[2] != REFERENCE][:2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    study = config(args.folder)
    if "libraries" in study:
        # Import upstream dependencies once before forking the independent FMI processes.
        import kan
        import efficient_kan
        torch.set_num_threads(1)
    if config(args.folder.parent / study["source"]) != PROTOCOL:
        raise ValueError("Incompatible PPO protocol")
    for stage in ("screen_episodes", "final_episodes"):
        names = list(study["variants"]) if stage == "screen_episodes" else finalists(args.folder)
        jobs = [(args.folder, n, s, study[stage]) for n in names for s in study["seeds"]]
        print(stage, names, flush=True)
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
            list(pool.imap_unordered(train_seed, jobs))


if __name__ == "__main__":
    main()
