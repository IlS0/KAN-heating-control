"""Reproduce the full reward-only architecture matrix and paired PPO controls."""
import argparse
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .architecture_study import config, load, make_actor, ranking
from .building import Building
from .long_training import save_state
from .pilot import write_csv
from .train import PROTOCOL, training_checks


def files(folder, name, seed):
    study = config(folder)
    if name in study["variants"]:
        directory, prefix = folder.parent/study["variants"][name], "KAN"
    else:
        directory, prefix = folder, name
    return directory, directory/"checkpoints"/f"resume-{prefix}-{seed}.pt"


def snapshot(folder, name, seed, budget):
    directory, path = files(folder,name,seed)
    return path.with_name(path.name.replace("resume-",f"best{budget}-"))


def finalists(folder):
    ref = config(folder)["reference"]
    return [ref] + [n for _,_,n,_ in ranking(folder) if n != ref][:2]


def lbfgs(policy):
    return torch.optim.LBFGS([p for p in policy.parameters() if p.requires_grad], lr=.1,
                             max_iter=5, history_size=10, line_search_fn="strong_wolfe")


def train(job):
    folder, name, seed, budget = job
    study = config(folder)
    use_lbfgs = name.endswith("_LBFGS")
    base = name.removesuffix("_LBFGS")
    kind = "MLP" if base=="MLP" else "KAN"
    arm = config(folder.parent/study["variants"][base]) if kind=="KAN" else None
    directory,path = files(folder,name,seed)
    path.parent.mkdir(exist_ok=True)
    state = load(path) if path.exists() else None
    if state is not None and state["config"] != (arm or name):
        raise ValueError(f"Checkpoint configuration differs for {path}")
    if state is None and arm and "reuse64" in arm and not use_lbfgs:
        original = folder.parent/arm["reuse64"]/"checkpoints"/f"resume-KAN-{seed}.pt"
        if original.exists():
            state = load(original)
            if state["episode"]!=64 or any(state["config"][k]!=arm[k] for k in ("name","widths","degree","grid","version")):
                raise ValueError(f"Unmatched archival run {original}")
            state["config"] = arm
            save_state(snapshot(folder,name,seed,64), state["best"])
            save_state(path,state)
    history = state["history"] if state else []
    best = state["best"] if state else None
    if state is None or state["episode"]<budget:
        torch.set_num_threads(1)
        building = Building()
        try:
            for row,policy,optimizer,rng in training_checks(building,kind,seed,budget,resume=state,
                    actor_factory=(lambda: make_actor(arm,seed)) if arm else None,
                    optimizer_factory=lbfgs if use_lbfgs else None):
                n,score=row["episode"],row["validation_penalty"]
                if not np.isfinite(score):
                    raise ValueError(f"Nonfinite validation for {name}, {seed}")
                if best is None or score<best["score"]:
                    best=dict(episode=n,score=score,policy=deepcopy(policy.state_dict()))
                history.append(row)
                if n in (32,64,256):
                    save_state(snapshot(folder,name,seed,n),best)
                save_state(path,dict(config=arm or name,episode=n,history=history,best=best,
                                     policy=policy.state_dict(),optimizer=optimizer.state_dict(),
                                     torch_rng=torch.get_rng_state(),weather_rng=rng.bit_generator.state))
        finally:
            building.close()
    write_csv(directory/f"validation-{name}-{seed}.csv",history)
    print(name,seed,budget,flush=True)


def main(folder,workers):
    import kan
    torch.set_num_threads(1)
    cfg=config(folder)
    if config(folder.parent/cfg["source"])!=PROTOCOL:
        raise ValueError("PPO reference protocol changed")
    for stage in ("screen","final"):
        if stage=="screen":
            arms=[("MLP",64),(cfg["reference"],64),("MLP_LBFGS",32),(cfg["reference"]+"_LBFGS",32)]
            arms += [(n,64) for n in cfg["variants"] if n!=cfg["reference"]]
        else:
            arms=[(n,256) for n in ["MLP",*finalists(folder)]]
        jobs=[(folder,n,s,b) for n,b in arms for s in cfg["seeds"]]
        print(stage,arms,flush=True)
        with mp.get_context("fork").Pool(workers,maxtasksperchild=1) as pool:
            list(pool.imap_unordered(train,jobs))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",type=int,default=10)
    args=p.parse_args()
    main(args.folder,args.workers)
