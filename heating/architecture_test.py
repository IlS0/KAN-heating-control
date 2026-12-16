"""Evaluate validation-selected actors and their reduced formulas on held-out weather."""
import argparse
from functools import partial
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .architecture_rules import calibrate, commands
from .architecture_study import archive, config, finalists, load, policy_for
from .building import Building, DAY, STEP
from .pilot import write_csv
from .train import evaluate, Policy, PROTOCOL
from .weekly import episode


def run_test(job):
    folder, name, seed = job
    study = config(folder)
    torch.set_num_threads(1)
    building = Building()
    try:
        controllers = []
        if name == "PI":
            controllers.append(("PI", None))
        elif name == "MLP":
            best = load(folder.parent / study["mlp_control"] / "checkpoints" / f"resume-MLP-{seed}.pt")["best"]
            policy = Policy("MLP")
            policy.load_state_dict(best["policy"])
            controllers.append(("MLP", policy.command))
        else:
            arm_dir = folder.parent / study["variants"][name]
            state = load(archive(folder, name, seed))
            if state["episode"] != study["final_episodes"]:
                raise ValueError(f"Incomplete training for {name} seed {seed}")
            policy = policy_for(config(arm_dir))
            policy.load_state_dict(state["best"]["policy"])
            states = np.concatenate([evaluate(building, day, policy.command)[0] for day in PROTOCOL["validation_days"]])
            fit = calibrate(policy, states, study["formula_tolerances"],
                            PROTOCOL["formula_action_rmse_limit"], PROTOCOL["formula_max_action_error"])
            (arm_dir / f"rules-{seed}.json").write_text(json.dumps(fit))
            controllers = [(name, policy.command), (name + "_rule", partial(commands, fit["rule"]))]
        results = []
        for label, command in controllers:
            for day in study["test_start_days"]:
                rows, m = episode(building, day, study["test_duration_days"], command)
                m["underheating_kh"] = sum(r["underheating_kh"] for r in rows)
                m["overheating_kh"] = sum(r["overheating_kh"] for r in rows)
                np.testing.assert_allclose(m["underheating_kh"] + m["overheating_kh"], m["discomfort_kh"])
                np.testing.assert_array_equal([r["time_s"] for r in rows], np.arange(
                    day * DAY + STEP, (day + study["test_duration_days"]) * DAY + STEP, STEP))
                if not all(np.isfinite(list(m.values()))):
                    raise ValueError(f"Nonfinite result: {label} {day}")
                weather = np.round([r["outdoor_c"] for r in rows], decimals=5).astype("<f8")
                results.append(dict(controller=label, seed=seed, day=day,
                                    weather=hashlib.sha256(weather.tobytes()).hexdigest(), **m))
        return results
    finally:
        building.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    study = config(args.folder)
    jobs = [(args.folder, n, s) for n in finalists(args.folder) + ["MLP"] for s in study["seeds"]]
    jobs.append((args.folder, "PI", 0))
    with mp.get_context("fork").Pool(8, maxtasksperchild=1) as pool:
        results = [r for group in pool.map(run_test, jobs) for r in group]
    for day in study["test_start_days"]:
        if len({r["weather"] for r in results if r["day"] == day}) != 1:
            raise ValueError(f"Different weather traces for test day {day}")
    write_csv(args.folder / "weekly.csv", results)


if __name__ == "__main__":
    main()
