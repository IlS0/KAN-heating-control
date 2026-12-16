"""Freeze library finalists, extract formulas, and evaluate on paired BOPTEST weeks."""
import argparse
import csv
from functools import partial
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .architecture_study import archive, config, finalists, load, policy_for
from .building import Building, DAY, STEP
from .library_rules import fit_rules, poly_command
from .pilot import write_csv
from .train import evaluate, PROTOCOL
from .weekly import episode


def test_seed(job):
    folder, name, seed = job
    study = config(folder)
    arm_dir = folder.parent / study["variants"][name]
    state = load(archive(folder, name, seed))
    if state["episode"] != study["final_episodes"]:
        raise ValueError(f"Incomplete training for {name}, seed {seed}")
    policy = policy_for(config(arm_dir), seed)
    policy.load_state_dict(state["best"]["policy"])
    policy.eval()
    building = Building()
    try:
        def states(days):
            return np.concatenate([evaluate(building, day, policy.command)[0] for day in days])

        fit = fit_rules(policy.actor, states(study["formula_fit_days"]), states(PROTOCOL["validation_days"]),
                        study, PROTOCOL)
        (arm_dir / f"rules-{seed}.json").write_text(json.dumps(fit))
        records = []
        for label, command in [(name, policy.command), (name+"_rule", partial(poly_command, fit["compact"]))]:
            for day in study["test_start_days"]:
                rows, m = episode(building, day, study["test_duration_days"], command)
                np.testing.assert_array_equal([r["time_s"] for r in rows],
                                              np.arange(day*DAY+STEP, (day+study["test_duration_days"])*DAY+STEP, STEP))
                weather = np.round([r["outdoor_c"] for r in rows], decimals=5).astype("<f8")
                for key in ["underheating_kh", "overheating_kh"]:
                    m[key] = sum(r[key] for r in rows)
                if not np.isfinite(list(m.values())).all():
                    raise ValueError("Nonfinite weekly metric")
                records.append(dict(controller=label, seed=seed, day=day,
                                    weather=hashlib.sha256(weather.tobytes()).hexdigest(), **m))
        return records
    finally:
        building.close()


def main(folder):
    import kan
    import efficient_kan
    torch.set_num_threads(1)
    study = config(folder)
    baseline = folder.parent / study["comparison"] / "weekly.csv"
    with baseline.open() as stream:
        controls = [r for r in csv.DictReader(stream) if r["controller"] in study["comparators"]]
    jobs = [(folder, n, s) for n in finalists(folder) for s in study["seeds"]]
    with mp.get_context("fork").Pool(len(jobs), maxtasksperchild=1) as pool:
        results = controls + [row for group in pool.map(test_seed, jobs) for row in group]
    for day in study["test_start_days"]:
        group = [r for r in results if int(r["day"]) == day]
        if len(group) != 19 or len({r["weather"] for r in group}) != 1:
            raise ValueError(f"Incomplete or unpaired test weather on day {day}")
    write_csv(folder / "weekly.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
