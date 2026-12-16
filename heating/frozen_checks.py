"""Paired unseen calendar blocks and a controlled cold-start intervention."""
import argparse
from functools import partial
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import sympy as sp
import torch

from .architecture_study import config, load, policy_for
from .building import Building, DAY, STEP
from .pilot import totals, write_csv
from .train import Policy, PROTOCOL, penalty


def audit_days(settings, suite):
    used = set()
    groups = [(2, [12, *PROTOCOL["train_days"], *PROTOCOL["validation_days"], *suite["tests"]["pilot"]])]
    groups += [(7, days) for group, days in suite["tests"].items() if group != "pilot"]
    for duration, starts in groups:
        for day in starts:
            used.update(range(day-1, day+duration))
    for day in settings["days"]:
        block = set(range(day-settings["warmup_days"], day+settings["duration_days"]))
        if used.intersection(block) or min(block)<0 or max(block)>=365:
            raise ValueError(f"Overlapping or invalid calendar block at {day}")
        used.update(block)


def formula_functions(folder, settings):
    name = f"formula-{settings['actor']}-{settings['actor_seed']}.json"
    detail = json.loads((folder.parent/settings["budget_study"]/name).read_text())
    if detail["episode"] != settings["actor_episode"]:
        raise ValueError("Wrong expression checkpoint")
    return symbolic_response(detail["expression"])


def symbolic_response(expression_text):
    symbols = sp.symbols("x_1:5")
    expression = sp.sympify(expression_text)
    arg, = expression.atoms(sp.tanh)
    slope = sp.diff(arg.args[0], symbols[0])
    peak_x = float(sp.nsolve(slope, (0, 1), solver="bisect"))
    rule = sp.lambdify(symbols, expression, "numpy")
    return rule, peak_x


def policies(folder, settings, suite):
    source = folder.parent/settings["budget_study"]
    actor = policy_for(config(folder.parent/suite["variants"][settings["actor"]]), settings["actor_seed"]).eval()
    mlp = Policy("MLP").eval()
    for policy, name, seed, episode in [(actor, settings["actor"], settings["actor_seed"], settings["actor_episode"]),
                                        (mlp, "MLP", settings["mlp_seed"], settings["mlp_episode"])]:
        best = load(source/"checkpoints"/f"{name}-{seed}.pt")["best"]
        if best["episode"] != episode:
            raise ValueError(f"Unexpected checkpoint {name}, {seed}")
        policy.load_state_dict(best["policy"])
    rule, peak = formula_functions(folder, settings)
    def formula(x):
        return float(rule(*map(float, x)))
    def clamped(x):
        return float(rule(min(float(x[0]), peak), *map(float, x[1:])))
    return {"formula":formula, "clamped":clamped, "pykan":actor.command, "MLP":mlp.command, "PI":None}, 21-3*peak


def run_day(folder, cold_folder, day):
    torch.set_num_threads(1)
    settings = config(folder)
    suite = config(folder.parent/settings["source_suite"])
    commands, turning_c = policies(folder, settings, suite)
    cold = config(cold_folder)
    building = Building()
    try:
        for is_cold, dest in [(False, folder), (True, cold_folder)]:
            metrics, traces = [], []
            duration = cold["recovery_hours"] if is_cold else 24*settings["duration_days"]
            steps = duration*3600//STEP
            for name in (cold if is_cold else settings)["controllers"]:
                building.reset(day)
                outage = 0
                if is_cold:
                    while building.values[0]-273.15 > cold["target_start_c"] and outage*STEP < cold["max_outage_hours"]*3600:
                        building.step(cold["cooling_command"])
                        outage += 1
                start = np.array([building.time, *building.values, *building.band()])
                if not metrics:
                    initial = start
                else:
                    np.testing.assert_allclose(start, initial, rtol=0, atol=1e-8)
                temp0 = start[1]-273.15
                trace = []
                recovery = None
                consecutive = 0
                cmd = commands[name]
                for step in range(steps):
                    temp, outdoor, previous = building.values[:3]
                    action = None if cmd is None else cmd(building.state())
                    row = building.step(action)
                    row.update(controller=name, pre_room=temp-273.15, pre_outdoor=outdoor-273.15,
                               previous=previous, command=row["modulation"] if cmd is None else action)
                    trace.append(row)
                    if is_cold:
                        qualifies = min(temp-273.15,row["zone_c"]) >= cold["recovered_c"]
                        consecutive = consecutive + 1 if qualifies else 0
                        if recovery is None and consecutive*STEP >= cold["sustained_hours"]*3600:
                            recovery = (step+1)*STEP/3600
                environment = np.array([[r[k] for k in ("time_s","outdoor_c","lower_c","upper_c")] for r in trace])
                np.testing.assert_array_equal(environment[:,0], start[0]+STEP*np.arange(1,steps+1))
                if not metrics:
                    shared = environment
                else:
                    np.testing.assert_allclose(environment, shared, rtol=0, atol=1e-5)
                m = totals(trace)
                under = sum(r["underheating_kh"] for r in trace)
                over = sum(r["overheating_kh"] for r in trace)
                np.testing.assert_allclose(m["discomfort_kh"], under+over)
                if not np.isfinite(list(m.values())).all():
                    raise ValueError(f"Nonfinite result on day {day}")
                metrics.append(dict(day=day, controller=name, start_c=temp0, outage_h=outage*STEP/3600,
                                    recovered_h=recovery, penalty=penalty(m), underheating=under, overheating=over,
                                    visits=sum(18<r["pre_room"]<turning_c for r in trace),
                                    below_clip=sum(r["pre_room"]<=18 for r in trace), steps=steps, **m))
                traces.extend(trace)
            write_csv(dest/f"metrics-{day}.csv", metrics)
            write_csv(dest/f"trace-{day}.csv", traces)
    finally:
        building.close()
    print(f"Completed day {day}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cold_folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    folder = args.cold_folder.parent/config(args.cold_folder)["holdout"]
    settings = config(folder)
    audit_days(settings, config(folder.parent/settings["source_suite"]))
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(args.workers) as pool:
        list(pool.imap_unordered(partial(run_day, folder, args.cold_folder), settings["days"]))
