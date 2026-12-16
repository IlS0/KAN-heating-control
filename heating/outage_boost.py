"""Compare a fixed low-temperature boost with a peak hold on paired BOPTEST outages."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np

from .building import Building, DAY, DIGEST, STEP
from .frozen_checks import symbolic_response
from .pilot import totals, write_csv


def run_case(cfg, building, rule, peak, day, target, control, boost):
    building.reset(day)
    hours_per_step = STEP / 3600
    outage = 0
    while building.values[0] - 273.15 > target and outage * hours_per_step < cfg["max_outage_hours"]:
        building.step(0.0)
        outage += 1
    initial = [building.time, *building.values, *building.band()]
    start_c = building.values[0] - 273.15
    trace = []
    weather = []
    recovery = None
    consecutive = 0
    for step in range(int(cfg["recovery_window_hours"] / hours_per_step)):
        room = building.values[0] - 273.15
        x = list(map(float, building.state()))
        if control == "peak":
            x[0] = min(x[0], peak)
        action = float(rule(*x))
        if control == "boost" and room < cfg["boost_threshold_c"]:
            action = min(1.0, action + boost)
        row = building.step(action, monitor_compressor=True)
        trace.append(row)
        weather.append([row[k] for k in ("time_s", "outdoor_c", "lower_c", "upper_c")])
        if min(room, row["zone_c"]) >= cfg["recovery_threshold_c"]:
            consecutive += 1
        else:
            consecutive = 0
        if recovery is None and consecutive * hours_per_step >= cfg["sustained_hours"]:
            recovery = (step + 1) * hours_per_step
    metrics = dict(day=day, target=target, control=control, boost=boost, start_c=start_c,
                   reached=int(start_c <= target), outage_h=outage * hours_per_step,
                   recovered=int(recovery is not None),
                   time_h=cfg["recovery_window_hours"] if recovery is None else recovery,
                   **totals(trace))
    for k in ("underheating_kh", "overheating_kh", "compressor_starts"):
        metrics[k] = sum(r[k] for r in trace)
    assert np.isfinite(list(v for k, v in metrics.items() if k != "control")).all()
    return metrics, initial, weather


def paired_runs(cfg, controls, scenario):
    day, target = scenario
    rule, peak = symbolic_response(cfg["expression"])
    building = Building()
    results = []
    try:
        for control, boost in controls:
            metrics, initial, weather = run_case(cfg, building, rule, peak, day, target, control, boost)
            if results:
                np.testing.assert_allclose(initial, reference_initial, rtol=0, atol=1e-8)
                np.testing.assert_allclose(weather, reference_weather, rtol=0, atol=1e-5)
            else:
                reference_initial, reference_weather = initial, weather
            results.append(metrics)
    finally:
        building.close()
    return results


def simulate(cfg, controls, days, targets, workers):
    cases = [(day, target) for day in days for target in targets]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [r for pair in pool.map(partial(paired_runs, cfg, controls), cases) for r in pair]


def calibrate(cfg, rows):
    reference = [r for r in rows if r["reached"] and r["control"] == "peak"]
    if not reference:
        raise ValueError("No calibration outages reached the primary target.")
    energy = mean(r["energy_kwh"] for r in reference)
    grid = []
    for boost in cfg["boost_candidates"]:
        cases = [r for r in rows if r["reached"] and r["control"] == "boost" and r["boost"] == boost]
        assert [r["day"] for r in cases] == [r["day"] for r in reference]
        diff = mean(r["energy_kwh"] for r in cases) - energy
        grid.append(dict(boost=boost, energy_diff_kwh=diff, pct=100*diff/energy,
                         time_h=mean(r["time_h"] for r in cases)))
    feasible = [r for r in grid if abs(r["pct"]) <= cfg["energy_tolerance_percent"]]
    if feasible:
        best = min(feasible, key=lambda r: (r["time_h"], abs(r["pct"]), r["boost"]))
    else:
        best = min(grid, key=lambda r: (abs(r["pct"]), r["time_h"], r["boost"]))
    return best["boost"], grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    cfg = json.loads((args.folder / "config.json").read_text())
    assert cfg["model_sha256"] == DIGEST and cfg["warmup_days"] == 1
    def calendar(days):
        return {d for day in days for d in range(day-1, day + (cfg["max_outage_hours"] +
                cfg["recovery_window_hours"]) * 3600 // DAY)}
    assert calendar(cfg["calibration_days"]).isdisjoint(calendar(cfg["evaluation_days"]))
    controls = [("peak", 0)] + [("boost", b) for b in cfg["boost_candidates"]]
    calibration = simulate(cfg, controls, cfg["calibration_days"], [cfg["primary_target_c"]], args.workers)
    boost, grid = calibrate(cfg, calibration)
    write_csv(args.folder / "calibration.csv", calibration)
    write_csv(args.folder / "grid.csv", grid)
    print(f"Calibration complete. Frozen boost = {boost}", flush=True)
    controls = [("original", 0), ("peak", 0), ("boost", boost)]
    evaluation = simulate(cfg, controls, cfg["evaluation_days"], cfg["target_temperatures_c"], args.workers)
    write_csv(args.folder / "evaluation.csv", evaluation)
    print(f"Completed {len(evaluation)} evaluation runs.", flush=True)


if __name__ == "__main__":
    main()
