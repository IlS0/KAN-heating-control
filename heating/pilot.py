"""Compare the built-in PI and two constant heating commands."""
import csv
from datetime import datetime
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .building import Building, DAY, DIGEST, STEP


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def totals(rows):
    return {key: sum(row[key] for row in rows) for key in ("energy_kwh", "discomfort_kh", "variation")}


def new_experiment():
    folder = Path("experiments") / datetime.now().strftime("%d-%m-%Y-%H-%M-%S-%f")[:-3]
    folder.mkdir()
    return folder


def main():
    start_day = 12
    commands = {"PI": None, "low": 0.15, "high": 0.65}
    building = Building()
    folder = new_experiment()
    config = dict(model_sha256=DIGEST, start_day=start_day, warmup_days=1, duration_days=2,
                  step_s=STEP, measurement_step_s=300, commands=commands)
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(9, 7), layout="constrained")
    trajectories = {}
    initial = []
    try:
        for name, command in commands.items():
            building.reset(start_day)
            initial.append(building.values[:3])
            rows = [building.step(command) for _ in range(2 * DAY // STEP)]
            trajectories[name] = rows
            write_csv(folder / f"{name}.csv", rows)
            hours = [(row["time_s"] - start_day * DAY) / 3600 for row in rows]
            for axis, key in zip(axes, ("zone_c", "electric_kw", "modulation")):
                axis.plot(hours, [row[key] for row in rows], label=name, lw=1.3)
        np.testing.assert_allclose(initial, [initial[0]] * len(initial), rtol=0, atol=1e-5)
        for rows in trajectories.values():
            np.testing.assert_allclose([r["outdoor_c"] for r in rows],
                                       [r["outdoor_c"] for r in trajectories["PI"]], atol=1e-6)
        assert trajectories["high"][-1]["zone_c"] > trajectories["low"][-1]["zone_c"]
        assert totals(trajectories["high"])["energy_kwh"] > totals(trajectories["low"])["energy_kwh"]
        axes[0].fill_between(hours, [r["lower_c"] for r in rows], [r["upper_c"] for r in rows],
                             step="pre", color="green", alpha=0.1, label="Комфорт")
        for axis, unit in zip(axes, ("В помещении, °C", "Эл. мощность, кВт", "Модуляция")):
            axis.set_ylabel(unit)
            axis.grid(alpha=0.25)
        axes[0].legend(ncol=4)
        axes[-1].set_xlabel("Часы с начала эпизода")
        fig.savefig(folder / "trajectories.png", dpi=150)
        results = [{"controller": name, **totals(rows), "final_zone_c": rows[-1]["zone_c"]}
                   for name, rows in trajectories.items()]
        write_csv(folder / "metrics.csv", results)
        print(folder, results, flush=True)
    finally:
        plt.close(fig)
        building.close()


if __name__ == "__main__":
    main()
