"""Plot the measured validation history of PPO runs in one experiment."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib import pyplot as plt


def plot(folder):
    histories = {}
    for path in sorted(folder.glob("validation-*-*.csv")):
        _, actor, seed = path.stem.rsplit("-", 2)
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        histories.setdefault(actor, {})[int(seed)] = [
            (int(row["episode"]), float(row["validation_penalty"])) for row in rows
        ]
    if not histories:
        return
    with (folder / "config.json").open() as stream:
        config = json.load(stream)
    pretrained = "imitation" in config
    fig, axes = plt.subplots(1, len(histories), sharey=True, squeeze=False,
                             figsize=(5 * len(histories), 4), layout="constrained")
    for ax, (actor, runs) in zip(axes.flat, histories.items()):
        ticks = set()
        for seed, points in sorted(runs.items()):
            episodes, penalties = zip(*points)
            ticks.update(episodes)
            line, = ax.plot(episodes, penalties, marker="o", label=f"seed {seed}")
            best = min(points, key=lambda point: point[1])
            ax.scatter(*best, s=90, facecolors="none", edgecolors=line.get_color())
        ax.set(title=f"{actor}-PPO" + (" после имитации PI" if pretrained else " с нуля"),
               xlabel="Эпизоды обучения")
        if len(ticks) <= 10:
            ax.set_xticks(sorted(ticks))
        else:
            ax.locator_params(axis="x", nbins=8, integer=True)
        if "reference_budget" in config:
            ax.axvline(config["reference_budget"], ls="--", color="0.5", lw=1, label="Бюджет пилота")
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0, 0].set_ylabel("Средний штраф J на валидации")
    fig.savefig(folder / "learning-curves.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
