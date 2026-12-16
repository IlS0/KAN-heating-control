"""Recreate the paper figures from local experiment logs using conda tatneft."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from heating.frozen_checks import config, policies

DOCS = Path(__file__).resolve().parent
EXP = DOCS.parent / "experiments"
BUDGET = EXP / "16-12-2026-14-40-32-017"
NORMAL = EXP / "16-12-2026-15-36-09-901"
COLD = EXP / "16-12-2026-15-36-44-919"


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def training():
    fig, grid = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(3.47, 2.5), layout="constrained")
    names = ["MLP", "pykan_4-1_g5", "pykan_4-1_g9", "pykan_4-4-1_g5"]
    for ax, name, title in zip(grid.flat, names, ["MLP", "4–1, G = 5", "4–1, G = 9", "4–4–1, G = 5"]):
        for seed, color in zip([11, 23, 47], ["#17679a", "#b65123", "#308261"]):
            data = rows(BUDGET / f"validation-{name}-{seed}.csv")
            ax.plot([int(r["episode"]) for r in data], [float(r["validation_penalty"]) for r in data],
                    color=color, lw=.7, label=str(seed))
        ax.axvline(256, ls=":", lw=.6, color=".35")
        ax.set_title(title, fontsize=8, pad=2)
        ax.set_xticks([0, 500, 1000])
    grid[0,0].legend(fontsize=5.8, handlelength=1, borderpad=.15, labelspacing=.12)
    fig.supxlabel("Training episodes", fontsize=8)
    fig.supylabel("48 h validation penalty", fontsize=8)
    fig.savefig(DOCS/"figures/training.pdf")
    plt.close(fig)


def cold_start():
    cfg = config(NORMAL)
    commands, peak_temp = policies(NORMAL, cfg, config(EXP / cfg["source_suite"]))
    fig, (edge, left, right) = plt.subplots(1, 3, figsize=(7.1, 2.45), layout="constrained")
    for path, label, color in [(NORMAL, "Normal start", "#c5c6cb"), (COLD, "After heating outage", "#73a9c5")]:
        data = [r for day in cfg["days"] for r in rows(path/f"trace-{day}.csv") if r["controller"]=="formula"]
        left.scatter([float(r["pre_room"]) for r in data], [float(r["command"]) for r in data],
                     s=2, alpha=.5, color=color, label=label, rasterized=True)
    t = np.linspace(17, 26, 451)
    states = np.column_stack((np.clip((21-t)/3, -1, 1), np.zeros_like(t),
                              np.full_like(t, -.5), np.ones_like(t))).astype("float32")
    for key, label, color, style in [("pykan", "Source KAN", "#153f70", "--"),
                                     ("formula", "Formula", "#722e44", "-")]:
        action = np.array([commands[key](x) for x in states])
        # With one additive layer, centering the latent output isolates the room edge.
        latent = np.arctanh(2 * action - 1)
        edge.plot(t, latent - np.interp(21, t, latent), style, color=color, label=label)
        left.plot(t, action, style, color=color, lw=1.3, label=label)
    for ax in (edge, left):
        ax.axvspan(18, peak_temp, color="#dc973a", alpha=.15)
        ax.set_xlabel("Room temperature (°C)")
        ax.set_xlim(t.min(), t.max())
    edge.set(ylabel="Contribution relative to 21 °C", title="(a) Room-temperature edge")
    edge.legend(fontsize=6)
    left.set(ylabel="Heat pump command", ylim=(-.03,1.04), title="(b) Command response")
    left.legend(fontsize=5.5, loc="upper right")
    data = rows(COLD/"trace-347.csv")
    for key, label, color, ls in [("formula","Formula","#722e44","-"), ("clamped","Input held at peak","#17679a","--"),
                                   ("PI","Built-in PI","#308261",":")]:
        part = [r for r in data if r["controller"]==key]
        right.plot(np.arange(len(part)+1)/4, [float(part[0]["pre_room"]), *[float(r["zone_c"]) for r in part]],
                   label=label, color=color, ls=ls, lw=1.35)
    right.axhline(20.5, lw=.7, ls="-.", color=".4")
    right.set(xlabel="Time since control resumed (h)", ylabel="Room temperature (°C)", xlim=(0,48))
    right.set_title("(c) Recovery on day 347", fontsize=9)
    right.legend(fontsize=6)
    fig.savefig(DOCS/"figures/cold-start.pdf", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    training()
    cold_start()
