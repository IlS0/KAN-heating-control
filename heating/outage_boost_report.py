"""Report paired recovery outcomes at a calibration-selected heating boost."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .architecture_report import markdown_table
from .architecture_study import config


def report(folder):
    cfg = config(folder)
    data = pd.read_csv(folder / "evaluation.csv")
    grid = pd.read_csv(folder / "grid.csv")
    cal = pd.read_csv(folder / "calibration.csv")
    targets = cfg["target_temperatures_c"]
    daily = []
    means = []
    comparisons = []
    judgments = {}
    misses = []
    checks = []
    labels = {"original": "Original formula", "peak": "Peak hold", "boost": "Constant boost"}
    threshold = cfg["energy_tolerance_percent"]
    frozen, = data.loc[data.control == "boost", "boost"].unique()
    primary = cfg["primary_target_c"]
    ncal = int(cal.loc[cal.control == "peak", "reached"].sum())
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for pos, target in enumerate(targets):
        frame = data[data.target == target]
        series = {name: frame[frame.control == name].drop(columns="control").set_index("day").sort_index() for name in labels}
        ref = series["peak"]
        reached = ref.reached == 1
        for day in ref.index[~reached]:
            misses.append([target, day, f"{ref.loc[day, 'start_c']:.2f}", f"{ref.loc[day, 'outage_h']:.2f}"])
        for name, grp in series.items():
            assert set(grp.index) == set(cfg["evaluation_days"])
            np.testing.assert_array_equal(grp.reached, ref.reached)
            part = grp[reached]
            means.append([target, labels[name], f"{int(part.recovered.sum())}/{len(part)}",
                          *[f"{part[k].mean():.3f}" for k in ("time_h", "energy_kwh", "underheating_kh",
                                                              "overheating_kh", "compressor_starts", "variation")]])
        peak = ref[reached]
        boost = series["boost"][reached]
        delta = peak - boost
        pct = 100 * delta.energy_kwh.mean() / peak.energy_kwh.mean()
        paired_match = 100 * abs(delta.energy_kwh) / peak.energy_kwh <= threshold
        comparisons.append([target, f"{delta.energy_kwh.mean():+.3f}", f"{pct:+.3f}%",
                            f"{abs(delta.energy_kwh).mean():.3f}", f"{paired_match.sum()}/{len(peak)}",
                            f"{delta.time_h.mean():+.3f}", f"{delta.time_h[paired_match].mean():+.3f}",
                            f"{(delta.time_h < 0).sum()}/{(delta.time_h == 0).sum()}/{(delta.time_h > 0).sum()}"])
        if abs(pct) > threshold:
            judgments[target] = "energy unmatched"
        elif delta.time_h.mean() < 0:
            judgments[target] = "peak hold faster"
        elif delta.time_h.mean() > 0:
            judgments[target] = "constant boost faster"
        else:
            judgments[target] = "equal mean recovery times"
        for other in ("boost", "original"):
            diff = peak - series[other][reached]
            checks.append([target, labels[other], len(peak), int((diff.overheating_kh > 1e-8).sum()),
                           int((diff.compressor_starts > 0).sum())])
        for day, r in delta.iterrows():
            daily.append([target, day, f"{peak.loc[day, 'start_c']:.2f}", f"{peak.loc[day, 'outage_h']:.2f}",
                          f"{r.time_h:+.2f}", f"{r.energy_kwh:+.3f}", f"{r.underheating_kh:+.3f}",
                          f"{r.overheating_kh:+.3f}", f"{r.variation:+.3f}", int(r.compressor_starts)])
        for ax, metric in zip(axes, ["time_h", "energy_kwh"]):
            ax.scatter(pos + np.linspace(-.11, .11, len(delta)), delta[metric], color="#487989", alpha=.8)
            ax.scatter(pos, delta[metric].mean(), color="#a53521", marker="D", zorder=3)
    for ax, label in zip(axes, ["Recovery time difference (h)", "Electricity difference (kWh)"]):
        ax.axhline(0, color="0.35", lw=.8)
        ax.set_xticks(range(len(targets)), targets)
        ax.set_xlabel("Outage target (°C)")
        ax.set_ylabel(label)
    fig.savefig(folder / "paired.png", dpi=160)
    plt.close(fig)
    parts = ["# Peak hold versus a low-temperature boost after heating outages",
             f"Primary result at {primary} °C: **{judgments[primary]}**. The hypothesis required peak hold to restore temperature faster with an absolute difference in mean electricity use of at most {threshold:g}% of peak-hold use. The comparison uses the restricted mean recovery time over 48 h. Secondary thresholds: " +
             ", ".join(f"{t} °C — {judgments[t]}" for t in targets if t != primary) + ".",
             "## Protocol",
             f"Frozen pykan 4–1, G=5, seed 47, episode 816. Original command u(x) is the full-precision expression in config.json. Peak hold evaluates it at max(room temperature, temperature of its analytic maximum) with the other inputs unchanged. Boost applies min(1, u(x) + b) below 20 °C and u(x) elsewhere. One-day PI warm-up, heat disabled until the target is reached or 48 h elapse, then 48 h of closed-loop control. Recovery ends after two continuous hours at or above 20.5 °C. Unrecovered cases contribute 48 h. Scenarios that miss their cooling target are listed separately.",
             f"Calibration used {ncal} reached starts on {len(cfg['calibration_days'])} separate dates. The fastest candidate within the energy budget was frozen at b = {frozen:g}. The same value was used on all ten evaluation dates at all three severities. The primary severity and these evaluation dates were already used in the earlier outage study. They were excluded from boost calibration. Severities share weather dates. The comparison concerns this simulator and selected policy.",
             markdown_table(["Calibration boost", "Boost minus peak, kWh", "Energy difference, %", "Boost recovery, h"],
                            [[r.boost, f"{r.energy_diff_kwh:+.3f}", f"{r.pct:+.3f}", f"{r.time_h:.2f}"] for r in grid.itertuples()]),
             "## Results on target-reaching starts",
             markdown_table(["Target °C", "Controller", "Recovered", "Time h", "Energy kWh", "Underheat °C·h",
                             "Overheat °C·h", "Observed starts", "Modulation variation"], means),
             "Differences below are peak hold minus constant boost. Aggregate energy matching is based on the absolute difference of mean energies; the matched-pair count applies the same tolerance on each date.",
             markdown_table(["Target °C", "Mean ΔE kWh", "ΔE / peak mean", "Mean absolute ΔE kWh",
                             "Matched pairs", "Mean Δtime h", "Δtime in matched pairs h", "Peak faster/tied/slower"], comparisons),
             "![Paired differences; circles mark dates and diamonds mark means.](paired.png)",
             "## Overheating and compressor starts",
             "Count transitions from off to on in the native Boolean mod.heaPum.com.isOn sampled before control resumes and at each five-minute integration boundary. This includes the first restart. Sub-five-minute cycles may be missed. Modulation variation is reported separately. Counts below are numbers of paired cases with a larger value under peak hold.",
             markdown_table(["Target °C", "Compared with", "Cases", "More overheating", "More sampled starts"], checks),
             "## Paired results",
             markdown_table(["Target °C", "Day", "Start °C", "Outage h", "Δtime h", "ΔE kWh", "Δunderheat °C·h",
                             "Δoverheat °C·h", "Δvariation", "Δstarts"], daily),
             "## Cases that did not reach the outage target",
             markdown_table(["Target °C", "Day", "Restart °C", "Outage h"], misses),
             "## Reproduction",
             "Use conda tatneft, the project runtime dependencies, and data/boptest/wrapped.fmu with SHA-256 " +
             cfg["model_sha256"] + ". From the repository root run:",
             "    bash heating/run.sh heating.outage_boost " + str(folder) + "\n    bash heating/run.sh heating.outage_boost_report " + str(folder)]
    (folder / "summary.md").write_text("\n\n".join(parts) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
