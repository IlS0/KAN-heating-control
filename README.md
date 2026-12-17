# Interpretable Reinforcement Learning for Building Heating Control Using Kolmogorov-Arnold Network Policies

## Objective

This study derives an explicit heating control formula directly from a trained Kolmogorov-Arnold network (KAN) and evaluates the formula in closed loop. In the selected single-layer KAN, each of the four inputs has its own learned function. This structure makes it possible to trace how each input affects the heat pump command.

After training, pykan fitted an analytical expression to each of the four learned functions. The resulting formula combines these approximations according to the network architecture, incorporates the learned bias, and maps the output to a command between 0 and 1. The formula then controlled the heat pump independently. The evaluation measured electricity use, thermal discomfort, and room temperature recovery after a heating outage.

The BOPTEST `bestest_hydronic_heat_pump` model represents a single thermal zone with hydronic floor heating and an air-source heat pump. Every 15 minutes, the agent observes the room temperature, outdoor temperature, previous heat pump modulation, and current lower comfort limit. Its action is a heat pump modulation command between 0 and 1. Both the KAN and a multilayer perceptron (MLP) were trained by proximal policy optimization (PPO) using rewards from the simulator. The built-in proportional–integral (PI) controller served as the engineering baseline.

## Results

- **Replacing the network with the formula.** The formula extracted from a KAN with five spline grid intervals controlled the heat pump over ten held-out four-day periods. In eight periods it met both limits relative to the source KAN: at most 5% more electricity and at most 2 °C·h of additional discomfort per four-day period. Electricity use exceeded its limit in the other two periods. The replacement criterion required meeting both limits in all ten. [Extracted formulas](experiments/16-12-2026-14-40-32-017/formulas.md) · [Results by period](experiments/16-12-2026-15-36-09-901/summary.md)
- **Controller comparison.** The mean four-day penalty was 152.68 for PI, 178.33 for KAN, 180.00 for the formula, and 198.24 for MLP. A lower penalty indicates better performance. It accounts for electricity use, the duration and magnitude of temperature deviations outside the comfort band, and changes in the heat pump command. Compared with the MLP, the formula used more electricity on average (170.17 vs. 156.00 kWh) and incurred less thermal discomfort (1.93 vs. 8.41 °C·h). [Four-controller comparison](experiments/16-12-2026-15-36-09-901/summary.md)
- **Recovery after a heating outage.** The formula revealed a feature of the selected KAN: with the other inputs held fixed, the heating command decreased as the room cooled below the temperature at which the command peaked. At 18 °C, the network requested 48.5% of full modulation and the formula requested 20.8%. Across the eight outages in which the room cooled to 18.5 °C, mean recovery time was 11.53 h with the original formula. Evaluating the formula at its peak-command temperature whenever the room was colder reduced that time to 6.41 h. A simpler rule requesting full heating below 20 °C reduced it to 5.69 h and used 0.25 kWh more electricity over 48 h than the peak-hold rule. Recovery required the room temperature to remain at or above 20.5 °C for two consecutive hours. These findings apply to the selected policy, one building, and one weather year. [Cold-temperature response](experiments/16-12-2026-15-36-44-919/summary.md) · [Comparison of the two rules](experiments/16-12-2026-17-26-53-864/summary.md)

## Files

| Path | Contents |
| --- | --- |
| [docs/article.pdf](docs/article.pdf) | The paper, including methods, figures, and discussion. The [LaTeX source](docs/article.tex) and [bibliography](docs/references.bib) are in the same directory. |
| [heating/building.py](heating/building.py) | Interface to the building model. It reads observations, sends heat pump commands, and measures electricity use. |
| [heating/paired_rl.py](heating/paired_rl.py), [heating/budget_study.py](heating/budget_study.py) | Train and compare network architectures, then extend selected runs to 1000 episodes. |
| [heating/direct_symbolic.py](heating/direct_symbolic.py) | Extracts the formula from a trained KAN using pykan’s `auto_symbolic()` and `symbolic_formula()` methods. |
| [heating/frozen_checks.py](heating/frozen_checks.py), [heating/outage_boost.py](heating/outage_boost.py) | Evaluate controllers on held-out weather periods and after heating outages. |
| [experiments/](experiments/) | Experiment directories. Each `config.json` specifies the experimental conditions, and each `summary.md` reports results and figures. Runs with symbolic policies also include the extracted formulas. |

<a id="воспроизведение"></a>

## Reproduction

The commands below run from the repository root in Bash on Linux x86-64 with Python 3.10.

```bash
pip install -r requirements.txt
```

The simulator requires the building model and a Fortran runtime compatible with its Linux build. The checksums identify the files used in the study.

```bash
mkdir -p data/boptest data/runtime
curl -fL https://raw.githubusercontent.com/ibpsa/project1-boptest/master/testcases/bestest_hydronic_heat_pump/models/wrapped.fmu -o data/boptest/wrapped.fmu
echo '674b9500c1c89fdbec64f2c053af8ddcd06afebe63bd7c1b7fc708692a11863e  data/boptest/wrapped.fmu' | sha256sum -c -
curl -fL https://conda.anaconda.org/conda-forge/linux-64/libgfortran4-7.5.0-h14aa051_20.tar.bz2 -o data/runtime/libgfortran4.tar.bz2
echo 'a8f3ae8e6c9fbe52f7403bfb2e00bf0c5169ab0702a4a5f3ad88494867e03427  data/runtime/libgfortran4.tar.bz2' | sha256sum -c -
tar -xjf data/runtime/libgfortran4.tar.bz2 -C data/runtime lib/libgfortran.so.4.0.0 lib/libgfortran.so.4
```

**Evaluating the formula without training.** The outage experiment configuration contains the extracted formula. These commands repeat the comparison of the two control rules and write the tables, figure, and report to the experiment directory.

```bash
boost=experiments/16-12-2026-17-26-53-864
bash heating/run.sh heating.outage_boost "$boost"
bash heating/run.sh heating.outage_boost_report "$boost"
```

**Training and evaluation.** Training generates the model weights locally. The first experiment trains KAN and MLP policies with three random seeds. The second extends training to 1000 episodes, selects checkpoints by validation penalty, and extracts the formulas. The final two commands evaluate the selected controllers on held-out periods and after heating outages, then generate the reports.

```bash
suite=experiments/16-12-2026-13-19-51-038
budget=experiments/16-12-2026-14-40-32-017
cold=experiments/16-12-2026-15-36-44-919
bash heating/run.sh heating.paired_rl "$suite"
for phase in early screen final continue structure; do
    bash heating/run.sh heating.paired_rl_test "$suite" "$phase"
done
bash heating/run.sh heating.paired_rl_report "$suite"
bash heating/run.sh heating.budget_study "$budget"
bash heating/run.sh heating.budget_report "$budget"
bash heating/run.sh heating.frozen_checks "$cold"
bash heating/run.sh heating.frozen_checks_report "$cold"
```
