# Responses to the reviewer

*Interpretable Reinforcement Learning for Building Heating Control Using Kolmogorov–Arnold Network Policies*

## 1. Cold-temperature response of the source KAN

> Does the source KAN exhibit the same cold-temperature reversal on matched inputs, and how large is the formula’s action error in that region relative to its nominal validation RMSE?

**Yes. The selected KAN already reduces its heating command as the room cools. Symbolic extraction shifts the turning point and amplifies the reduction at 18 °C.** For the single-layer KAN with five grid intervals (seed 47, episode 816), we varied room temperature while holding outdoor temperature at 3 °C, previous modulation at 0.25, and the lower comfort limit at 21 °C. The network command peaked near 20.392 °C and the formula peaked at 20.094 °C. At 19 °C their commands were close (0.7012 and 0.7160, respectively). At 18 °C the network still requested 0.4849 of full modulation, whereas the formula requested 0.2078. This fixed-input comparison isolates the temperature effect. Along a cooling trajectory, changes in the other inputs can also affect the next command. [Temperature sweep](../experiments/16-12-2026-15-36-44-919/response.png)

To quantify the discrepancy on visited states, we replayed each recorded observation through both controllers and compared their deterministic commands on the 0–1 scale. The controller named in the table generated the trajectory. Both controllers received identical inputs for each individual comparison.

| States used for comparison | States | Command RMSE | Maximum absolute error |
|---|---:|---:|---:|
| Nominal validation, source KAN | 384 | 0.0429 | 0.152 |
| Held-out normal starts, source KAN | 3,840 | 0.0488 | 0.165 |
| After outage, 18 °C < room temperature < formula peak, source KAN | 550 | 0.0330 | 0.241 |
| After outage, same temperature range, formula | 282 | 0.0469 | 0.155 |
| After outage, room temperature ≤ 18 °C, source KAN | 82 | 0.1069 | 0.311 |

Within the reversal range, RMSE was comparable to the nominal value on formula trajectories and lower on source-network trajectories, although individual discrepancies reached 0.241 on the latter. At or below 18 °C, RMSE on source-network trajectories rose to about 2.5 times the nominal value. The formula therefore identifies a feature of the trained KAN, but its command magnitude becomes less faithful in the coldest states. The two occasions on which the source KAN failed to recover within 48 h do not, on their own, establish the cause of those failures. [Cold-start protocol and outcomes](../experiments/16-12-2026-15-36-44-919/summary.md)

## 2. Sensitivity to seed, symbolic library, and replacement tolerances

> How sensitive are the replacement and recovery results to the selected seed, the symbolic function library, and the energy and discomfort tolerances? What motivated the 5% electricity allowance and the 0.5 °C·h-per-day discomfort allowance?

**Training seed.** With architecture and extraction settings held fixed, the three seeds produced different temperature responses. For seeds 11 and 23, room temperature entered linearly before the final monotone output transformation. Only the seed-47 formula had an interior temperature maximum. On the three model-selection weeks, the formulas met both replacement tolerances in 2/3, 3/3, and 3/3 weeks for seeds 11, 23, and 47, respectively. Their validation command RMSEs were 0.1119, 0.0748, and 0.0429. Seed 47 was selected on validation data. The ten-period replacement test and the outage experiments cover that pair alone, so the frequency of successful replacement and recovery across seeds remains open. [Formulas by seed](../experiments/16-12-2026-14-40-32-017/formulas.md) · [Model-selection results](../experiments/16-12-2026-14-40-32-017/summary.md)

**Symbolic library.** Extraction used the same seven candidate functions for all runs (identity, square, cube, fourth power, hyperbolic tangent, sine, and absolute value). The simplicity weight was fixed at 0.8. The direct network evaluation in response 1 establishes that the selected KAN itself exhibits the reversal. Our experiments used only one candidate library, so the effects of library choice on the extracted turning point, replacement rate, and recovery time remain unmeasured. [Extraction configuration](../experiments/16-12-2026-13-19-51-038/config.json)

**Tolerances.** We set two one-sided allowances before the final evaluation so that savings on one outcome could not offset excessive deterioration on the other. The 5% electricity allowance scales with the source network’s consumption. The absolute discomfort allowance corresponds to 2 additional degree-hours over each four-day period. Their numerical values were working engineering choices for this study. They have no independent calibration against occupant preferences, measurement uncertainty, or a building standard. The criterion required both limits to hold in **all ten** periods. [Prespecified replacement criterion](../experiments/16-12-2026-15-36-09-901/config.json)

| Electricity allowance above source KAN | Periods passing both limits, with discomfort allowance fixed at +0.5 °C·h/day |
|---|---:|
| +2% | 6/10 |
| **+5% (prespecified)** | **8/10** |
| +10% | 9/10 |
| +11% | 10/10 |

At the original 5% energy allowance, tightening the discomfort allowance to zero still gave 8/10. Electricity use accounted for both failures, on the periods starting on days 107 and 274. Day 274 illustrates the effect of using a relative allowance in mild weather. The formula used 32.81 kWh against 29.68 kWh for the network, an increase of 3.13 kWh or about 10.5%. Rescoring the existing runs changes the replacement verdict only. Recovery time uses a separate temperature endpoint. [Per-period electricity and discomfort](../experiments/16-12-2026-15-36-09-901/summary.md)

## 3. Peak hold versus a simple low-temperature boost

> Can the peak-hold edit outperform a simple low-temperature boost at comparable electricity use, and does it avoid additional overheating or cycling across a wider range of outage severities?

**The simple boost recovered faster on average at all three tested severities.** Peak hold evaluates the formula at its peak temperature whenever the room is colder. The competing rule adds a constant to the original command below 20 °C and caps the result at full modulation. On six separate calibration dates, five outages reached the primary target of 18.5 °C. Of ten candidate boosts, we selected the fastest whose mean 48-hour electricity use was within 1% of peak hold. The selected rule requests full heating below 20 °C and uses the original formula at or above 20 °C. We froze this rule before evaluating all severities. [Comparison protocol](../experiments/16-12-2026-17-26-53-864/config.json)

Each severity used the same ten evaluation dates. On the same two dates, the room stayed above all three targets throughout the 48-hour outage limit. The table covers the eight dates that reached each target. Recovery was complete after the room remained at or above 20.5 °C for two consecutive hours. Both edited controllers recovered in all eight cases at each severity.

| Cooling target | Mean recovery, peak hold | Mean recovery, boost | Extra 48-h electricity with boost | Dates matched within 1% |
|---|---:|---:|---:|---:|
| 19.5 °C | 5.19 h | 5.06 h | 0.104 kWh (+0.096%) | 8/8 |
| **18.5 °C (primary)** | **6.41 h** | **5.69 h** | **0.247 kWh (+0.218%)** | **8/8** |
| 17.5 °C | 8.91 h | 7.34 h | 0.349 kWh (+0.297%) | 7/8 |

At 18.5 °C, the unmodified formula took 11.53 h on average. Peak hold shortened recovery to 6.41 h. The simple boost saved a further 43 minutes, recovering faster on five dates and tying on three. Mean underheating fell from 4.43 °C·h with peak hold to 3.35 °C·h with the boost. At 17.5 °C, the largest time difference occurred on the one date outside the per-date energy allowance. Across the seven individually energy-matched dates, the boost’s mean advantage was 0.36 h (about 21 minutes). [Paired results by severity and date](../experiments/16-12-2026-17-26-53-864/summary.md)

**Overheating and cycling.** Neither edit produced any measured overheating during the 48-hour recovery windows. Peak hold and the boost had identical observed compressor-start counts in each of the 24 date–severity pairs. Compared with the unmodified formula, both edits produced more observed starts on two dates at 17.5 °C. Starts were counted from off-to-on transitions of the simulator’s compressor-state signal sampled every five minutes, including the first restart. Shorter cycles could have gone undetected. These results support the value of the symbolic formula for diagnosing weak heating in this building. Once the problem was identified, the simpler rule gave the faster recovery at comparable electricity use. [Outage measurements and compressor counts](../experiments/16-12-2026-17-26-53-864/summary.md)
