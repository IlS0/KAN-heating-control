# Peak hold versus a low-temperature boost after heating outages

Primary result at 18.5 °C: **constant boost faster**. The hypothesis required peak hold to restore temperature faster with an absolute difference in mean electricity use of at most 1% of peak-hold use. The comparison uses the restricted mean recovery time over 48 h. Secondary thresholds: 19.5 °C — constant boost faster, 17.5 °C — constant boost faster.

## Protocol

Frozen pykan 4–1, G=5, seed 47, episode 816. Original command u(x) is the full-precision expression in config.json. Peak hold evaluates it at max(room temperature, temperature of its analytic maximum) with the other inputs unchanged. Boost applies min(1, u(x) + b) below 20 °C and u(x) elsewhere. One-day PI warm-up, heat disabled until the target is reached or 48 h elapse, then 48 h of closed-loop control. Recovery ends after two continuous hours at or above 20.5 °C. Unrecovered cases contribute 48 h. Scenarios that miss their cooling target are listed separately.

Calibration used 5 reached starts on 6 separate dates. The fastest candidate within the energy budget was frozen at b = 1. The same value was used on all ten evaluation dates at all three severities. The primary severity and these evaluation dates were already used in the earlier outage study. They were excluded from boost calibration. Severities share weather dates. The comparison concerns this simulator and selected policy.

| Calibration boost | Boost minus peak, kWh | Energy difference, % | Boost recovery, h |
| --- | --- | --- | --- |
| 0.05 | -0.035 | -0.027 | 8.65 |
| 0.1 | -0.069 | -0.054 | 8.00 |
| 0.15 | -0.023 | -0.018 | 7.65 |
| 0.2 | -0.049 | -0.038 | 7.45 |
| 0.3 | +0.023 | +0.018 | 7.15 |
| 0.4 | +0.063 | +0.049 | 7.05 |
| 0.5 | +0.087 | +0.068 | 6.95 |
| 0.65 | +0.110 | +0.086 | 6.90 |
| 0.8 | +0.124 | +0.096 | 6.90 |
| 1.0 | +0.132 | +0.102 | 6.85 |

## Results on target-reaching starts

| Target °C | Controller | Recovered | Time h | Energy kWh | Underheat °C·h | Overheat °C·h | Observed starts | Modulation variation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 19.5 | Original formula | 8/8 | 5.281 | 109.078 | 2.526 | 0.000 | 1.625 | 4.837 |
| 19.5 | Peak hold | 8/8 | 5.188 | 109.065 | 2.482 | 0.000 | 1.625 | 4.848 |
| 19.5 | Constant boost | 8/8 | 5.062 | 109.169 | 2.368 | 0.000 | 1.625 | 4.937 |
| 18.5 | Original formula | 8/8 | 11.531 | 112.629 | 14.195 | 0.000 | 1.375 | 4.676 |
| 18.5 | Peak hold | 8/8 | 6.406 | 113.392 | 4.427 | 0.000 | 1.375 | 4.721 |
| 18.5 | Constant boost | 8/8 | 5.688 | 113.639 | 3.353 | 0.000 | 1.375 | 4.976 |
| 17.5 | Original formula | 5/8 | 29.656 | 100.942 | 76.886 | 0.000 | 1.250 | 3.142 |
| 17.5 | Peak hold | 8/8 | 8.906 | 117.509 | 11.855 | 0.000 | 1.500 | 5.035 |
| 17.5 | Constant boost | 8/8 | 7.344 | 117.858 | 8.674 | 0.000 | 1.500 | 5.333 |

Differences below are peak hold minus constant boost. Aggregate energy matching is based on the absolute difference of mean energies; the matched-pair count applies the same tolerance on each date.

| Target °C | Mean ΔE kWh | ΔE / peak mean | Mean absolute ΔE kWh | Matched pairs | Mean Δtime h | Δtime in matched pairs h | Peak faster/tied/slower |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 19.5 | -0.104 | -0.096% | 0.104 | 8/8 | +0.125 | +0.125 | 0/4/4 |
| 18.5 | -0.247 | -0.218% | 0.247 | 8/8 | +0.719 | +0.719 | 0/3/5 |
| 17.5 | -0.349 | -0.297% | 0.406 | 7/8 | +1.562 | +0.357 | 0/3/5 |

![Paired differences; circles mark dates and diamonds mark means.](paired.png)

## Overheating and compressor starts

Count transitions from off to on in the native Boolean mod.heaPum.com.isOn sampled before control resumes and at each five-minute integration boundary. This includes the first restart. Sub-five-minute cycles may be missed. Modulation variation is reported separately. Counts below are numbers of paired cases with a larger value under peak hold.

| Target °C | Compared with | Cases | More overheating | More sampled starts |
| --- | --- | --- | --- | --- |
| 19.5 | Constant boost | 8 | 0 | 0 |
| 19.5 | Original formula | 8 | 0 | 0 |
| 18.5 | Constant boost | 8 | 0 | 0 |
| 18.5 | Original formula | 8 | 0 | 0 |
| 17.5 | Constant boost | 8 | 0 | 0 |
| 17.5 | Original formula | 8 | 0 | 2 |

## Paired results

| Target °C | Day | Start °C | Outage h | Δtime h | ΔE kWh | Δunderheat °C·h | Δoverheat °C·h | Δvariation | Δstarts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 19.5 | 1 | 19.43 | 4.50 | +0.00 | -0.030 | +0.044 | +0.000 | -0.012 | 0 |
| 19.5 | 15 | 19.46 | 5.75 | +0.25 | -0.063 | +0.050 | +0.000 | -0.033 | 0 |
| 19.5 | 43 | 19.45 | 3.00 | +0.00 | -0.004 | +0.005 | +0.000 | -0.000 | 0 |
| 19.5 | 117 | 19.45 | 5.00 | +0.00 | -0.043 | +0.081 | +0.000 | -0.019 | 0 |
| 19.5 | 303 | 19.47 | 9.00 | +0.25 | -0.261 | +0.000 | +0.000 | -0.277 | 0 |
| 19.5 | 313 | 19.50 | 6.75 | +0.00 | -0.087 | +0.226 | +0.000 | -0.036 | 0 |
| 19.5 | 347 | 19.46 | 8.50 | +0.25 | -0.232 | +0.509 | +0.000 | -0.266 | 0 |
| 19.5 | 360 | 19.45 | 8.75 | +0.25 | -0.117 | +0.000 | +0.000 | -0.071 | 0 |
| 18.5 | 1 | 18.47 | 8.00 | +0.00 | -0.067 | +0.000 | +0.000 | -0.027 | 0 |
| 18.5 | 15 | 18.46 | 9.25 | +0.00 | -0.032 | +0.000 | +0.000 | -0.025 | 0 |
| 18.5 | 43 | 18.45 | 5.25 | +0.00 | -0.003 | +0.002 | +0.000 | -0.001 | 0 |
| 18.5 | 117 | 18.47 | 22.75 | +0.25 | -0.077 | +0.277 | +0.000 | -0.030 | 0 |
| 18.5 | 303 | 18.48 | 27.00 | +0.50 | -0.159 | +1.229 | +0.000 | -0.287 | 0 |
| 18.5 | 313 | 18.47 | 21.50 | +0.25 | -0.113 | +0.702 | +0.000 | -0.058 | 0 |
| 18.5 | 347 | 18.50 | 22.50 | +3.25 | -0.813 | +5.124 | +0.000 | -0.879 | 0 |
| 18.5 | 360 | 18.48 | 17.00 | +1.50 | -0.712 | +1.259 | +0.000 | -0.727 | 0 |
| 17.5 | 1 | 17.45 | 19.00 | +0.25 | -0.126 | +0.706 | +0.000 | -0.023 | 0 |
| 17.5 | 15 | 17.45 | 20.50 | +0.00 | -0.085 | +0.350 | +0.000 | -0.065 | 0 |
| 17.5 | 43 | 17.43 | 7.75 | +0.00 | -0.002 | +0.000 | +0.000 | -0.001 | 0 |
| 17.5 | 117 | 17.49 | 27.75 | +0.00 | -0.108 | +0.163 | +0.000 | -0.022 | 0 |
| 17.5 | 303 | 17.50 | 47.00 | +10.00 | -1.866 | +19.010 | +0.000 | -1.501 | 0 |
| 17.5 | 313 | 17.48 | 26.50 | +0.25 | +0.229 | +0.297 | +0.000 | -0.001 | 0 |
| 17.5 | 347 | 17.49 | 34.00 | +1.00 | -0.457 | +2.474 | +0.000 | -0.330 | 0 |
| 17.5 | 360 | 17.50 | 28.50 | +1.00 | -0.376 | +2.454 | +0.000 | -0.439 | 0 |

## Cases that did not reach the outage target

| Target °C | Day | Restart °C | Outage h |
| --- | --- | --- | --- |
| 19.5 | 107 | 22.32 | 48.00 |
| 19.5 | 274 | 22.27 | 48.00 |
| 18.5 | 107 | 22.32 | 48.00 |
| 18.5 | 274 | 22.27 | 48.00 |
| 17.5 | 107 | 22.32 | 48.00 |
| 17.5 | 274 | 22.27 | 48.00 |

## Reproduction

Use conda tatneft, the project runtime dependencies, and data/boptest/wrapped.fmu with SHA-256 674b9500c1c89fdbec64f2c053af8ddcd06afebe63bd7c1b7fc708692a11863e. From the repository root run:

    bash heating/run.sh heating.outage_boost experiments/16-12-2026-17-26-53-864
    bash heating/run.sh heating.outage_boost_report experiments/16-12-2026-17-26-53-864
