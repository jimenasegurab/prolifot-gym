# ProlifOT-Gym evaluation

100 runs, 4 regimes, reward in [0, 1] (mean ± 95% bootstrap CI).

## Reward by regime

| agent | all | steady | plateau | accelerating | feed_shock |
|---|---|---|---|---|---|
| oracle | 0.993 ± 0.001 | 0.994 ± 0.000 | 0.991 ± 0.004 | 0.993 ± 0.001 | 0.994 ± 0.001 |
| scripted | 0.733 ± 0.036 | 0.758 ± 0.074 | 0.630 ± 0.088 | 0.787 ± 0.070 | 0.759 ± 0.040 |
| scripted_calibrated_x1.76 | 0.729 ± 0.034 | 0.746 ± 0.069 | 0.641 ± 0.086 | 0.796 ± 0.065 | 0.733 ± 0.034 |
| compartment_trend | 0.605 ± 0.058 | 0.766 ± 0.074 | 0.630 ± 0.088 | 0.787 ± 0.070 | 0.235 ± 0.055 |
| prolifot | 0.510 ± 0.059 | 0.788 ± 0.045 | 0.587 ± 0.088 | 0.432 ± 0.109 | 0.234 ± 0.055 |
| logistic | 0.508 ± 0.051 | 0.407 ± 0.066 | 0.368 ± 0.077 | 0.862 ± 0.031 | 0.396 ± 0.072 |
| exp_last | 0.482 ± 0.057 | 0.800 ± 0.028 | 0.654 ± 0.073 | 0.234 ± 0.052 | 0.238 ± 0.051 |

## Where the reward is lost

Mean loss per reward term (weight × (1 − term)), and the share of episodes with each failure.

| agent | forecast | stall | target | biased_forecast | overconfident | missed_stall | wrong_target_call | coverage (80% nominal) | median log error |
|---|---|---|---|---|---|---|---|---|---|
| oracle | 0.006 | 0.000 | 0.001 | 0% | 0% | 0% | 0% | 100% | +0.00 |
| scripted | 0.167 | 0.075 | 0.024 | 23% | 25% | 16% | 9% | 52% | +0.02 |
| scripted_calibrated_x1.76 | 0.172 | 0.075 | 0.024 | 16% | 6% | 16% | 9% | 78% | +0.02 |
| compartment_trend | 0.228 | 0.127 | 0.040 | 45% | 23% | 41% | 15% | 32% | +0.07 |
| prolifot | 0.280 | 0.150 | 0.059 | 63% | 20% | 50% | 23% | 17% | +0.31 |
| logistic | 0.269 | 0.174 | 0.049 | 44% | 16% | 56% | 23% | 40% | -0.20 |
| exp_last | 0.300 | 0.153 | 0.066 | 58% | 0% | 51% | 31% | 42% | +0.48 |

## Bias by regime (median log error of the forecast; + means too high)

| agent | steady | plateau | accelerating | feed_shock |
|---|---|---|---|---|
| oracle | +0.00 | +0.00 | +0.00 | +0.00 |
| scripted | -0.11 | -0.01 | +0.04 | +0.10 |
| scripted_calibrated_x1.76 | -0.11 | -0.01 | +0.04 | +0.10 |
| compartment_trend | -0.11 | -0.01 | +0.04 | +1.14 |
| prolifot | +0.11 | +0.07 | +0.34 | +1.27 |
| logistic | -0.82 | -0.31 | +0.03 | +0.40 |
| exp_last | +0.12 | +0.26 | +0.71 | +1.27 |
