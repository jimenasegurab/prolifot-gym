# ProlifOT-Gym evaluation

100 runs, 4 regimes, reward in [0, 1] (mean ± 95% bootstrap CI).

## Reward by regime

Reward v2 (proper, default); the last column is the same submissions under reward v1.

| agent | all | steady | plateau | accelerating | feed_shock | all (v1) |
|---|---|---|---|---|---|---|
| oracle | 0.997 ± 0.001 | 0.998 ± 0.000 | 0.996 ± 0.003 | 0.997 ± 0.000 | 0.998 ± 0.000 | 0.993 |
| scripted_calibrated_x1.76 | 0.812 ± 0.033 | 0.826 ± 0.076 | 0.731 ± 0.083 | 0.860 ± 0.057 | 0.829 ± 0.029 | 0.729 |
| scripted | 0.806 ± 0.036 | 0.822 ± 0.082 | 0.714 ± 0.088 | 0.848 ± 0.065 | 0.839 ± 0.037 | 0.733 |
| compartment_trend | 0.646 ± 0.065 | 0.830 ± 0.083 | 0.714 ± 0.088 | 0.848 ± 0.065 | 0.193 ± 0.046 | 0.605 |
| logistic | 0.542 ± 0.056 | 0.375 ± 0.075 | 0.437 ± 0.089 | 0.919 ± 0.020 | 0.437 ± 0.092 | 0.508 |
| prolifot | 0.541 ± 0.066 | 0.840 ± 0.054 | 0.661 ± 0.089 | 0.471 ± 0.129 | 0.193 ± 0.046 | 0.510 |
| exp_last | 0.522 ± 0.067 | 0.881 ± 0.027 | 0.738 ± 0.076 | 0.273 ± 0.074 | 0.197 ± 0.043 | 0.482 |

## Where the reward is lost

Mean loss per reward term (weight × (1 − term)), and the share of episodes with each failure.

| agent | forecast | stall | target | biased_forecast | overconfident | missed_stall | wrong_target_call | coverage (80% nominal) | median log error |
|---|---|---|---|---|---|---|---|---|---|
| oracle | 0.002 | 0.000 | 0.000 | 0% | 0% | 0% | 0% | 100% | +0.00 |
| scripted_calibrated_x1.76 | 0.106 | 0.063 | 0.020 | 16% | 6% | 16% | 9% | 78% | +0.02 |
| scripted | 0.111 | 0.063 | 0.020 | 23% | 25% | 16% | 9% | 52% | +0.02 |
| compartment_trend | 0.215 | 0.106 | 0.033 | 45% | 23% | 41% | 15% | 32% | +0.07 |
| logistic | 0.272 | 0.145 | 0.041 | 44% | 16% | 56% | 23% | 40% | -0.20 |
| prolifot | 0.284 | 0.125 | 0.050 | 63% | 20% | 50% | 23% | 17% | +0.31 |
| exp_last | 0.296 | 0.127 | 0.055 | 58% | 0% | 51% | 31% | 42% | +0.48 |

## Bias by regime (median log error of the forecast; + means too high)

| agent | steady | plateau | accelerating | feed_shock |
|---|---|---|---|---|
| oracle | +0.00 | +0.00 | +0.00 | +0.00 |
| scripted_calibrated_x1.76 | -0.11 | -0.01 | +0.04 | +0.10 |
| scripted | -0.11 | -0.01 | +0.04 | +0.10 |
| compartment_trend | -0.11 | -0.01 | +0.04 | +1.14 |
| logistic | -0.82 | -0.31 | +0.03 | +0.40 |
| prolifot | +0.11 | +0.07 | +0.34 | +1.27 |
| exp_last | +0.12 | +0.26 | +0.71 | +1.27 |
