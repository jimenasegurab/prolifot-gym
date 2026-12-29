# prolifot-forecast-env

A verifiers (v1) environment from [ProlifOT-Gym](https://github.com/jimenasegurab/prolifot-gym). Each task is a simulated cultivated-meat bioreactor run with known ground truth. The agent reads densities, glucose and cell-state snapshots for days 0–6, can run forecasting models (exponential, logistic, a two-compartment model and ProlifOT), and submits a forecast for day 12: median and 80% interval of cell density, the day growth stalls, and the probability of reaching a harvest target.

**Tools:** `get_run_overview`, `get_measurements`, `get_snapshot(day)`, `run_model(model)`, `submit(median, lo, hi, stall_day, p_meet)`.

**Reward (v2):** 0.5 × forecast + 0.25 × stall + 0.25 × target. Forecast is 1 − WIS/0.5, with WIS the weighted interval score of the 10/50/90% quantiles on log density (a proper scoring rule, kept linear so it pays for calibration). Stall is exp(−|Δday|/1.5). Target is one minus the Brier score.

**Metrics:** `interval_covers_truth`, `tool_calls`.

```bash
prime env install jimenasegurab/prolifot-forecast-env
vf-validate prolifot-forecast-env -n 20 --runtime.type subprocess
vf-run prolifot-forecast-env -m <model> -n 100 -r 4
```

Tasks are an infinite stream of seeded runs (seed = task index), across four regimes hidden from the agent: steady growth, plateau, accelerating differentiation and glucose depletion after day 6.
