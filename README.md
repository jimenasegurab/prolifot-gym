# ProlifOT-Gym

**An agentic forecasting environment for bioreactor runs.** An agent gets five days of measurements from a cultivated-meat bioreactor run (cell density, glucose and destructive snapshots of cell states), can call forecasting models including [ProlifOT](https://github.com/Athenei-Biosciences/ProlifOT), and must forecast day 12: density with an 80% interval, the day growth stalls, and the probability of reaching a harvest target. Every run is simulated with known ground truth, so the reward is exact and verifiable.

The repository holds the whole experimental loop: task generator, tools, reward, baselines, an agent loop for any OpenAI-compatible model, evaluation with confidence intervals, trace inspection, failure attribution, and a [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) (v1) taskset for RL training.

```bash
pip install -e ".[agent,verifiers,test]"
pytest                                              # 15 tests
python -m prolifot_gym.evaluate --seeds 0-99        # baselines → results/report.md
python -m prolifot_gym.agent --model scripted --seeds 0-99 --out results/traces_scripted.jsonl
python -m prolifot_gym.inspect_traces results/traces_scripted.jsonl --worst 5
```

## Findings so far

100 held-out runs, 25 per regime, reward in [0, 1], mean ± 95% bootstrap CI. Full tables in [`results/report.md`](results/report.md).

| policy | all | steady | plateau | accelerating | feed shock | 80% interval coverage |
|---|---|---|---|---|---|---|
| oracle (true parameters) | 0.993 | 0.994 | 0.991 | 0.993 | 0.994 | 100% |
| **scripted agent** (model + glucose check) | **0.733 ± 0.036** | 0.758 | 0.630 | 0.787 | **0.759** | 52% |
| scripted agent, calibrated intervals | 0.729 ± 0.034 | 0.746 | 0.641 | 0.796 | 0.733 | **78%** |
| compartment_trend | 0.605 ± 0.058 | 0.766 | 0.630 | 0.787 | 0.235 | 32% |
| prolifot | 0.510 ± 0.059 | 0.788 | 0.587 | 0.432 | 0.234 | 17% |
| logistic | 0.508 ± 0.051 | 0.407 | 0.368 | 0.862 | 0.396 | 40% |
| exp_last | 0.482 ± 0.057 | 0.800 | 0.654 | 0.234 | 0.238 | 42% |

1. **No single model wins, and every model is overconfident.** Each baseline is best somewhere and worst somewhere else, and their 80% intervals cover the truth 17–42% of the time. Choosing and correcting models from evidence is the task, which is why it suits an agent.
2. **The agentic gain comes from information no model uses.** In the feed-shock regime glucose runs out after day 6; every model overshoots by about e^1.2 ≈ 3.3×. A fixed policy that projects glucose use and caps the forecast lifts that regime from 0.24 to 0.76 and the total from 0.61 to 0.73.
3. **ProlifOT fails where its assumption breaks, and the traces say so.** It carries the last interval's switching and growth rates forward, so when switching accelerates it overshoots (median log error +0.34) and loses to a two-compartment model with a rate trend. This simulator is itself two-compartment, which favours that model; a richer cell-state simulator is needed before drawing conclusions about OT forecasting.
4. **Calibration is not rewarded enough.** Inflating intervals by a factor fitted on disjoint seeds (100–299) raises held-out coverage from 52% to 78% but leaves reward flat (0.733 → 0.729). Under this reward an RL policy has little reason to be calibrated, so the reward needs reweighting (or a proper scoring rule on the full predictive distribution) before training.

No LLM results yet: the agent loop is tested with a mock client, but this repository has not been run against a model. `python -m prolifot_gym.agent --model <name>` with `OPENAI_API_KEY` (and `OPENAI_BASE_URL` for any OpenAI-compatible server) produces traces the evaluation reads directly.

## The task

**Simulator** (`sim.py`). Each run is a two-compartment branching process in a 2-D cell-state space: proliferative cells divide at rate μ(t) and switch at rate λ(t) to a differentiated state that no longer divides; glucose is consumed in proportion to biomass, and division slows sharply below 2 mM.

$$P' = (\mu - \lambda)P, \qquad D' = \lambda P, \qquad G' = -q(P + D)$$

Four regimes, hidden from the agent: **steady** (low constant switching), **plateau** (high constant switching), **accelerating** (switching rate rises over time) and **feed shock** (glucose runs out on day 7–9). Parameters are drawn per seed; observations carry 3% density noise, glucose noise and finite snapshots of 150 cells.

**Tools** (`env.py`): `get_run_overview`, `get_measurements`, `get_snapshot(day)`, `run_model(model)`, `submit(...)`, with a budget of 12 calls. Every call is logged with its arguments, result and latency.

**Reward** (`scoring.py`): 0.4 × forecast + 0.3 × stall + 0.3 × target. Forecast combines the median's log error and the 80% interval score (Gneiting & Raftery 2007) on log density; stall is exp(−|Δday| / 1.5); target is one minus the Brier score. Malformed submissions score 0.

**Models** (`models.py`): `exp_last` (last-interval growth), `logistic` (curve fit with parameter uncertainty), `prolifot` (unbalanced-OT couplings between snapshots, Markov transport-and-growth forecast), `compartment_trend` (rates estimated per interval from snapshots, with a linear trend in switching), and `oracle` (true parameters, upper bound only).

## Evaluation and failure attribution

`evaluate.py` scores baselines and any traces file on the same seeds and writes per-regime rewards with bootstrap CIs, the reward lost to each term, coverage, bias by regime, and the share of episodes with each failure label:

- **biased_forecast:** the median is off by more than 25% and the interval misses
- **overconfident:** the median is within 25% but the interval misses
- **missed_stall:** the stall day is off by more than 1.5 days
- **wrong_target_call:** `p_meet` is on the wrong side of 0.5

`inspect_traces.py` prints one line per episode (tools called, submission against the truth, labels), the full trace of one seed, or the worst episodes.

## Training with verifiers

`prolifot_forecast_env` is a `verifiers` v1 taskset (an infinite stream of seeded runs), with the tools served over MCP and the same reward:

```bash
vf-validate prolifot-forecast-env -n 20 --runtime.type subprocess   # gold and no-op checks, no model
vf-run prolifot-forecast-env ...                                     # rollouts with a model
```

The gold check (true-parameter forecast scores above 0.95) and the no-op check (no submission scores 0) pass on all tasks checked; rollouts with a model have not been run here.

## Layout

```
src/prolifot_gym/        sim, scoring, models, env, agent, evaluate, inspect_traces
src/prolifot_forecast_env/  verifiers v1 taskset and MCP toolset
experiments/calibrate.py interval calibration on disjoint seeds
results/                 baselines.jsonl, traces_*.jsonl, report.md
```

## License

MIT © Jimena Segura
