# ProlifOT-Gym

**An agentic forecasting environment for bioreactor runs.** An agent gets five days of measurements from a cultivated-meat bioreactor run (cell density, glucose and destructive snapshots of cell states), can call forecasting models including [ProlifOT](https://github.com/Athenei-Biosciences/ProlifOT), and must forecast day 12: density with an 80% interval, the day growth stalls, and the probability of reaching a harvest target. Every run is simulated with known ground truth, so the reward is exact and verifiable.

The repository holds the whole experimental loop: task generator, tools, a proper-scoring reward, baselines, an agent loop for any OpenAI-compatible model, evaluation with confidence intervals, trace inspection, failure attribution, a GRPO training ablation, and a [`verifiers`](https://github.com/PrimeIntellect-ai/verifiers) (v1) environment packaged for the Environments Hub.

```bash
pip install -e ".[agent,verifiers,test]"
pytest                                              # 17 tests
python -m prolifot_gym.evaluate --seeds 0-99        # baselines → results/report.md
python -m prolifot_gym.agent --model scripted --seeds 0-99 --out results/traces_scripted.jsonl
python -m prolifot_gym.inspect_traces results/traces_scripted.jsonl --worst 5
python experiments/grpo.py                          # RL ablation → results/grpo.json, results/grpo.png
```

## Findings

100 held-out runs, 25 per regime, mean ± 95% bootstrap CI. Rewards are v2 (below), with v1 alongside. Full tables in [`results/report.md`](results/report.md).

| policy | reward v2 | steady | plateau | accelerating | feed shock | reward v1 | 80% coverage |
|---|---|---|---|---|---|---|---|
| oracle (true parameters) | 0.997 | 0.998 | 0.996 | 0.997 | 0.998 | 0.993 | 100% |
| **GRPO policy** (Dr. GRPO, factored, reward v2) | **0.823 ± 0.008**¹ | | | | | 0.744 | **79%** |
| scripted agent, calibrated intervals | 0.812 ± 0.033 | 0.826 | 0.731 | 0.860 | 0.829 | 0.729 | 78% |
| scripted agent (model + glucose check) | 0.806 ± 0.036 | 0.822 | 0.714 | 0.848 | 0.839 | 0.733 | 52% |
| compartment_trend | 0.646 ± 0.065 | 0.830 | 0.714 | 0.848 | 0.193 | 0.605 | 32% |
| logistic | 0.542 ± 0.056 | 0.375 | 0.437 | 0.919 | 0.437 | 0.508 | 40% |
| prolifot | 0.541 ± 0.066 | 0.840 | 0.661 | 0.471 | 0.193 | 0.510 | 17% |
| exp_last | 0.522 ± 0.067 | 0.881 | 0.738 | 0.273 | 0.197 | 0.482 | 42% |

¹ mean ± std over three training seeds; per-regime numbers in `results/grpo.json`.

1. **No single model wins, and every model is overconfident.** Each baseline is best somewhere and worst somewhere else, and their 80% intervals cover the truth 17–42% of the time. Choosing and correcting models from evidence is the task, which is why it suits an agent.
2. **The agentic gain comes from information no model uses.** In the feed-shock regime glucose runs out after day 6, and every model overshoots by about e^1.2 ≈ 3.3×. A fixed policy that projects glucose use and caps the forecast lifts that regime from 0.19 to 0.84.
3. **ProlifOT fails where its assumption breaks, and the traces say so.** It carries the last interval's switching and growth rates forward, so when switching accelerates it overshoots (median log error +0.34) and loses to a two-compartment model with a rate trend. This simulator is itself two-compartment, which favours that model; a richer cell-state simulator is needed before drawing conclusions about OT forecasting.
4. **The first reward paid for overconfidence; the fix is a proper score kept linear.** Reward v1 passed the interval score through exp(−x/c). Sweeping an interval inflation factor over the same forecasts, v1 peaks at 52–61% coverage of a nominal 80% interval; reward v2, the weighted interval score of the 10/50/90% quantiles used linearly, peaks at 78%. A fitted inflation (1.76, from disjoint seeds 100–299) loses reward under v1 (0.733 → 0.729) and gains under v2 (0.806 → 0.812).
5. **Fixing the reward was necessary but not sufficient: GRPO's advantage normalisation hid the calibration signal.** Training a small policy with GRPO (below), both rewards leave held-out coverage at 59–62%. The calibration gain is worth about 0.002 reward, and dividing each group's advantages by its std reweights tasks so that this small expected gradient is lost. With Dr. GRPO's unnormalised advantages and groups that isolate the interval decision, the policy trained on v2 reaches 79% coverage and the one trained on v1 stops at 69%, at equal reward.

## Next: research proposal

[`docs/PROPOSAL.md`](docs/PROPOSAL.md) sets out the next step: a multi-lineage, single-cell simulator with regime families, and an LLM agent post-trained with prime-rl (Dr. GRPO) and evaluated on regime families it never saw.

## RL training ablation

`experiments/grpo.py` trains a small structured policy with GRPO on runs 1000–1599 and evaluates the greedy policy on the held-out runs 0–99, three training seeds per cell. The policy makes the agent's three decisions from seven features of the observed run: which forecaster to trust, whether to apply the glucose cap, and how much to widen the interval. It is not an LLM; it isolates the reward and algorithm questions an LLM run would inherit, at a scale where every number can be checked (about 5 minutes on 2 CPU cores).

| algorithm | trained on | held-out reward v2 | held-out coverage | mean inflation |
|---|---|---|---|---|
| GRPO | v1 | 0.818 ± 0.005 | 62% ± 3 | 1.16 |
| GRPO | v2 | 0.816 ± 0.003 | 61% ± 2 | 1.18 |
| GRPO, factored groups | v1 | 0.825 ± 0.000 | 59% ± 2 | 1.08 |
| GRPO, factored groups | v2 | 0.822 ± 0.003 | 59% ± 2 | 1.08 |
| Dr. GRPO, factored groups | v1 | 0.821 ± 0.007 | 69% ± 2 | 1.32 |
| **Dr. GRPO, factored groups** | **v2** | **0.823 ± 0.008** | **79% ± 1** | 1.59 |

![Held-out reward and coverage during training](results/grpo.png)

Every variant learns to apply the glucose cap on all feed-shock runs (the cap does nothing when glucose is not projected to run out) and beats the scripted agent. Only the combination of a proper reward and an unbiased policy gradient learns calibrated intervals.

## Evaluating and training LLMs

Not run here: this repository has no model endpoint or GPU. The environment is ready for both.

```bash
# zero-shot evaluation through verifiers (Prime Inference by default; set PRIME_API_KEY)
vf-run prolifot-forecast-env -m <model id> -n 100 -r 4

# or the repository's own agent loop, against any OpenAI-compatible server (vLLM, SGLang, ...)
OPENAI_BASE_URL=<server> OPENAI_API_KEY=<key> python -m prolifot_gym.agent --model <model> --seeds 0-99 --out results/traces_llm.jsonl
python -m prolifot_gym.evaluate --models --traces results/traces_llm.jsonl
```

For RL post-training, point prime-rl or Hosted Training at the environment id. The ablation above says what to use: reward v2, and advantages without std normalisation.

## Environments Hub

`environments/prolifot_forecast_env/` is a self-contained verifiers v1 package (its `__all__` exports the taskset). It depends on `prolifot-gym` from PyPI.

```bash
prime login
cd environments/prolifot_forecast_env && prime env push --visibility PUBLIC
prime env install jimenasegurab/prolifot-forecast-env        # then, anywhere
vf-validate prolifot-forecast-env -n 20 --runtime.type subprocess
```

`vf-validate` passes the gold check (true-parameter forecast scores above 0.95) and the no-op check (no submission scores 0) on every task checked. Not yet pushed to the Hub: the `push to Environments Hub` workflow does it from a Linux runner once a `PRIME_API_KEY` repository secret exists (the prime CLI does not run on native Windows).

## The task

**Simulator** (`sim.py`). Each run is a two-compartment branching process in a 2-D cell-state space: proliferative cells divide at rate μ(t) and switch at rate λ(t) to a differentiated state that no longer divides; glucose is consumed in proportion to biomass, and division slows sharply below 2 mM.

$$P' = (\mu - \lambda)P, \qquad D' = \lambda P, \qquad G' = -q(P + D)$$

Four regimes, hidden from the agent: **steady** (low constant switching), **plateau** (high constant switching), **accelerating** (switching rate rises over time) and **feed shock** (glucose runs out on day 7–9). Parameters are drawn per seed; observations carry 3% density noise, glucose noise and finite snapshots of 150 cells.

**Tools** (`env.py`): `get_run_overview`, `get_measurements`, `get_snapshot(day)`, `run_model(model)`, `submit(...)`, with a budget of 12 calls. Every call is logged with its arguments, result and latency.

**Reward** (`scoring.py`, v2): 0.5 × forecast + 0.25 × stall + 0.25 × target. Forecast is 1 − WIS/0.5, with WIS the weighted interval score (Bracher et al. 2021) of the 10/50/90% quantiles on log density, a proper scoring rule kept linear; stall is exp(−|Δday| / 1.5); target is one minus the Brier score. Malformed submissions score 0. `score(..., version=1)` gives the original reward for comparison.

**Models** (`models.py`): `exp_last` (last-interval growth), `logistic` (curve fit with parameter uncertainty), `prolifot` (unbalanced-OT couplings between snapshots, Markov transport-and-growth forecast), `compartment_trend` (rates estimated per interval from snapshots, with a linear trend in switching), and `oracle` (true parameters, upper bound only).

## Evaluation and failure attribution

`evaluate.py` scores baselines and any traces file on the same seeds and writes per-regime rewards with bootstrap CIs, the reward lost to each term, coverage, bias by regime, and the share of episodes with each failure label:

- **biased_forecast:** the median is off by more than 25% and the interval misses
- **overconfident:** the median is within 25% but the interval misses
- **missed_stall:** the stall day is off by more than 1.5 days
- **wrong_target_call:** `p_meet` is on the wrong side of 0.5

`inspect_traces.py` prints one line per episode (tools called, submission against the truth, labels), the full trace of one seed, or the worst episodes.

## Layout

```
src/prolifot_gym/        sim, scoring, models, env, agent, evaluate, inspect_traces
environments/prolifot_forecast_env/  verifiers v1 package for the Environments Hub
experiments/calibrate.py   interval calibration on disjoint seeds
experiments/grpo.py        GRPO / Dr. GRPO training ablation
results/                   baselines.jsonl, traces_*.jsonl, report.md, grpo.json, grpo.png
```

## License

MIT © Jimena Segura
