# ProlifOT-Gym: research proposal

Jimena Segura · December 28, 2026

## Summary

I propose to turn ProlifOT-Gym from a two-compartment forecasting environment into a multi-lineage, single-cell simulator, and to train an LLM agent on it with prime-rl so that it forecasts bioreactor regimes it has never seen. The question is whether RL post-training teaches an agent to diagnose *which* dynamics a culture follows and pick its tools accordingly, or only to fit the regimes it was trained on.

The work would deliver three things: an open simulator and environment on the Environments Hub, a trained agent with held-out-regime results against honest baselines, and a written account of what generalised and what did not.

## What exists today

[ProlifOT-Gym](https://github.com/jimenasegurab/prolifot-gym) is a working agentic environment: procedural bioreactor runs with known ground truth, five tools, a proper-scoring reward, baselines, trace-level failure attribution, a GRPO ablation and a verifiers v1 package. It builds on two libraries published on PyPI, [atheneiot](https://pypi.org/project/atheneiot/) and [prolifot](https://pypi.org/project/prolifot/). All numbers below are on 100 held-out runs.

| Policy | Reward (v2) | 80% interval coverage |
| --- | --- | --- |
| Oracle (true parameters) | 0.997 | 100% |
| GRPO policy (Dr. GRPO, factored groups, reward v2) | 0.823 | 79% |
| Scripted agent (model + glucose check) | 0.806 | 52% |
| Best single forecaster (compartment_trend) | 0.646 | 32% |
| ProlifOT forecaster | 0.541 | 17% |

Four results shape this proposal:

1. No single forecaster wins in every regime, and all are overconfident; choosing and correcting models from evidence is the task.
2. The agentic gain comes from information no model uses: projecting glucose lifts the feed-shock regime from 0.19 to 0.84.
3. The first reward paid for overconfidence because an exp transform made it improper; a linear weighted interval score fixed it.
4. With that fix, standard GRPO still left coverage at 59–62%; Dr. GRPO with groups that isolate the interval decision reached 79%, the nominal 80%.

The environment has not yet been run against an LLM; that baseline is the first step of the plan.

## The bottleneck: the simulator is too simple to test generalisation

The ProlifOT forecaster overshoots when differentiation accelerates (median log error +0.34) and loses to a two-compartment model with a rate trend. That result says less about optimal transport than about the environment: the simulator is itself two-compartment, so the model that shares its structure wins.

This caps what RL can show here. A policy that scores well on four hand-written regimes may have learned the regimes, not the skill of reading a culture's dynamics from data. Real cultures have continuous cell states, several lineages, regime changes mid-run and partial observation, and none of that is in the current tasks.

## Proposal: a single-cell simulator and an agent trained to generalise

**Simulator.** Replace the two compartments with cells on a continuous state manifold. Each cell drifts and diffuses on a potential landscape and divides or dies at state-dependent rates, which is the drift–diffusion–growth process ProlifOT already models. Regimes become *families* sampled from a distribution rather than four fixed cases:

- lineage trees with 1 to 4 fates, branching at random times
- switching and growth rates that drift during the run
- feed and oxygen limits that couple growth to the medium
- interventions mid-run (a feed change, a passage)
- measurements with realistic sparsity: few timepoints, a few hundred cells per snapshot, noisy counts

**Environment.** The same tools and verifiable reward, plus tools an expert would use on single-cell data: a Waddington-OT trajectory fit, cluster and lineage summaries, and a budget-limited request for one extra measurement. Reward v2 stays: a proper score on the forecast, the stall day and the target call.

**Training.** Post-train an open-weights model (Qwen3 or INTELLECT-3 class) with prime-rl on families A, evaluate on held-out families B. Following the ablation, use Dr. GRPO advantages without std normalisation, and compare against standard GRPO as a controlled ablation at LLM scale.

## Experiments and evaluation

The headline result is the gap between in-distribution and held-out regime families, for each policy below, with 95% bootstrap intervals over seeds.

| Policy | What it tests |
| --- | --- |
| Oracle (true simulator parameters) | Ceiling |
| Best fixed forecaster, and cross-validated selection among them | What tools alone achieve |
| Scripted expert policy | What hand-written domain knowledge achieves |
| Base LLM, zero-shot | What the model brings before training |
| LLM after RL on families A | Whether RL adds a transferable skill |

Metrics: reward v2 and its three terms, 80% interval coverage, stall-day error, and trace-level failure labels (biased forecast, overconfident, missed stall, wrong target call) by regime family. For the trained agent I will also read traces for *how* it decides: which tools it calls, in which regime, and whether its stated reasoning matches the data it saw.

Two questions decide whether the result holds up:

1. **Does the agent generalise or memorise?** Held-out families differ in lineage count and rate drift, not just in parameters.
2. **Is the gain from RL or from the tools?** The same tools are given to every policy, so a gain over cross-validated selection is attributable to the policy.

## Plan, compute and risks

The work runs in four phases over 12 weeks, and each phase ends at a gate that must pass before the next begins.

![Twelve weeks: baseline, simulator, training, held-out test](residency-plan.png)

The training phase is the only one that needs GPUs; the simulator and evaluation run on CPU. Compute is sized during phase 1 from the zero-shot traces (tokens per episode times episodes per update).

| Risk | Fallback |
| --- | --- |
| The zero-shot LLM already matches the scripted policy, leaving little for RL to add | Harder families (more lineages, sparser data, a measurement budget) before training |
| Reward hacking: the agent exploits the scorer instead of forecasting | Trace review each phase; the proper score and held-out families limit it |
| The simulator is unrealistic | Calibrate rates against public time-course single-cell data before phase 3 |
| RL gains do not transfer to held-out families | Report it as the finding, with the traces that show why |
