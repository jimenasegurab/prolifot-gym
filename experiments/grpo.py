"""GRPO on a structured forecasting policy: does the reward fix change what RL learns?

The policy makes the three decisions an agent makes in this environment, from
seven features of the observed run:
    model      which forecaster to trust: exp_last, logistic or compartment_trend
    cap        whether to apply the glucose-depletion cap
    inflation  how much to widen the 80% interval: 0.5, 0.75, 1, 1.5, 2 or 3 (log space)
Each decision is a softmax head, linear in the features. Training is GRPO
(Shao et al. 2024): for every task, sample a group of G actions, use the reward
minus the group mean, over the group std, as the advantage, and ascend
advantage * grad log pi. No value function, no KL term (the policy is tiny).

Ablation (three training seeds per cell): reward v1 (improper, exp-transformed
interval score) vs reward v2 (linear weighted interval score), and one GRPO group
for all heads vs factored groups (model and cap from one group; inflation from a
second group with model and cap held fixed, so its advantage isolates inflation),
and, for factored groups, GRPO's std-normalised advantages vs Dr. GRPO's raw ones.
Train on runs 1000-1599, evaluate the greedy policy on held-out runs 0-99.

    python experiments/grpo.py            # ~5 min on 2 CPU cores, writes results/grpo.json and results/grpo.png

This is not LLM training; it isolates the reward-design question the LLM run
would inherit, at a scale where every number can be checked.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from prolifot_gym.agent import depletion_day, glucose_cap
from prolifot_gym.models import compartment_trend, exp_last, logistic
from prolifot_gym.scoring import score
from prolifot_gym.sim import REGIMES, make_run

MODELS = ("exp_last", "logistic", "compartment_trend")
INFLATION = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
HEADS = {"model": len(MODELS), "cap": 2, "inflation": len(INFLATION)}
TRAIN, TEST = range(1000, 1600), range(0, 100)
OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def _prep(seed):
    run = make_run(seed)
    d, N, G = list(run.obs_days), run.density_obs, run.glucose_obs
    r = np.diff(np.log(N)) / np.diff(d)
    p = [float(np.mean(s[:, 0] > 0.5)) for s in run.snapshots]
    t_dep = depletion_day(d, N, G)
    feats = [1.0, r[-1], r[-1] - r[-2], 0.0 if t_dep is None else (12 - t_dep) / 6, p[-1], p[-1] - p[-2],
             math.log(run.target / N[-1])]
    base = {"exp_last": exp_last(run, seed), "logistic": logistic(run, seed),
            "compartment_trend": compartment_trend(run, seed)}
    return {"seed": seed, "regime": run.regime, "x": feats, "base": base, "days": d, "dens": N, "glu": G,
            "truth": run.truth, "target": run.target}


def load_tasks():
    path = os.path.join(OUT, "grpo_cache.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        tasks = {s: t for s, t in zip(list(TRAIN) + list(TEST), ex.map(_prep, list(TRAIN) + list(TEST), chunksize=8))}
    pickle.dump(tasks, open(path, "wb"))
    return tasks


def submission(task, a):
    sub = {k: task["base"][MODELS[a["model"]]][k] for k in ("median", "lo", "hi", "stall_day", "p_meet")}
    if a["cap"] == 1:
        sub, _ = glucose_cap(sub, task["days"], task["dens"], task["glu"], task["target"])
    k = INFLATION[a["inflation"]]
    m = math.log(sub["median"])
    sub["lo"] = math.exp(m - k * (m - math.log(sub["lo"])))
    sub["hi"] = math.exp(m + k * (math.log(sub["hi"]) - m))
    return sub


def reward(task, a, version):
    return score(submission(task, a), task["truth"], task["target"], version)


class Policy:
    def __init__(self, d, rng):
        self.W = {h: rng.normal(0, 0.01, size=(n, d)) for h, n in HEADS.items()}
        self.m = {h: np.zeros_like(w) for h, w in self.W.items()}
        self.v = {h: np.zeros_like(w) for h, w in self.W.items()}
        self.t = 0

    def probs(self, x):
        out = {}
        for h, W in self.W.items():
            z = W @ x
            e = np.exp(z - z.max())
            out[h] = e / e.sum()
        return out

    def sample(self, x, rng):
        return {h: int(rng.choice(len(p), p=p)) for h, p in self.probs(x).items()}

    def greedy(self, x):
        return {h: int(np.argmax(p)) for h, p in self.probs(x).items()}

    def update(self, grads, lr=0.05, b1=0.9, b2=0.999):  # Adam, ascent
        self.t += 1
        for h, g in grads.items():
            self.m[h] = b1 * self.m[h] + (1 - b1) * g
            self.v[h] = b2 * self.v[h] + (1 - b2) * g * g
            mh, vh = self.m[h] / (1 - b1**self.t), self.v[h] / (1 - b2**self.t)
            self.W[h] += lr * mh / (np.sqrt(vh) + 1e-8)


def evaluate(policy, tasks, mu, sd):
    rows = []
    for s in TEST:
        t = tasks[s]
        a = policy.greedy((np.array(t["x"]) - mu) / sd)
        r2, r1 = reward(t, a, 2), reward(t, a, 1)
        y = t["truth"]["N_final"]
        sub = submission(t, a)
        rows.append({"seed": s, "regime": t["regime"], "action": a, "v2": r2["reward"], "v1": r1["reward"],
                     "covered": sub["lo"] <= y <= sub["hi"]})
    return rows


def train(tasks, version, seed, iters=300, batch=32, group=8, factored=False, std_norm=True):
    rng = np.random.default_rng(seed)
    X = np.array([tasks[s]["x"] for s in TRAIN])
    mu, sd = X.mean(0), X.std(0) + 1e-8
    mu[0], sd[0] = 0.0, 1.0
    pol = Policy(X.shape[1], rng)
    curve = []
    for it in range(iters + 1):
        if it % 25 == 0:
            rows = evaluate(pol, tasks, mu, sd)
            curve.append({"iter": it, "test_v2": float(np.mean([r["v2"] for r in rows])),
                          "test_v1": float(np.mean([r["v1"] for r in rows])),
                          "coverage": float(np.mean([r["covered"] for r in rows]))})
        if it == iters:
            break
        grads = {h: np.zeros_like(w) for h, w in pol.W.items()}
        for s in rng.choice(list(TRAIN), size=batch, replace=False):
            t = tasks[int(s)]
            x = (np.array(t["x"]) - mu) / sd
            P = pol.probs(x)
            groups = []
            acts = [pol.sample(x, rng) for _ in range(group)]
            if factored:
                # model and cap from one group; inflation from a second group in which
                # model and cap are held fixed, so its advantage measures inflation alone
                groups.append((acts, ("model", "cap")))
                fixed = acts[0]
                groups.append(([{**fixed, "inflation": pol.sample(x, rng)["inflation"]} for _ in range(group)],
                               ("inflation",)))
            else:
                groups.append((acts, tuple(HEADS)))
            for g_acts, heads in groups:
                rs = np.array([reward(t, a, version)["reward"] for a in g_acts])
                if rs.std() < 1e-9:
                    continue
                # GRPO divides by the group std; Dr. GRPO (Liu et al. 2025) does not,
                # which keeps the update an unbiased estimate of the expected-reward gradient
                adv = (rs - rs.mean()) / (rs.std() if std_norm else 1.0)
                for a, A in zip(g_acts, adv):
                    for h in heads:
                        g = -P[h].copy()
                        g[a[h]] += 1.0  # d log softmax / d logits
                        grads[h] += A * np.outer(g, x) / (batch * group)
        pol.update(grads)
    return pol, curve, evaluate(pol, tasks, mu, sd)


VARIANTS = {"grpo": dict(factored=False, std_norm=True),
            "grpo_factored": dict(factored=True, std_norm=True),
            "dr_grpo_factored": dict(factored=True, std_norm=False)}


def _job(args):
    version, seed, variant = args
    tasks = load_tasks()
    pol, curve, rows = train(tasks, version, seed, **VARIANTS[variant])
    return {"reward_version": version, "seed": seed, "variant": variant, "curve": curve, "test": rows}


def summarise(runs):
    out = {}
    for var in VARIANTS:
      for v in (1, 2):
        rs = [r for r in runs if r["reward_version"] == v and r["variant"] == var]
        if not rs:
            continue
        cell = lambda f: (float(np.mean([f(r) for r in rs])), float(np.std([f(r) for r in rs])))
        rows = [row for r in rs for row in r["test"]]
        out[f"{var}/reward_v{v}"] = {
            "test_reward_v2": cell(lambda r: np.mean([x["v2"] for x in r["test"]])),
            "test_reward_v1": cell(lambda r: np.mean([x["v1"] for x in r["test"]])),
            "coverage": cell(lambda r: np.mean([x["covered"] for x in r["test"]])),
            "mean_inflation": cell(lambda r: np.mean([INFLATION[x["action"]["inflation"]] for x in r["test"]])),
            "cap_rate_feed_shock": cell(lambda r: np.mean([x["action"]["cap"] for x in r["test"] if x["regime"] == "feed_shock"])),
            "cap_rate_other": cell(lambda r: np.mean([x["action"]["cap"] for x in r["test"] if x["regime"] != "feed_shock"])),
            "model_choice": {m: float(np.mean([MODELS[x["action"]["model"]] == m for x in rows])) for m in MODELS},
            "reward_v2_by_regime": {g: float(np.mean([x["v2"] for x in rows if x["regime"] == g])) for g in REGIMES},
        }
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    load_tasks()
    variants = sys.argv[1:] or list(VARIANTS)
    jobs = [(v, s, var) for var in variants for v in (1, 2) for s in (0, 1, 2)]
    with ProcessPoolExecutor(os.cpu_count() or 1) as ex:
        runs = list(ex.map(_job, jobs))
    summary = summarise(runs)
    json.dump({"summary": summary, "runs": runs}, open(os.path.join(OUT, "grpo.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = [v for v in VARIANTS if any(r["variant"] == v for r in runs)]
    fig, ax = plt.subplots(len(names), 2, figsize=(10, 3.2 * len(names)), sharex=True, squeeze=False)
    for r in runs:
        row = names.index(r["variant"])
        c = "#c2185b" if r["reward_version"] == 2 else "#7a6f9b"
        it = [p["iter"] for p in r["curve"]]
        ax[row, 0].plot(it, [p["test_v2"] for p in r["curve"]], color=c, alpha=0.8)
        ax[row, 1].plot(it, [p["coverage"] for p in r["curve"]], color=c, alpha=0.8)
    for row, name in enumerate(names):
        ax[row, 0].set_title(f"{name}: held-out reward (v2)")
        ax[row, 1].set_title(f"{name}: held-out 80% coverage")
        ax[row, 1].axhline(0.8, ls="--", color="grey", lw=1)
    for a in ax[-1]:
        a.set_xlabel("GRPO iteration")
    ax[0, 0].plot([], [], color="#7a6f9b", label="trained on reward v1")
    ax[0, 0].plot([], [], color="#c2185b", label="trained on reward v2")
    ax[0, 0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grpo.png"), dpi=150)


if __name__ == "__main__":
    sys.exit(main())
