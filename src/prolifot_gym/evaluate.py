"""Evaluate baselines and agents, with confidence intervals and failure attribution.

    python -m prolifot_gym.evaluate --seeds 0-99 --out results/
    python -m prolifot_gym.evaluate --traces results/traces_llm.jsonl --out results/

Writes results/baselines.jsonl and results/report.md.

Failure attribution: every episode's reward loss (1 - reward) is split into the
three reward terms, and each episode is labelled with its dominant failure:
    biased_forecast   median off by more than 25% and the interval misses
    overconfident     median within 25% but the interval misses
    missed_stall      stall day off by more than 1.5 days
    wrong_target_call p_meet on the wrong side of 0.5
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .agent import parse_seeds
from .models import MODELS
from .scoring import WEIGHTS, score
from .sim import REGIMES, make_run


def _eval_one(args):
    model, seed = args
    run = make_run(seed)
    sub = MODELS[model](run, rng=seed)
    res = score(sub, run.truth, run.target)
    return {"agent": model, "seed": seed, "regime": run.regime, "submission": sub,
            "truth": run.truth, "target": run.target, "result": res}


def failure_labels(rec) -> list[str]:
    r, sub, truth = rec["result"], rec["submission"] or {}, rec["truth"]
    if not r.get("valid"):
        return ["invalid"]
    labels = []
    if not r["covered"]:
        labels.append("biased_forecast" if abs(r["log_error"]) > np.log(1.25) else "overconfident")
    if abs(r["stall_error"]) > 1.5:
        labels.append("missed_stall")
    if (sub["p_meet"] >= 0.5) != truth["meets_target"]:
        labels.append("wrong_target_call")
    return labels


def rescore(rec):
    """Score a stored submission under both reward versions (no model is re-run)."""
    if rec.get("submission"):
        rec["result"] = score(rec["submission"], rec["truth"], rec["target"], version=2)
        rec["result_v1"] = score(rec["submission"], rec["truth"], rec["target"], version=1)
    return rec


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), 0.0
    b = np.random.default_rng(0).choice(x, size=(2000, len(x))).mean(1)
    return float(x.mean()), float((np.quantile(b, 0.975) - np.quantile(b, 0.025)) / 2)


def report(records, path):
    by = defaultdict(list)
    for r in records:
        by[r["agent"]].append(r)
    agents = sorted(by, key=lambda a: -np.mean([r["result"]["reward"] for r in by[a]]))
    L = ["# ProlifOT-Gym evaluation", "",
         f"{len({r['seed'] for r in records})} runs, {len(REGIMES)} regimes, reward in [0, 1] (mean ± 95% bootstrap CI).", "",
         "## Reward by regime", "",
         "Reward v2 (proper, default); the last column is the same submissions under reward v1.", "",
         "| agent | all | " + " | ".join(REGIMES) + " | all (v1) |", "|---|---|" + "---|" * len(REGIMES) + "---|"]
    for a in agents:
        rs = by[a]
        cells = ["%.3f ± %.3f" % ci95([r["result"]["reward"] for r in rs])]
        for g in REGIMES:
            cells.append("%.3f ± %.3f" % ci95([r["result"]["reward"] for r in rs if r["regime"] == g]))
        cells.append("%.3f" % np.mean([r.get("result_v1", r["result"])["reward"] for r in rs]))
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    L += ["", "## Where the reward is lost", "",
          "Mean loss per reward term (weight × (1 − term)), and the share of episodes with each failure.", "",
          "| agent | forecast | stall | target | biased_forecast | overconfident | missed_stall | wrong_target_call | coverage (80% nominal) | median log error |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in agents:
        rs = [r for r in by[a] if r["result"].get("valid")]
        loss = {k: np.mean([WEIGHTS[k] * (1 - r["result"][k]) for r in rs]) for k in WEIGHTS}
        labs = [failure_labels(r) for r in by[a]]
        share = {k: np.mean([k in l for l in labs]) for k in ("biased_forecast", "overconfident", "missed_stall", "wrong_target_call")}
        cov = np.mean([r["result"]["covered"] for r in rs])
        mle = np.median([r["result"]["log_error"] for r in rs])
        L.append(f"| {a} | {loss['forecast']:.3f} | {loss['stall']:.3f} | {loss['target']:.3f} | "
                 + " | ".join(f"{share[k]:.0%}" for k in share) + f" | {cov:.0%} | {mle:+.2f} |")
    L += ["", "## Bias by regime (median log error of the forecast; + means too high)", "",
          "| agent | " + " | ".join(REGIMES) + " |", "|---|" + "---|" * len(REGIMES)]
    for a in agents:
        cells = []
        for g in REGIMES:
            e = [r["result"]["log_error"] for r in by[a] if r["regime"] == g and r["result"].get("valid")]
            cells.append(f"{np.median(e):+.2f}" if e else "–")
        L.append(f"| {a} | " + " | ".join(cells) + " |")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Evaluate ProlifOT-Gym baselines and agent traces")
    ap.add_argument("--seeds", default="0-99")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--traces", nargs="*", default=[], help="agent traces.jsonl files to include")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(a.out, "baselines.jsonl")
    records = []
    if a.models:
        jobs = [(m, s) for m in a.models for s in parse_seeds(a.seeds)]
        with ProcessPoolExecutor(a.workers) as ex, open(cache, "w") as f:
            for rec in ex.map(_eval_one, jobs, chunksize=1):
                records.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
    elif os.path.exists(cache):
        records = [json.loads(l) for l in open(cache)]
    for t in a.traces:
        records += [json.loads(l) for l in open(t)]
    records = [rescore(r) for r in records]
    print(report(records, os.path.join(a.out, "report.md")))


if __name__ == "__main__":
    main()
