"""Agents that act in the environment.

LLMAgent talks to any OpenAI-compatible chat API with tool calling (OpenAI, vLLM,
SGLang, Prime Intellect inference, ...). ScriptedAgent is a fixed policy used as a
baseline and to test the plumbing without a model.

    python -m prolifot_gym.agent --model gpt-4.1-mini --seeds 0-19 --out results/traces_llm.jsonl
    (reads OPENAI_API_KEY and, optionally, OPENAI_BASE_URL)
"""
from __future__ import annotations

import argparse
import json
import os

from .env import SYSTEM_PROMPT, TOOLS, Episode, dumps


def depletion_day(days, dens, glu, crit=2.0, horizon=12.0):
    """Project glucose forward, with consumption proportional to biomass and biomass
    growing at its last observed rate; return the day it falls below `crit`, or None."""
    rate = (glu[-2] - glu[-1]) / (days[-1] - days[-2])
    if rate <= 0:
        return None
    growth = (dens[-1] / dens[-2]) ** (1 / (days[-1] - days[-2]))
    used, t, n = 0.0, days[-1], dens[-1]
    while used < glu[-1] - crit and t < horizon:
        used += rate * (n / dens[-1]) * 0.1
        n *= growth ** 0.1
        t += 0.1
    return t if t < horizon else None


def glucose_cap(sub, days, dens, glu, target):
    """If glucose runs out before the horizon, cap the forecast near the density at
    depletion. Returns (submission, depletion day or None)."""
    t = depletion_day(days, dens, glu)
    if t is None:
        return dict(sub), None
    growth = (dens[-1] / dens[-2]) ** (1 / (days[-1] - days[-2]))
    cap = dens[-1] * growth ** (t - days[-1]) * 1.15
    out = dict(sub)
    out["median"] = min(out["median"], cap)
    out["hi"] = max(out["median"], min(out["hi"], cap * 1.3))
    out["lo"] = min(out["lo"], out["median"] * 0.85)
    out["stall_day"] = round(t, 2)
    out["p_meet"] = 0.8 if cap >= target else 0.15
    return out, t


class ScriptedAgent:
    """Inspect, run the mechanistic model, check glucose, submit.

    If glucose is on course to run out before the horizon, it shrinks the forecast
    toward the density at depletion: the one adjustment no model in the toolbox makes."""

    name = "scripted"

    def __init__(self, inflate: float = 1.0):
        # widen the 80% interval around the median by this factor in log space
        # (fit on calibration seeds by experiments/calibrate.py)
        self.inflate = inflate
        if inflate != 1.0:
            self.name = f"scripted_calibrated_x{inflate:.2f}"

    def run(self, ep: Episode) -> dict:
        ep.call("get_run_overview")
        m = ep.call("get_measurements")
        fc = ep.call("run_model", {"model": "compartment_trend"})
        sub = {k: fc[k] for k in ("median", "lo", "hi", "stall_day", "p_meet")}
        sub, t_dep = glucose_cap(sub, m["days"], m["density"], m["glucose"], ep.run.target)
        if t_dep is not None:
            ep.record(reasoning=f"glucose runs out near day {t_dep:.1f}; capped forecast at {sub['median']:.2f}")
        if self.inflate != 1.0:
            import math
            m = math.log(sub["median"])
            sub["lo"] = math.exp(m - self.inflate * (m - math.log(sub["lo"])))
            sub["hi"] = math.exp(m + self.inflate * (math.log(sub["hi"]) - m))
        sub["rationale"] = "compartment model with switching trend, glucose check"
        ep.call("submit", sub)
        return ep.summary()


class LLMAgent:
    def __init__(self, model: str, base_url: str | None = None, temperature: float = 0.7, max_turns: int = 16):
        from openai import OpenAI
        # free tiers rate-limit hard: retry 429s and timeouts with backoff
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"), max_retries=8, timeout=180)
        self.model, self.temperature, self.max_turns = model, temperature, max_turns
        self.name = model

    def run(self, ep: Episode) -> dict:
        tools = [{"type": "function", "function": t} for t in TOOLS]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": ep.prompt}]
        for _ in range(self.max_turns):
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, temperature=self.temperature)
            msg = resp.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if msg.content:
                ep.record(assistant=msg.content)
            if not msg.tool_calls:
                messages.append({"role": "user", "content": "Call a tool; finish with submit."})
                continue
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args, out = {}, {"error": "arguments were not valid JSON"}
                else:
                    out = ep.call(tc.function.name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": dumps(out)})
            if ep.done:
                break
        return ep.summary()


def parse_seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    ap = argparse.ArgumentParser(description="Run an agent on ProlifOT-Gym episodes")
    ap.add_argument("--model", default="scripted", help="'scripted' or a chat model name")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--seeds", default="0-19")
    ap.add_argument("--out", default="results/traces.jsonl")
    ap.add_argument("--inflate", type=float, default=1.0, help="scripted agent: interval inflation")
    ap.add_argument("--resume", action="store_true", help="keep episodes already in --out and run only the missing seeds")
    ap.add_argument("--pause", type=float, default=0.0, help="seconds to wait between episodes (rate-limited APIs)")
    a = ap.parse_args()
    agent = ScriptedAgent(a.inflate) if a.model == "scripted" else LLMAgent(a.model, a.base_url)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if a.resume and os.path.exists(a.out):
        done = {json.loads(l)["seed"] for l in open(a.out) if l.strip()}
    import time
    with open(a.out, "a" if a.resume else "w") as f:
        for s in parse_seeds(a.seeds):
            if s in done:
                continue
            try:
                rec = agent.run(Episode(s))
            except Exception as e:  # keep going; a failed episode is logged, not scored
                print(f"seed {s:4d} failed: {type(e).__name__}: {str(e)[:200]}")
                continue
            rec["agent"] = agent.name
            f.write(dumps(rec) + "\n")
            f.flush()
            print(f"seed {s:4d} {rec['regime']:13s} reward {rec['result']['reward']:.3f}")
            if a.pause:
                time.sleep(a.pause)


if __name__ == "__main__":
    main()
