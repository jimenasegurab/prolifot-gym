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
        g, d = m["glucose"], m["days"]
        rate = (g[-2] - g[-1]) / (d[-1] - d[-2])
        dens = m["density"]
        sub = {k: fc[k] for k in ("median", "lo", "hi", "stall_day", "p_meet")}
        if rate > 0:
            # glucose use scales with biomass, which grows from the day-6 density
            growth = (dens[-1] / dens[-2]) ** (1 / (d[-1] - d[-2]))
            days_left, used, t, n = 0.0, 0.0, d[-1], dens[-1]
            while used < g[-1] - 2.0 and t < 12.0:
                used += rate * (n / dens[-1]) * 0.1
                n *= growth ** 0.1
                t += 0.1
            if t < 12.0:
                cap = n * 1.15
                sub["median"] = min(sub["median"], cap)
                sub["hi"] = max(sub["median"], min(sub["hi"], cap * 1.3))
                sub["lo"] = min(sub["lo"], sub["median"] * 0.85)
                sub["stall_day"] = round(t, 2)
                target = ep.run.target
                sub["p_meet"] = 0.8 if cap >= target else 0.15
                ep.record(reasoning=f"glucose runs out near day {t:.1f}; capped forecast at {cap:.2f}")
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
        self.client = OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"))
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
    a = ap.parse_args()
    agent = ScriptedAgent(a.inflate) if a.model == "scripted" else LLMAgent(a.model, a.base_url)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        for s in parse_seeds(a.seeds):
            rec = agent.run(Episode(s))
            rec["agent"] = agent.name
            f.write(dumps(rec) + "\n")
            print(f"seed {s:4d} {rec['regime']:13s} reward {rec['result']['reward']:.3f}")


if __name__ == "__main__":
    main()
