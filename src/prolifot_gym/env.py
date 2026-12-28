"""The agent environment: one bioreactor run per episode, tools, and a verifiable reward.

An episode is a forecasting task. The agent reads the run's measurements and cell
snapshots, may call forecasting models, and must call `submit` once. Tools return
JSON-serialisable dicts. Every call is recorded in the episode trace.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

from .models import AGENT_MODELS, MODELS
from .scoring import score, validate
from .sim import HORIZON, Run, make_run

SYSTEM_PROMPT = f"""You are a bioprocess scientist forecasting a cultivated-meat bioreactor run.
Cells are measured on days 0, 1.5, 3, 4.5 and 6. You must forecast day {HORIZON:g}.
Cell snapshots have two markers: prolif_marker (high = proliferative cell) and
diff_marker (high = differentiated, no longer dividing). Glucose is the carbon source;
division slows sharply if it runs out (below about 2 mM).

Use the tools to inspect the data and run forecasting models. Models can be wrong:
compare them, check their assumptions against the data, and adjust. Then call
submit exactly once with:
  median, lo, hi : forecast and 80% interval of viable cell density on day {HORIZON:g} (M/mL)
  stall_day      : day growth falls below half of its day-6 rate, or null if not before day {HORIZON:g}
  p_meet         : probability that day-{HORIZON:g} density reaches the harvest target
"""

TOOLS = [
    {"name": "get_run_overview", "description": "Run metadata: observation days, horizon, harvest target, units.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_measurements", "description": "Viable cell density (M/mL) and glucose (mM) on each observation day.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "get_snapshot", "description": "Summary of the cell-state snapshot on one observation day: marker means and the fraction of proliferative cells (prolif_marker > 0.5).",
     "parameters": {"type": "object", "properties": {"day": {"type": "number"}}, "required": ["day"]}},
    {"name": "run_model", "description": "Run a forecasting model and get its median, 80% interval, stall day and p_meet. Models: "
     + ", ".join(AGENT_MODELS) + ".",
     "parameters": {"type": "object", "properties": {"model": {"type": "string", "enum": list(AGENT_MODELS)}}, "required": ["model"]}},
    {"name": "submit", "description": "Submit the final forecast. Ends the episode.",
     "parameters": {"type": "object", "properties": {
         "median": {"type": "number"}, "lo": {"type": "number"}, "hi": {"type": "number"},
         "stall_day": {"type": ["number", "null"]}, "p_meet": {"type": "number"},
         "rationale": {"type": "string"}},
         "required": ["median", "lo", "hi", "stall_day", "p_meet"]}},
]


@dataclass
class Episode:
    seed: int
    regime: str | None = None
    max_calls: int = 12
    run: Run = field(init=False)
    trace: list = field(default_factory=list, init=False)
    done: bool = field(default=False, init=False)
    result: dict | None = field(default=None, init=False)

    def __post_init__(self):
        self.run = make_run(self.seed, self.regime)

    @property
    def prompt(self) -> str:
        return (f"Run {self.seed:04d}. Harvest target on day {HORIZON:g}: {self.run.target:.2f} M/mL. "
                "Inspect the run and submit your forecast.")

    # --- tools ---------------------------------------------------------------
    def get_run_overview(self):
        return {"observation_days": list(self.run.obs_days), "horizon_day": HORIZON,
                "harvest_target_M_per_mL": round(self.run.target, 3),
                "units": {"density": "million cells per mL", "glucose": "mM"},
                "snapshot_cells_per_day": len(self.run.snapshots[0])}

    def get_measurements(self):
        return {"days": list(self.run.obs_days),
                "density": [round(x, 3) for x in self.run.density_obs],
                "glucose": [round(x, 2) for x in self.run.glucose_obs]}

    def get_snapshot(self, day):
        days = list(self.run.obs_days)
        k = int(np.argmin([abs(d - float(day)) for d in days]))
        s = self.run.snapshots[k]
        return {"day": days[k], "n_cells": len(s),
                "prolif_marker_mean": round(float(s[:, 0].mean()), 3),
                "diff_marker_mean": round(float(s[:, 1].mean()), 3),
                "proliferative_fraction": round(float(np.mean(s[:, 0] > 0.5)), 3)}

    def run_model(self, model):
        if model not in AGENT_MODELS:
            return {"error": f"unknown model {model!r}; choose from {list(AGENT_MODELS)}"}
        out = MODELS[model](self.run, rng=self.seed)
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}

    def submit(self, **sub):
        err = validate(sub)
        if err:
            return {"error": err}
        self.done = True
        self.result = score(sub, self.run.truth, self.run.target)
        return {"accepted": True}

    # --- dispatch --------------------------------------------------------------
    def call(self, name: str, args: dict | None = None) -> dict:
        args = args or {}
        t0 = time.time()
        if self.done:
            out = {"error": "episode is over"}
        elif len([e for e in self.trace if e["type"] == "tool"]) >= self.max_calls and name != "submit":
            out = {"error": f"tool budget of {self.max_calls} calls used; call submit"}
        elif name not in {t["name"] for t in TOOLS}:
            out = {"error": f"unknown tool {name!r}"}
        else:
            try:
                out = getattr(self, name)(**args)
            except TypeError as e:
                out = {"error": f"bad arguments: {e}"}
        self.trace.append({"type": "tool", "name": name, "args": args, "result": out,
                           "seconds": round(time.time() - t0, 3)})
        return out

    def record(self, **entry):
        self.trace.append({"type": "note", **entry})

    def summary(self) -> dict:
        """Episode record for traces.jsonl: task, calls, submission, reward, truth."""
        sub = next((e["args"] for e in reversed(self.trace)
                    if e["type"] == "tool" and e["name"] == "submit" and e["result"].get("accepted")), None)
        return {
            "seed": self.seed, "regime": self.run.regime, "target": self.run.target,
            "truth": self.run.truth, "submission": sub,
            "result": self.result or {"reward": 0.0, "valid": False, "error": "no submission"},
            "n_calls": len([e for e in self.trace if e["type"] == "tool"]),
            "trace": self.trace,
        }


def dumps(obj) -> str:
    return json.dumps(obj, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
