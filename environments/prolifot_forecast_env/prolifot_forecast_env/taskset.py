"""verifiers (v1) taskset for ProlifOT-Gym: one procedural bioreactor run per task."""
from __future__ import annotations

import itertools
from collections.abc import Iterator

import verifiers.v1 as vf
from verifiers.v1.mcp import ToolsetConfig
from verifiers.v1.utils.decorators import metric, reward

from prolifot_gym.env import SYSTEM_PROMPT, Episode
from prolifot_gym.scoring import score
from prolifot_gym.sim import make_run

from .toolset import ForecastState, ProlifOTToolset


class ForecastConfig(vf.TasksetConfig):
    tools: ToolsetConfig = ToolsetConfig()


class ForecastData(vf.TaskData):
    seed: int


class ForecastTask(vf.Task[ForecastData, ForecastState, vf.TaskConfig]):
    async def setup(self, trace, runtime) -> None:
        trace.state.seed = self.data.seed

    def _result(self, trace) -> dict:
        sub = trace.state.submission
        if sub is None:
            return {"reward": 0.0, "valid": False}
        run = make_run(self.data.seed)
        res = score(sub, run.truth, run.target)
        trace.info["regime"] = run.regime
        trace.info["truth"] = run.truth
        return res

    async def validate(self, runtime, trace) -> bool:
        """Gold check: the simulator's true-parameter forecast must score near 1."""
        from prolifot_gym.models import oracle
        run = make_run(self.data.seed)
        sub = {k: oracle(run, rng=0)[k] for k in ("median", "lo", "hi", "stall_day", "p_meet")}
        trace.state.submission = sub
        return score(sub, run.truth, run.target)["reward"] > 0.95  # reward v2

    @reward(weight=1.0)
    async def forecast_reward(self, trace) -> float:
        return float(self._result(trace)["reward"])

    @metric
    async def interval_covers_truth(self, trace) -> float:
        return float(self._result(trace).get("covered", False))

    @metric
    async def tool_calls(self, trace) -> float:
        return float(trace.state.n_calls)


class ForecastTaskset(vf.Taskset[ForecastTask, ForecastConfig]):
    INFINITE = True

    @classmethod
    def toolsets(cls, config: ForecastConfig) -> list:
        return [ProlifOTToolset(config.tools)]

    def load(self) -> Iterator[ForecastTask]:
        for seed in itertools.count():
            yield ForecastTask(
                ForecastData(name=f"run-{seed:05d}", seed=seed,
                             prompt=Episode(seed).prompt, system_prompt=SYSTEM_PROMPT),
                self.config.task,
            )
