"""MCP tool server for the ProlifOT forecasting environment.

The tools are the same as prolifot_gym.env's, bound to the rollout's run through
the shared rollout state (seed in, submission out)."""
from __future__ import annotations

from functools import lru_cache

from verifiers.v1.mcp import Toolset, ToolsetConfig
from verifiers.v1.state import State
from verifiers.v1.utils.decorators import tool

from prolifot_gym.env import Episode
from prolifot_gym.scoring import validate


class ForecastState(State):
    seed: int = 0
    n_calls: int = 0
    submission: dict | None = None


@lru_cache(maxsize=256)
def _episode(seed: int) -> Episode:
    return Episode(seed)


class ProlifOTToolset(Toolset[ToolsetConfig, ForecastState]):
    def _ep(self) -> Episode:
        self.state.n_calls += 1
        return _episode(self.state.seed)

    @tool
    async def get_run_overview(self) -> dict:
        """Run metadata: observation days, horizon, harvest target, units."""
        return self._ep().get_run_overview()

    @tool
    async def get_measurements(self) -> dict:
        """Viable cell density (M/mL) and glucose (mM) on each observation day."""
        return self._ep().get_measurements()

    @tool
    async def get_snapshot(self, day: float) -> dict:
        """Cell-state snapshot summary on one observation day: marker means and the
        fraction of proliferative cells (prolif_marker > 0.5)."""
        return self._ep().get_snapshot(day)

    @tool
    async def run_model(self, model: str) -> dict:
        """Run a forecasting model: exp_last, logistic, prolifot or compartment_trend.
        Returns its median, 80% interval, stall day and p_meet for day 12."""
        return self._ep().run_model(model)

    @tool
    async def submit(self, median: float, lo: float, hi: float, stall_day: float | None,
                     p_meet: float, rationale: str = "") -> dict:
        """Submit the final forecast for day 12: median and 80% interval of density
        (M/mL), stall day (or null) and probability of reaching the harvest target."""
        sub = {"median": median, "lo": lo, "hi": hi, "stall_day": stall_day, "p_meet": p_meet}
        err = validate(sub)
        if err:
            return {"error": err}
        if self.state.submission is not None:
            return {"error": "already submitted"}
        self.state.submission = sub
        return {"accepted": True}


if __name__ == "__main__":
    ProlifOTToolset.run()
