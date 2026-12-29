import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from prolifot_gym import Episode, make_run, score
from prolifot_gym.agent import LLMAgent, ScriptedAgent
from prolifot_gym.scoring import interval_score_log
from prolifot_gym.sim import G_CRIT, OBS_DAYS


# --- simulator ---------------------------------------------------------------

def test_runs_are_deterministic():
    a, b = make_run(11), make_run(11)
    assert a.density_obs == b.density_obs and np.array_equal(a.snapshots[2], b.snapshots[2])


@pytest.mark.parametrize("seed", range(4, 12))
def test_regimes_behave_as_documented(seed):
    run = make_run(seed)
    i6 = int(round(OBS_DAYS[-1] / 0.01))
    if run.regime == "steady":
        assert run.truth["stall_day"] is None
    if run.regime == "accelerating":
        assert run.truth["stall_day"] is not None and run.truth["stall_day"] < 10
    if run.regime == "feed_shock":
        assert run.G[i6] > G_CRIT and run.G[-1] <= G_CRIT  # runs out only after day 6
    else:
        assert run.G[-1] > G_CRIT


# --- scoring -----------------------------------------------------------------

def test_perfect_submission_scores_one():
    run = make_run(3)
    y, s = run.truth["N_final"], run.truth["stall_day"]
    sub = {"median": y, "lo": y, "hi": y, "stall_day": s, "p_meet": float(run.truth["meets_target"])}
    assert score(sub, run.truth, run.target)["reward"] == pytest.approx(1.0)


def test_invalid_submission_scores_zero():
    run = make_run(3)
    assert score({"median": 1, "lo": 2, "hi": 3, "p_meet": 0.5}, run.truth, run.target)["reward"] == 0.0


def test_interval_score():
    assert interval_score_log(1.0, math.e, 2.0) == pytest.approx(1.0)        # inside: width only
    assert interval_score_log(1.0, 1.0, math.e) == pytest.approx(10.0)       # miss by 1 log unit, alpha 0.2


# --- environment ---------------------------------------------------------------

def test_tool_budget_and_submit():
    ep = Episode(0, max_calls=2)
    ep.call("get_measurements"); ep.call("get_run_overview")
    assert "error" in ep.call("get_snapshot", {"day": 3})
    assert "error" in ep.call("nope")
    m = ep.run.density_obs[-1]
    assert ep.call("submit", {"median": m, "lo": m, "hi": m, "stall_day": None, "p_meet": 0.5})["accepted"]
    assert ep.done and ep.summary()["result"]["valid"]
    assert "error" in ep.call("get_measurements")


def test_scripted_agent_runs():
    rec = ScriptedAgent().run(Episode(3))
    assert rec["result"]["valid"] and rec["n_calls"] == 4


def test_llm_agent_with_fake_client():
    calls = iter([
        [("get_measurements", {})],
        [("run_model", {"model": "logistic"})],
        [("submit", {"median": 2.0, "lo": 1.5, "hi": 3.0, "stall_day": 8.0, "p_meet": 0.4})],
    ])

    def create(**kw):
        tcs = [SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
               for i, (n, a) in enumerate(next(calls))]
        msg = SimpleNamespace(content=None, tool_calls=tcs,
                              model_dump=lambda **_: {"role": "assistant", "tool_calls": []})
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    agent = LLMAgent.__new__(LLMAgent)
    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    agent.model, agent.temperature, agent.max_turns, agent.name = "fake", 0.0, 5, "fake"
    rec = agent.run(Episode(2))
    assert [e["name"] for e in rec["trace"] if e["type"] == "tool"] == ["get_measurements", "run_model", "submit"]
    assert rec["result"]["valid"]


def test_reward_v2_is_proper_in_interval_width():
    """For a fixed median, the expected WIS is minimised by the true 10/90% quantiles:
    widening or narrowing a calibrated interval can only lower expected reward."""
    from prolifot_gym.scoring import weighted_interval_score_log
    rng = np.random.default_rng(0)
    y = np.exp(rng.normal(0, 0.3, size=20000))          # truth ~ lognormal(0, 0.3)
    q = 1.2816 * 0.3                                     # true 10/90% half-width in log space
    def mean_wis(k):
        return np.mean([weighted_interval_score_log(1.0, math.exp(-k * q), math.exp(k * q), v) for v in y[:4000]])
    assert mean_wis(1.0) < mean_wis(0.6) and mean_wis(1.0) < mean_wis(1.6)


def test_both_reward_versions_available():
    run = make_run(3)
    y = run.truth["N_final"]
    sub = {"median": y * 1.1, "lo": y * 0.8, "hi": y * 1.4, "stall_day": None, "p_meet": 0.5}
    r1, r2 = score(sub, run.truth, run.target, version=1), score(sub, run.truth, run.target)
    assert r2["version"] == 2 and r1["version"] == 1 and r1["reward"] != r2["reward"]
