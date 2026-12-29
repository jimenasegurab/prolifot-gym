"""Verifiable reward for a forecast submission.

A submission is a dict with:
    median    point forecast of viable cell density at the horizon (M/mL, > 0)
    lo, hi    80% prediction interval for that density (0 < lo <= median <= hi)
    stall_day day growth falls below half of today's rate, or None if not before the horizon
    p_meet    probability that density at the horizon reaches the harvest target

Reward v2 (default):
    reward   = 0.5 * forecast + 0.25 * stall + 0.25 * target
    forecast = max(0, 1 - WIS / 0.5)
    WIS      = (0.5 |log m - log y| + (alpha/2) IS_alpha) / 1.5,  alpha = 0.2
               the weighted interval score (Bracher et al. 2021) of the 10/50/90%
               quantiles on log density: a proper scoring rule, kept linear
    stall    = exp(-|s - s*| / 1.5), with "no stall" read as day HORIZON + 0.5
    target   = 1 - (p_meet - 1[y >= target])^2          (one minus the Brier score)

Reward v1 (kept for comparison) passed the interval score and median error
through exp(-x/c). That transform makes the score improper: an inflation sweep of
the same forecasts shows v1 peaking at 52-61% coverage of a nominal 80% interval,
so it pays for overconfidence; v2 peaks at 78%. See README, finding 4.
An invalid submission scores 0 under both.
"""
from __future__ import annotations

import math

from .sim import HORIZON

ALPHA = 0.2
NO_STALL = HORIZON + 0.5
WEIGHTS_V1 = {"forecast": 0.4, "stall": 0.3, "target": 0.3}
WEIGHTS_V2 = {"forecast": 0.5, "stall": 0.25, "target": 0.25}
WEIGHTS = WEIGHTS_V2


def validate(sub: dict) -> str | None:
    """Return an error message, or None if the submission is well formed."""
    try:
        m, lo, hi, p = float(sub["median"]), float(sub["lo"]), float(sub["hi"]), float(sub["p_meet"])
    except (KeyError, TypeError, ValueError):
        return "submission needs numeric median, lo, hi and p_meet"
    if not (0 < lo <= m <= hi):
        return "need 0 < lo <= median <= hi"
    if not 0 <= p <= 1:
        return "p_meet must be in [0, 1]"
    s = sub.get("stall_day")
    if s is not None:
        try:
            float(s)
        except (TypeError, ValueError):
            return "stall_day must be a number or null"
    return None


def interval_score_log(lo, hi, y, alpha=ALPHA):
    l, u, v = math.log(lo), math.log(hi), math.log(y)
    return (u - l) + (2 / alpha) * max(0.0, l - v) + (2 / alpha) * max(0.0, v - u)


def weighted_interval_score_log(median, lo, hi, y, alpha=ALPHA):
    """WIS of the quantiles {alpha/2, 0.5, 1 - alpha/2} on log density."""
    return (0.5 * abs(math.log(median / y)) + (alpha / 2) * interval_score_log(lo, hi, y, alpha)) / 1.5


def score(sub: dict, truth: dict, target: float, version: int = 2) -> dict:
    err = validate(sub)
    if err:
        return {"reward": 0.0, "valid": False, "error": err}
    y = truth["N_final"]
    m, lo, hi = float(sub["median"]), float(sub["lo"]), float(sub["hi"])
    wis = weighted_interval_score_log(m, lo, hi, y)
    if version == 1:
        med_term = math.exp(-abs(math.log(m / y)) / 0.25)
        forecast = 0.5 * med_term + 0.5 * math.exp(-interval_score_log(lo, hi, y) / 1.0)
        weights = WEIGHTS_V1
    else:
        forecast = max(0.0, 1.0 - wis / 0.5)
        weights = WEIGHTS_V2
    s_true = truth["stall_day"] if truth["stall_day"] is not None else NO_STALL
    s_pred = float(sub["stall_day"]) if sub.get("stall_day") is not None else NO_STALL
    stall = math.exp(-abs(s_pred - s_true) / 1.5)
    target_term = 1.0 - (float(sub["p_meet"]) - float(truth["meets_target"])) ** 2
    parts = {"forecast": forecast, "stall": stall, "target": target_term}
    reward = sum(weights[k] * v for k, v in parts.items())
    return {
        "reward": reward, "valid": True, "version": version, **parts, "wis": wis,
        "log_error": math.log(float(sub["median"]) / y),
        "covered": float(sub["lo"]) <= y <= float(sub["hi"]),
        "stall_error": s_pred - s_true,
    }
