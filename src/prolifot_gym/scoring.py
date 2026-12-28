"""Verifiable reward for a forecast submission.

A submission is a dict with:
    median    point forecast of viable cell density at the horizon (M/mL, > 0)
    lo, hi    80% prediction interval for that density (0 < lo <= median <= hi)
    stall_day day growth falls below half of today's rate, or None if not before the horizon
    p_meet    probability that density at the horizon reaches the harvest target

reward = 0.4 * forecast + 0.3 * stall + 0.3 * target, each in [0, 1]:
    forecast = 0.5 exp(-|log(median/y)| / 0.25) + 0.5 exp(-IS / 1.0),
               IS the 80% interval score (Gneiting & Raftery 2007) on log density
    stall    = exp(-|s - s*| / 1.5), with "no stall" read as day HORIZON + 0.5
    target   = 1 - (p_meet - 1[y >= target])^2          (one minus the Brier score)
An invalid submission scores 0.
"""
from __future__ import annotations

import math

from .sim import HORIZON

ALPHA = 0.2
NO_STALL = HORIZON + 0.5
WEIGHTS = {"forecast": 0.4, "stall": 0.3, "target": 0.3}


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


def score(sub: dict, truth: dict, target: float) -> dict:
    err = validate(sub)
    if err:
        return {"reward": 0.0, "valid": False, "error": err}
    y = truth["N_final"]
    med_term = math.exp(-abs(math.log(float(sub["median"]) / y)) / 0.25)
    is_log = interval_score_log(float(sub["lo"]), float(sub["hi"]), y)
    forecast = 0.5 * med_term + 0.5 * math.exp(-is_log / 1.0)
    s_true = truth["stall_day"] if truth["stall_day"] is not None else NO_STALL
    s_pred = float(sub["stall_day"]) if sub.get("stall_day") is not None else NO_STALL
    stall = math.exp(-abs(s_pred - s_true) / 1.5)
    target_term = 1.0 - (float(sub["p_meet"]) - float(truth["meets_target"])) ** 2
    parts = {"forecast": forecast, "stall": stall, "target": target_term}
    reward = sum(WEIGHTS[k] * v for k, v in parts.items())
    return {
        "reward": reward, "valid": True, **parts,
        "log_error": math.log(float(sub["median"]) / y),
        "covered": float(sub["lo"]) <= y <= float(sub["hi"]),
        "stall_error": s_pred - s_true,
    }
