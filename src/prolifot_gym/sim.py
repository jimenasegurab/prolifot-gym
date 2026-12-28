"""Procedural bioreactor runs with known ground truth.

Each run is a two-compartment branching process in a 2-D cell-state space:
proliferative cells P divide at rate mu(t) and switch to a differentiated
state D at rate lam(t); D cells do not divide. Glucose is consumed in proportion
to biomass, and when it runs out division slows sharply.

    P' = (mu(t) - lam(t)) P,   D' = lam(t) P,   G' = -q (P + D)
    mu(t) = mu0, or mu0 * shock_factor once G < G_crit

The agent sees noisy densities, glucose, and destructive snapshots of cell
states on days 0-6, and must forecast day 12. Four regimes, hidden from the agent:

    steady        low constant switching: healthy growth, no stall
    plateau       high constant switching: the run is already slowing
    accelerating  switching rate rises over time: stalls earlier than rates suggest
    feed_shock    constant switching, but glucose runs out after day 6
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

REGIMES = ("steady", "plateau", "accelerating", "feed_shock")
OBS_DAYS = (0.0, 1.5, 3.0, 4.5, 6.0)
HORIZON = 12.0
DT = 0.01
G_CRIT = 2.0
PROLIF_CENTER = (0.75, 0.25)
DIFF_CENTER = (0.30, 0.75)


@dataclass
class Run:
    seed: int
    regime: str
    params: dict
    t: np.ndarray            # fine time grid 0..HORIZON
    P: np.ndarray
    D: np.ndarray
    G: np.ndarray
    obs_days: tuple
    density_obs: list        # noisy viable cell density at obs days (M/mL)
    glucose_obs: list        # noisy glucose at obs days (mM)
    snapshots: list          # list of (n, 2) arrays: [prolif_marker, diff_marker]
    target: float            # harvest target at HORIZON (M/mL)
    truth: dict = field(default_factory=dict)

    @property
    def N(self) -> np.ndarray:
        return self.P + self.D


def _rates(regime, p, t, G):
    mu = p["mu0"] * (p["shock_factor"] if G < G_CRIT else 1.0)
    if regime == "accelerating":
        lam = p["lam0"] + p["lam1"] * t
    else:
        lam = p["lam0"]
    return mu, lam


def simulate_truth(regime: str, p: dict):
    t = np.arange(0.0, HORIZON + DT / 2, DT)
    P, D, G = np.empty_like(t), np.empty_like(t), np.empty_like(t)
    P[0], D[0], G[0] = p["N0"], 0.0, p["G0"]
    for k in range(len(t) - 1):
        mu, lam = _rates(regime, p, t[k], G[k])
        P[k + 1] = P[k] + DT * (mu - lam) * P[k]
        D[k + 1] = D[k] + DT * lam * P[k]
        G[k + 1] = max(0.0, G[k] - DT * p["q"] * (P[k] + D[k]))
    return t, P, D, G


def stall_day(t, N, t_ref=OBS_DAYS[-1], fraction=0.5):
    """First time after t_ref when d log N / dt falls below `fraction` of its value
    at t_ref. Returns None if growth never stalls before the horizon."""
    r = np.gradient(np.log(N), t)
    i0 = int(np.argmin(np.abs(t - t_ref)))
    ref = r[i0]
    if ref <= 0:
        return float(t_ref)
    idx = np.nonzero((t > t_ref) & (r < fraction * ref))[0]
    return float(t[idx[0]]) if len(idx) else None


def make_run(seed: int, regime: str | None = None, n_cells: int = 150) -> Run:
    rng = np.random.default_rng(seed)
    regime = regime or REGIMES[seed % len(REGIMES)]
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    j = lambda lo, hi: float(rng.uniform(lo, hi))
    p = {"mu0": j(0.35, 0.5), "N0": j(0.2, 0.4), "shock_factor": j(0.1, 0.25), "lam1": 0.0}
    if regime == "steady":
        p.update(lam0=j(0.05, 0.15))
    elif regime == "plateau":
        p.update(lam0=j(0.35, 0.5))
    elif regime == "accelerating":
        p.update(lam0=j(0.05, 0.1), lam1=j(0.08, 0.12))
    else:  # feed_shock
        p.update(lam0=j(0.05, 0.15))
    # glucose: enough for the horizon, except feed_shock where it runs out on day ~7-9
    t, P, D, G = simulate_truth(regime, {**p, "G0": 1e9, "q": 0.0})
    N = P + D
    if regime == "feed_shock":
        t_dep = j(7.0, 9.0)
        cum = np.trapezoid(N[t <= t_dep], t[t <= t_dep])
        p["G0"] = j(20.0, 30.0)
        p["q"] = (p["G0"] - G_CRIT) / cum
    else:
        p["G0"] = j(20.0, 30.0)
        cum = np.trapezoid(N, t)
        p["q"] = (p["G0"] - G_CRIT) / (cum * j(1.5, 3.0))
    t, P, D, G = simulate_truth(regime, p)
    N = P + D

    dens, glu, snaps = [], [], []
    for d in OBS_DAYS:
        i = int(round(d / DT))
        dens.append(float(N[i] * np.exp(rng.normal(0, 0.03))))
        glu.append(float(max(0.0, G[i] + rng.normal(0, 0.3))))
        frac_p = P[i] / N[i]
        is_p = rng.random(n_cells) < frac_p
        cells = np.where(is_p[:, None],
                         rng.normal(PROLIF_CENTER, 0.07, size=(n_cells, 2)),
                         rng.normal(DIFF_CENTER, 0.08, size=(n_cells, 2)))
        snaps.append(cells)
    N6 = N[int(round(OBS_DAYS[-1] / DT))]
    target = float(N6 * rng.uniform(1.3, 3.0))
    run = Run(seed, regime, p, t, P, D, G, OBS_DAYS, dens, glu, snaps, target)
    run.truth = {
        "N_final": float(N[-1]),
        "stall_day": stall_day(t, N),
        "meets_target": bool(N[-1] >= target),
    }
    return run
