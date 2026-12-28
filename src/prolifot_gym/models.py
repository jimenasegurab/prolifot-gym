"""Forecasting models the agent can call, and that serve as baselines.

Every model maps the observed part of a run to a submission (see scoring.py).

    exp_last           last-interval growth rate, extrapolated; never stalls
    logistic           logistic curve fit to the densities, parameter uncertainty sampled
    prolifot           ProlifOT: unbalanced-OT couplings between snapshots, Markov
                       transport-and-growth forecast from the last interval
    compartment_trend  two-compartment model whose division and switching rates are
                       estimated per interval from snapshots, with a linear trend in
                       the switching rate
    oracle             the true simulator parameters (upper bound; not an agent tool)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .sim import DT, HORIZON, OBS_DAYS, Run, simulate_truth, stall_day

Q = (0.1, 0.5, 0.9)


def _summarise(times, ens, target, note=""):
    """ens: (n_ensemble, n_times) density paths on `times` (last time = HORIZON)."""
    lo, med, hi = np.quantile(ens[:, -1], Q)
    med_path = np.median(ens, axis=0)
    s = stall_day(times, med_path)
    return {
        "median": float(med), "lo": float(min(lo, med)), "hi": float(max(hi, med)),
        "stall_day": None if s is None else round(s, 2),
        "p_meet": float(np.mean(ens[:, -1] >= target)),
        "note": note,
    }


def _obs(run: Run):
    return np.array(run.obs_days), np.array(run.density_obs)


def exp_last(run: Run, rng=None):
    d, N = _obs(run)
    r = np.diff(np.log(N)) / np.diff(d)
    rng = np.random.default_rng(rng)
    times = np.linspace(d[-1], HORIZON, 49)
    # spread: draw the rate from the last two intervals with jitter
    rates = rng.normal(r[-1], abs(r[-1] - r[-2]) / 2 + 0.02, size=200)
    ens = N[-1] * np.exp(np.outer(rates, times - d[-1]))
    s = _summarise(times, ens, run.target, "constant last-interval rate")
    s["stall_day"] = None
    return s


def _logistic(t, K, r, N0):
    return K / (1 + (K / N0 - 1) * np.exp(-r * t))


def logistic(run: Run, rng=None):
    d, N = _obs(run)
    rng = np.random.default_rng(rng)
    times = np.linspace(d[-1], HORIZON, 49)
    try:
        popt, pcov = curve_fit(_logistic, d, N, p0=[N[-1] * 3, 0.6, N[0]],
                               bounds=([N[-1] * 0.8, 0.01, 1e-3], [N[-1] * 1e3, 3.0, 10]), maxfev=20000)
        draws = rng.multivariate_normal(popt, np.nan_to_num(pcov) + np.eye(3) * 1e-8, size=200)
        draws = np.clip(draws, [N[-1] * 0.8, 0.01, 1e-3], [N[-1] * 1e3, 3.0, 10])
        ens = np.array([_logistic(times, *p) for p in draws])
    except RuntimeError:
        return exp_last(run, rng)
    return _summarise(times, ens, run.target, "logistic fit")


def prolifot_model(run: Run, rng=None, rho=300.0, recency=0.05, n_ensemble=20, n_particles=150):
    import prolifot as po
    prior = lambda x: 0.45 / (1 + np.exp(-(x[:, 0] - 0.5) / 0.05))
    m = po.ProlifOT(eps=0.05, rho=rho, recency=recency).fit(
        run.snapshots, list(run.obs_days), run.density_obs, growth_prior=prior)
    fc = m.forecast(HORIZON, n_ensemble=n_ensemble, n_particles=n_particles, grid=0.25, rng=rng)
    return _summarise(fc.times, fc.mass, run.target, f"ProlifOT rho={rho} recency={recency}")


def _compartments(run: Run):
    """Proliferative fraction per snapshot from the proliferation marker."""
    d, N = _obs(run)
    p = np.array([np.mean(s[:, 0] > 0.5) for s in run.snapshots])
    p = np.clip(p, 1e-3, 1.0)
    return d, N, p


def compartment_trend(run: Run, rng=None, trend=True):
    d, N, p = _compartments(run)
    rng = np.random.default_rng(rng)
    NP = N * p
    dt = np.diff(d)
    # dN/dt = mu NP;  dNP/dt = (mu - lam) NP   (per interval, geometric means)
    NP_mid = np.sqrt(NP[1:] * NP[:-1])
    mu = np.diff(N) / (dt * NP_mid)
    lam = mu - np.diff(np.log(NP)) / dt
    tm = (d[1:] + d[:-1]) / 2
    times = np.arange(d[-1], HORIZON + 1e-9, 0.05)
    ens = []
    for _ in range(100):
        # bootstrap over intervals for parameter uncertainty
        k = rng.integers(0, len(mu), size=len(mu))
        mu_hat = float(np.mean(mu[-2:])) * np.exp(rng.normal(0, 0.05))
        if trend and len(np.unique(k)) > 1:
            A = np.vstack([np.ones(len(k)), tm[k]]).T
            coef = np.linalg.lstsq(A, lam[k], rcond=None)[0]
            slope = max(0.0, coef[1])
        else:
            slope = 0.0
        lam_now = float(lam[-1]) * np.exp(rng.normal(0, 0.1))
        Pc, Nc = NP[-1], N[-1]
        path = [Nc]
        for t0 in times[:-1]:
            l = max(0.0, lam_now + slope * (t0 - tm[-1]))
            h = times[1] - times[0]
            Nc += h * mu_hat * Pc
            Pc += h * (mu_hat - l) * Pc
            path.append(Nc)
        ens.append(path)
    note = "two-compartment, switching-rate trend" if trend else "two-compartment, constant rates"
    return _summarise(times, np.array(ens), run.target, note)


def oracle(run: Run, rng=None):
    t, P, D, G = simulate_truth(run.regime, run.params)
    i0 = int(round(OBS_DAYS[-1] / DT))
    times, Npath = t[i0:], (P + D)[i0:]
    ens = Npath[None, :] * np.exp(np.random.default_rng(rng).normal(0, 0.01, size=(50, 1)))
    return _summarise(times, ens, run.target, "true parameters")


MODELS = {
    "exp_last": exp_last,
    "logistic": logistic,
    "prolifot": prolifot_model,
    "compartment_trend": compartment_trend,
    "oracle": oracle,
}
AGENT_MODELS = ("exp_last", "logistic", "prolifot", "compartment_trend")
