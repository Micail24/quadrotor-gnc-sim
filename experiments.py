"""The experiments behind every number and plot in the README.

Each function is deterministic for a given seed, so results can be reproduced
exactly with `python scripts/run_all.py`.
"""
from __future__ import annotations

from multiprocessing import Pool

import numpy as np

from .sim import SimConfig, run_simulation
from .trajectory import default_mission, hover_mission
from .wind import Gust, WindModel

CONTROLLERS = {"pid": "PID + geometric", "lqr": "LQR + integral"}


def mission_wind(seed: int = 7) -> WindModel:
    """~3 m/s steady wind from the west-southwest plus 1 m/s turbulence."""
    return WindModel(mean=(3.0, 1.0, 0.0), turbulence_sigma=1.0, turbulence_tau=2.0,
                     rng=np.random.default_rng(seed))


def run_mission(controller: str = "pid", use_estimator: bool = True, seed: int = 0,
                gps_outage=None):
    cfg = SimConfig(controller=controller, use_estimator=use_estimator, seed=seed,
                    gps_outage=gps_outage)
    return run_simulation(default_mission(), cfg, wind=mission_wind())


# ---------------------------------------------------------------- gust tests
GUST_START, GUST_LENGTH = 3.0, 2.0


def run_gust(controller: str, peak: float, use_estimator: bool = False):
    wind = WindModel(gusts=[Gust(GUST_START, GUST_LENGTH, np.array([peak, 0.0, 0.0]))])
    cfg = SimConfig(controller=controller, use_estimator=use_estimator)
    return run_simulation(hover_mission(altitude=5.0, duration=12.0), cfg, wind=wind)


def gust_metrics(log, threshold: float = 0.10) -> dict:
    dev = np.linalg.norm(log.pos - log.ref_pos, axis=1)
    after = log.t >= GUST_START
    peak = float(dev[after].max())
    # Recovery: last time the drift was above the threshold, measured from gust start.
    above = np.where(after & (dev > threshold))[0]
    recover = float(log.t[above[-1]] - GUST_START) if len(above) else 0.0
    return {"peak_drift_m": peak, "recovery_time_s": recover,
            "saturation_pct": float(100 * log.saturated.mean())}


def run_gust_sweep(amplitudes=(2, 4, 6, 8, 10, 12, 14)):
    out = {"amplitudes": list(amplitudes)}
    for key, name in CONTROLLERS.items():
        out[name] = [gust_metrics(run_gust(key, a))["peak_drift_m"] for a in amplitudes]
    return out


# --------------------------------------------------------------- Monte Carlo
def _mc_case(args):
    controller, seed = args
    rng = np.random.default_rng(10_000 + seed)
    speed = rng.uniform(0.0, 6.0)
    heading = rng.uniform(0.0, 2 * np.pi)
    turbulence = rng.uniform(0.3, 1.5)
    mass_scale = rng.uniform(0.85, 1.15)
    wind = WindModel(mean=(speed * np.cos(heading), speed * np.sin(heading), 0.0),
                     turbulence_sigma=turbulence, rng=np.random.default_rng(20_000 + seed))
    cfg = SimConfig(controller=controller, use_estimator=True, seed=seed, mass_scale=mass_scale)
    m = run_simulation(default_mission(), cfg, wind=wind).metrics()
    m.update(seed=seed, wind_speed=speed, turbulence=turbulence, mass_scale=mass_scale)
    return m


def run_monte_carlo(n_runs: int = 50, processes: int = 2) -> dict:
    """Same random cases for both controllers (a paired comparison)."""
    jobs = [(key, s) for key in CONTROLLERS for s in range(n_runs)]
    with Pool(processes) as pool:
        results = pool.map(_mc_case, jobs)
    out = {name: [] for name in CONTROLLERS.values()}
    for (key, _), r in zip(jobs, results):
        out[CONTROLLERS[key]].append(r)
    return out


def summarize_mc(runs: list) -> dict:
    rms = np.array([r["tracking_rms_m"] for r in runs])
    mx = np.array([r["tracking_max_m"] for r in runs])
    ekf = np.array([r["ekf_pos_rms_m"] for r in runs])
    gps = np.array([r["gps_pos_rms_m"] for r in runs])
    return {
        "runs": len(runs),
        "tracking_rms_median_m": float(np.median(rms)),
        "tracking_rms_p95_m": float(np.percentile(rms, 95)),
        "tracking_max_worst_m": float(mx.max()),
        "within_1m_all_flight_pct": float(100 * np.mean(mx < 1.0)),
        "ekf_rms_median_m": float(np.median(ekf)),
        "gps_rms_median_m": float(np.median(gps)),
    }


# ---------------------------------------------------------------- GPS outage
OUTAGE = (12.0, 20.0)


def outage_metrics(log, outage=OUTAGE) -> dict:
    h_err = np.linalg.norm(log.est_pos[:, :2] - log.pos[:, :2], axis=1)
    h_bound = 3 * np.sqrt(log.est_sigma[:, 0] ** 2 + log.est_sigma[:, 1] ** 2)
    during = (log.t >= outage[0]) & (log.t < outage[1])
    after = (log.t >= outage[1] + 2.0) & (log.t < outage[1] + 4.0)
    return {
        "outage_s": outage[1] - outage[0],
        "max_horizontal_error_during_m": float(h_err[during].max()),
        "error_within_3sigma_during_pct": float(100 * np.mean(h_err[during] <= h_bound[during])),
        "horizontal_error_2s_after_m": float(h_err[after].mean()),
    }
