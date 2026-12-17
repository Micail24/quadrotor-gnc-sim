"""Reproduce every result, plot and the animation in results/.

    python scripts/run_all.py            # everything (~4 min on 2 cores)
    python scripts/run_all.py --quick    # 10 Monte Carlo runs, no video
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quadsim import experiments as ex  # noqa: E402
from quadsim import plotting as pl  # noqa: E402
from quadsim.trajectory import default_mission  # noqa: E402

OUT = ROOT / "results"


def rounded(d):
    if isinstance(d, dict):
        return {k: rounded(v) for k, v in d.items()}
    if isinstance(d, list):
        return [rounded(v) for v in d]
    return round(d, 4) if isinstance(d, float) else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--runs", type=int, default=50)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    summary = {}
    t0 = time.time()

    print("1/5 waypoint mission (PID and LQR, filter in the loop)")
    traj = default_mission()
    logs = {name: ex.run_mission(key) for key, name in ex.CONTROLLERS.items()}
    truth = {name: ex.run_mission(key, use_estimator=False) for key, name in ex.CONTROLLERS.items()}
    summary["mission"] = {name: logs[name].metrics() for name in logs}
    summary["mission_perfect_state"] = {name: truth[name].metrics() for name in truth}
    main_log = logs[ex.CONTROLLERS["pid"]]
    pl.plot_mission_3d(main_log, traj, OUT / "mission_3d.png")
    pl.plot_tracking(main_log, OUT / "mission_tracking.png")
    pl.plot_ekf(main_log, OUT / "ekf_errors.png")
    pl.plot_biases(main_log, OUT / "bias_estimation.png")

    print("2/5 gust rejection")
    gust_logs = {name: ex.run_gust(key, 8.0) for key, name in ex.CONTROLLERS.items()}
    sweep = ex.run_gust_sweep()
    summary["gust_8ms"] = {name: ex.gust_metrics(log) for name, log in gust_logs.items()}
    summary["gust_sweep_peak_drift_m"] = sweep
    pl.plot_gust(gust_logs, sweep, OUT / "gust_response.png")

    print("3/5 GPS outage")
    out_log = ex.run_mission("pid", gps_outage=ex.OUTAGE)
    summary["gps_outage"] = ex.outage_metrics(out_log)
    pl.plot_outage(out_log, ex.OUTAGE, OUT / "gps_outage.png")

    n = 10 if args.quick else args.runs
    print(f"4/5 Monte Carlo ({n} runs per controller)")
    mc = ex.run_monte_carlo(n)
    summary["monte_carlo"] = {name: ex.summarize_mc(runs) for name, runs in mc.items()}
    (OUT / "monte_carlo_runs.json").write_text(json.dumps(rounded(mc), indent=1))
    pl.plot_monte_carlo(mc, OUT / "monte_carlo.png")

    (OUT / "summary.json").write_text(json.dumps(rounded(summary), indent=2))

    if not args.quick:
        print("5/5 animation")
        from quadsim.animate import render_flight
        render_flight(main_log, traj, OUT / "flight.mp4")
    print(f"done in {time.time() - t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
