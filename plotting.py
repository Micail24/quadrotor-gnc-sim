"""Result plots (static PNGs).

Colors: the reference path is gray and dashed, the true flight is blue, the
filter's estimate is orange, a second controller is orange as well. Gray
dots are raw GPS fixes.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BAND = "#cce3fd"
SHADE = "#f2f2f2"
CRITICAL = "#dc3c3d"


def style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.size": 9.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK2, "ytick.color": INK2,
        "legend.frameon": False, "legend.fontsize": 8.5, "lines.linewidth": 1.6,
    })


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------ mission
def plot_mission_3d(log, trajectory, path):
    style()
    fig = plt.figure(figsize=(7.5, 6.0))
    ax = fig.add_subplot(111, projection="3d")
    ref = trajectory.sample_path(800)
    ax.plot(ref[:, 0], ref[:, 1], ref[:, 2], "--", color=INK2, lw=1.2, label="Planned path")
    if len(log.gps_pos):
        g = log.gps_pos[log.gps_pos[:, 2] >= 0.0]
        ax.scatter(g[:, 0], g[:, 1], g[:, 2], s=4, color="#b0b0b0", alpha=0.7, label="Raw GPS fixes")
    ax.plot(log.pos[:, 0], log.pos[:, 1], log.pos[:, 2], color=BLUE, lw=1.8, label="Actual flight")
    if log.used_estimator:
        ax.plot(log.est_pos[:, 0], log.est_pos[:, 1], log.est_pos[:, 2], color=ORANGE, lw=1.0,
                alpha=0.9, label="Kalman filter estimate")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Up (m)")
    ax.set_zlim(0, max(ref[:, 2].max(), log.pos[:, 2].max()) + 2.0)
    ax.set_box_aspect((1, 1, 0.55))
    ax.view_init(elev=24, azim=-58)
    ax.set_title("Waypoint mission in wind")
    ax.legend(loc="upper left")
    _save(fig, path)


def plot_tracking(log, path):
    style()
    fig, axes = plt.subplots(4, 1, figsize=(8, 8.2), sharex=True)
    names = ["East (m)", "North (m)", "Up (m)"]
    for i, ax in enumerate(axes[:3]):
        ax.plot(log.t, log.ref_pos[:, i], "--", color=INK2, lw=1.2, label="Planned")
        ax.plot(log.t, log.pos[:, i], color=BLUE, label="Actual")
        if log.used_estimator:
            ax.plot(log.t, log.est_pos[:, i], color=ORANGE, lw=1.0, label="Estimated")
        ax.set_ylabel(names[i])
    axes[0].legend(loc="upper right", ncol=3)
    axes[0].set_title("Position tracking")
    err = log.tracking_error()
    axes[3].plot(log.t, err * 100, color=BLUE)
    axes[3].set_ylabel("Tracking error (cm)")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylim(bottom=0)
    _save(fig, path)


# ---------------------------------------------------------------- estimator
def plot_ekf(log, path, outage=None):
    style()
    fig, axes = plt.subplots(4, 1, figsize=(8, 8.2), sharex=True)
    err = log.est_pos - log.pos
    labels = ["East error (m)", "North error (m)", "Up error (m)"]
    for i, ax in enumerate(axes[:3]):
        s3 = 3 * log.est_sigma[:, i]
        ax.fill_between(log.t, -s3, s3, color=BAND, lw=0, label="Filter's ±3σ bound")
        ax.plot(log.t, err[:, i], color=BLUE, lw=1.0, label="Actual error")
        ax.set_ylabel(labels[i])
        ax.set_ylim(-1.5, 1.5)
        if outage:
            ax.axvspan(*outage, color=SHADE, zorder=0)
    yaw_err = np.degrees((log.est_euler[:, 2] - log.euler[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    s3 = 3 * np.degrees(log.est_sigma[:, 8])
    axes[3].fill_between(log.t, -s3, s3, color=BAND, lw=0)
    axes[3].plot(log.t, yaw_err, color=BLUE, lw=1.0)
    axes[3].set_ylabel("Yaw error (deg)")
    axes[3].set_ylim(-12, 12)
    axes[3].set_xlabel("Time (s)")
    if outage:
        axes[3].axvspan(*outage, color=SHADE, zorder=0)
    axes[0].legend(loc="upper right", ncol=2)
    axes[0].set_title("Kalman filter error stays inside its own uncertainty bound")
    _save(fig, path)


def plot_biases(log, path):
    style()
    fig, axes = plt.subplots(2, 3, figsize=(9, 4.8), sharex=True)
    axis_names = "xyz"
    for j in range(3):
        ax = axes[0, j]
        ax.plot(log.t, np.degrees(log.gyro_bias[:, j]), "--", color=INK2, lw=1.2, label="True")
        ax.plot(log.t, np.degrees(log.est_gyro_bias[:, j]), color=ORANGE, lw=1.2, label="Estimated")
        ax.set_title(f"Gyro bias, {axis_names[j]} (deg/s)", fontsize=9.5)
        ax = axes[1, j]
        ax.plot(log.t, log.accel_bias[:, j], "--", color=INK2, lw=1.2)
        ax.plot(log.t, log.est_accel_bias[:, j], color=ORANGE, lw=1.2)
        ax.set_title(f"Accel bias, {axis_names[j]} (m/s²)", fontsize=9.5)
        ax.set_xlabel("Time (s)")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle("The filter learns each sensor's hidden offset while flying", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold", color=INK)
    fig.tight_layout()
    _save(fig, path)


def plot_outage(log, outage, path):
    style()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    h_err = np.linalg.norm(log.est_pos[:, :2] - log.pos[:, :2], axis=1)
    h_bound = 3 * np.sqrt(log.est_sigma[:, 0] ** 2 + log.est_sigma[:, 1] ** 2)
    ax.axvspan(*outage, color=SHADE, zorder=0)
    ax.fill_between(log.t, 0, h_bound, color=BAND, lw=0, label="Filter's 3σ bound")
    ax.plot(log.t, h_err, color=BLUE, lw=1.2, label="Actual horizontal error")
    ax.text(0.5 * (outage[0] + outage[1]), ax.get_ylim()[1] * 0.92, "GPS lost", ha="center",
            va="top", color=INK2, fontsize=9)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Horizontal error (m)")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left")
    ax.set_title("GPS outage: error grows, the filter knows it, and recovers")
    _save(fig, path)


# --------------------------------------------------------------------- gusts
def plot_gust(gust_logs: dict, sweep: dict, path):
    """gust_logs: {name: SimLog}; sweep: {"amplitudes": [...], name: [peak deviations]}"""
    style()
    fig = plt.figure(figsize=(9.5, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0], height_ratios=[1.0, 2.2])
    ax_w = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[1, 0], sharex=ax_w)
    ax_s = fig.add_subplot(gs[:, 1])
    colors = [BLUE, ORANGE]
    first = next(iter(gust_logs.values()))
    ax_w.plot(first.t, first.wind[:, 0], color=INK2)
    ax_w.set_ylabel("Wind (m/s)")
    ax_w.set_title("1-cosine gust from the west")
    for (name, log), c in zip(gust_logs.items(), colors):
        dev = np.linalg.norm(log.pos - log.ref_pos, axis=1)
        ax_d.plot(log.t, dev * 100, color=c, label=name)
    ax_d.set_ylabel("Distance from hover point (cm)")
    ax_d.set_xlabel("Time (s)")
    ax_d.set_ylim(bottom=0)
    ax_d.legend(loc="upper right")
    amps = sweep["amplitudes"]
    for (name, _), c in zip(gust_logs.items(), colors):
        ax_s.plot(amps, np.asarray(sweep[name]) * 100, "o-", color=c, ms=5, label=name)
    ax_s.set_xlabel("Peak gust speed (m/s)")
    ax_s.set_ylabel("Worst drift (cm)")
    ax_s.set_title("Gust sweep")
    ax_s.set_ylim(bottom=0)
    ax_s.legend(loc="upper left")
    fig.tight_layout()
    _save(fig, path)


# --------------------------------------------------------------- Monte Carlo
def plot_monte_carlo(mc: dict, path):
    """mc: {controller name: list of metric dicts}"""
    style()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    colors = [BLUE, ORANGE]
    rng = np.random.default_rng(0)
    panels = [("tracking_rms_m", "RMS tracking error (cm)", 100.0),
              ("tracking_max_m", "Worst tracking error (cm)", 100.0)]
    names = list(mc.keys())
    for ax, (key, label, scale) in zip(axes[:2], panels):
        for i, name in enumerate(names):
            vals = np.array([r[key] for r in mc[name]]) * scale
            x = i + rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(x, vals, s=12, color=colors[i], alpha=0.75, lw=0)
            ax.plot([i - 0.25, i + 0.25], [np.median(vals)] * 2, color=INK, lw=1.6)
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
    axes[0].set_title(f"{len(mc[names[0]])} randomized flights per controller")
    ax = axes[2]
    all_runs = mc[names[0]]  # sensor noise is shared by both controllers' runs
    gps = np.array([r["gps_pos_rms_m"] for r in all_runs])
    ekf = np.array([r["ekf_pos_rms_m"] for r in all_runs])
    x = rng.uniform(-0.14, 0.14, size=len(gps))
    ax.scatter(x, gps, s=12, color="#9c9c9c", lw=0, alpha=0.8)
    ax.scatter(1 + x, ekf, s=12, color=ORANGE, lw=0, alpha=0.8)
    for i, v in enumerate([gps, ekf]):
        ax.plot([i - 0.25, i + 0.25], [np.median(v)] * 2, color=INK, lw=1.6)
    ax.set_xticks([0, 1], ["Raw GPS", "Kalman filter"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("RMS position error (m)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Navigation accuracy ({len(all_runs)} flights)")
    fig.tight_layout()
    _save(fig, path)
