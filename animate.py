"""3D flight animation (MP4) of a simulation log.

The drone is drawn 4x larger than life so it is visible in a 15 m scene.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from .params import QuadParams  # noqa: E402
from .plotting import BLUE, INK, INK2, ORANGE, style  # noqa: E402
from .rotations import quat_to_rotmat  # noqa: E402

DRAW_SCALE = 4.0


def _rotor_circle(center, R, radius, n=16):
    a = np.linspace(0, 2 * np.pi, n)
    pts = np.stack([radius * np.cos(a), radius * np.sin(a), np.zeros(n)], axis=1)
    return center + pts @ R.T


def render_flight(log, trajectory, path, fps: int = 25, speed: float = 1.0, trail_s: float = 6.0,
                  dpi: int = 110):
    style()
    params = QuadParams()
    arm = params.motor_positions() * DRAW_SCALE
    arm3 = np.column_stack([arm, np.zeros(4)])
    rotor_r = 0.11 * DRAW_SCALE

    t_frames = np.arange(0.0, log.t[-1], speed / fps)
    idx = np.searchsorted(log.t, t_frames)
    trail_n = int(trail_s / (log.t[1] - log.t[0]))

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0, right=1, bottom=0.07, top=1)
    ref = trajectory.sample_path(800)
    lo = np.minimum(ref.min(axis=0), log.pos.min(axis=0)) - 2.0
    hi = np.maximum(ref.max(axis=0), log.pos.max(axis=0)) + 2.0
    lo[2] = 0.0
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(0, hi[2] + 1.0)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], (hi[2] + 1.0) * 1.2))
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Up (m)")
    ax.view_init(elev=22, azim=-60)
    ax.plot(ref[:, 0], ref[:, 1], ref[:, 2], "--", color=INK2, lw=1.0, alpha=0.8)

    trail, = ax.plot([], [], [], color=BLUE, lw=1.8)
    arm_a, = ax.plot([], [], [], color=INK, lw=2.4)
    arm_b, = ax.plot([], [], [], color=INK, lw=2.4)
    rotors = [ax.plot([], [], [], color=BLUE if i < 2 else ORANGE, lw=1.6)[0] for i in range(4)]
    shadow_a, = ax.plot([], [], [], color="#bdbdbd", lw=2.0)
    shadow_b, = ax.plot([], [], [], color="#bdbdbd", lw=2.0)
    est_dot, = ax.plot([], [], [], "o", color=ORANGE, ms=4)
    hud = fig.text(0.03, 0.95, "", family="monospace", fontsize=10, color=INK, va="top")
    fig.text(0.03, 0.02, "Blue rotors = front.  Orange dot = Kalman filter estimate.  "
             "Drone drawn 4x size.", fontsize=8.5, color=INK2)

    writer = FFMpegWriter(fps=fps, codec="libx264",
                          extra_args=["-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(path), dpi=dpi):
        for k, i in enumerate(idx):
            p = log.pos[i]
            R = quat_to_rotmat(log.quat[i])
            motors = p + arm3 @ R.T
            arm_a.set_data_3d(*motors[[0, 2]].T)
            arm_b.set_data_3d(*motors[[1, 3]].T)
            for j in range(4):
                c = _rotor_circle(motors[j], R, rotor_r)
                rotors[j].set_data_3d(c[:, 0], c[:, 1], c[:, 2])
            sh = motors.copy()
            sh[:, 2] = 0.0
            shadow_a.set_data_3d(*sh[[0, 2]].T)
            shadow_b.set_data_3d(*sh[[1, 3]].T)
            s = max(0, i - trail_n)
            trail.set_data_3d(log.pos[s:i + 1, 0], log.pos[s:i + 1, 1], log.pos[s:i + 1, 2])
            if log.used_estimator:
                e = log.est_pos[i]
                est_dot.set_data_3d([e[0]], [e[1]], [e[2]])
            spd = np.linalg.norm(log.vel[i])
            wind = np.linalg.norm(log.wind[i])
            err = np.linalg.norm(log.pos[i] - log.ref_pos[i]) * 100
            hud.set_text(f"t = {log.t[i]:5.1f} s   speed {spd:4.1f} m/s   wind {wind:4.1f} m/s\n"
                         f"altitude {p[2]:4.1f} m   off-path {err:4.0f} cm   "
                         f"yaw {np.degrees(log.euler[i, 2]) % 360:4.0f}°")
            writer.grab_frame()
    plt.close(fig)
