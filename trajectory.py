"""Waypoint trajectory generator.

Between two waypoints the vehicle follows a minimum-jerk (quintic) profile:

    s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5,   tau = t / T  in [0, 1]

which starts and ends with zero velocity and zero acceleration, so the
commands are smooth. Peak speed on a segment of length d is 1.875 * d / T,
so T is chosen to keep that under max_speed. Yaw is blended the same way.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Waypoint:
    position: tuple
    yaw_deg: float = 0.0
    hold: float = 0.0       # s to hover here before moving on


@dataclass
class Reference:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    yaw: float
    yaw_rate: float


def _min_jerk(tau: float):
    """Returns s, ds/dtau, d2s/dtau2 of the min-jerk blend."""
    tau = min(max(tau, 0.0), 1.0)
    t2, t3 = tau * tau, tau * tau * tau
    s = 10 * t3 - 15 * t3 * tau + 6 * t3 * t2
    ds = 30 * t2 - 60 * t3 + 30 * t2 * t2
    dds = 60 * tau - 180 * t2 + 120 * t3
    return s, ds, dds


class WaypointTrajectory:
    def __init__(self, waypoints, max_speed: float = 4.0, max_yaw_rate_deg: float = 60.0,
                 min_segment_time: float = 1.5):
        if len(waypoints) < 2:
            raise ValueError("need at least two waypoints")
        self.waypoints = list(waypoints)
        # Each piece is (t0, duration, p0, p1, yaw0, yaw1); a hold has p0 == p1.
        self.pieces = []
        t = 0.0
        for i, wp in enumerate(self.waypoints):
            p = np.asarray(wp.position, dtype=float)
            yaw = np.radians(wp.yaw_deg)
            if wp.hold > 0.0:
                self.pieces.append((t, wp.hold, p, p, yaw, yaw))
                t += wp.hold
            if i + 1 < len(self.waypoints):
                nxt = self.waypoints[i + 1]
                p1 = np.asarray(nxt.position, dtype=float)
                yaw1 = np.radians(nxt.yaw_deg)
                dist = float(np.linalg.norm(p1 - p))
                T = max(min_segment_time,
                        1.875 * dist / max_speed,
                        1.875 * abs(yaw1 - yaw) / np.radians(max_yaw_rate_deg))
                self.pieces.append((t, T, p, p1, yaw, yaw1))
                t += T
        self.duration = t
        self._starts = np.array([pc[0] for pc in self.pieces])

    def sample(self, t: float) -> Reference:
        idx = int(np.searchsorted(self._starts, t, side="right")) - 1
        idx = min(max(idx, 0), len(self.pieces) - 1)
        t0, T, p0, p1, y0, y1 = self.pieces[idx]
        s, ds, dds = _min_jerk((t - t0) / T)
        d = p1 - p0
        dyaw = y1 - y0
        return Reference(position=p0 + s * d,
                         velocity=(ds / T) * d,
                         acceleration=(dds / T ** 2) * d,
                         yaw=y0 + s * dyaw,
                         yaw_rate=(ds / T) * dyaw)

    def sample_path(self, n: int = 600) -> np.ndarray:
        ts = np.linspace(0.0, self.duration, n)
        return np.array([self.sample(t).position for t in ts])


def default_mission() -> WaypointTrajectory:
    """Take off, fly a 10 m box at two altitudes while turning, land.

    The 3 s wait on the pad lets the navigation filter settle on GPS before
    take-off, as real autopilots do.
    """
    wps = [
        Waypoint((0, 0, 0), 0, hold=3.0),
        Waypoint((0, 0, 5), 0, hold=1.0),
        Waypoint((10, 0, 5), 0, hold=0.5),
        Waypoint((10, 10, 6), 90, hold=0.5),
        Waypoint((0, 10, 6), 180, hold=0.5),
        Waypoint((0, 0, 5), 270, hold=1.0),
        Waypoint((0, 0, 0), 270, hold=2.0),
    ]
    return WaypointTrajectory(wps, max_speed=4.0)


def hover_mission(altitude: float = 5.0, duration: float = 12.0) -> WaypointTrajectory:
    """Hold position at a fixed altitude (used for gust tests)."""
    return WaypointTrajectory([Waypoint((0, 0, altitude), 0, hold=duration),
                               Waypoint((0, 0, altitude), 0)], min_segment_time=0.1)
