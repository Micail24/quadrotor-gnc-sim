"""Simulated sensors with realistic flaws (noise, bias, slow update rates).

Noise levels are in the range of low-cost MEMS IMUs and consumer GPS
receivers. Each sensor has its own random generator seed so runs are
repeatable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import GRAVITY

G_VEC = np.array([0.0, 0.0, -GRAVITY])


@dataclass
class IMUSpec:
    accel_noise: float = 0.05          # m/s^2 per sample (1 sigma)
    gyro_noise: float = 0.004          # rad/s per sample
    accel_bias_sigma: float = 0.08     # m/s^2, spread of the turn-on bias
    gyro_bias_sigma: float = 0.01      # rad/s  (~0.6 deg/s)
    accel_bias_walk: float = 0.002     # m/s^2 / sqrt(s)
    gyro_bias_walk: float = 2e-4       # rad/s / sqrt(s)


class IMU:
    """Accelerometer + gyroscope.

    The accelerometer measures *specific force*: acceleration minus gravity,
    expressed in the body frame. Sitting still on a table it reads +9.81 up.
    """

    def __init__(self, spec: IMUSpec | None = None, rng=None):
        self.spec = spec if spec is not None else IMUSpec()
        self.rng = rng if rng is not None else np.random.default_rng(1)
        s = self.spec
        self.accel_bias = s.accel_bias_sigma * self.rng.standard_normal(3)
        self.gyro_bias = s.gyro_bias_sigma * self.rng.standard_normal(3)

    def measure(self, R: np.ndarray, accel_world: np.ndarray, omega: np.ndarray, dt: float):
        s = self.spec
        self.accel_bias += s.accel_bias_walk * np.sqrt(dt) * self.rng.standard_normal(3)
        self.gyro_bias += s.gyro_bias_walk * np.sqrt(dt) * self.rng.standard_normal(3)
        accel = R.T @ (accel_world - G_VEC) + self.accel_bias + s.accel_noise * self.rng.standard_normal(3)
        gyro = omega + self.gyro_bias + s.gyro_noise * self.rng.standard_normal(3)
        return accel, gyro


class GPS:
    """Position + velocity fixes at a low rate (10 Hz by default)."""

    def __init__(self, rate_hz: float = 10.0, pos_sigma=(0.7, 0.7, 1.2), vel_sigma: float = 0.1,
                 rng=None):
        self.rate_hz = rate_hz
        self.pos_sigma = np.asarray(pos_sigma, dtype=float)
        self.vel_sigma = np.full(3, vel_sigma)
        self.rng = rng if rng is not None else np.random.default_rng(2)

    def measure(self, position, velocity):
        return (position + self.pos_sigma * self.rng.standard_normal(3),
                velocity + self.vel_sigma * self.rng.standard_normal(3))


class Barometer:
    """Altitude from air pressure, 25 Hz."""

    def __init__(self, rate_hz: float = 25.0, sigma: float = 0.3, rng=None):
        self.rate_hz = rate_hz
        self.sigma = sigma
        self.rng = rng if rng is not None else np.random.default_rng(3)

    def measure(self, altitude: float) -> float:
        return altitude + self.sigma * self.rng.standard_normal()


class Magnetometer:
    """Earth's magnetic field direction in the body frame (a digital compass), 50 Hz.

    The default field is a unit vector roughly like Northern California's:
    pointing north and steeply downward. World axes are x = east, y = north,
    z = up.
    """

    def __init__(self, rate_hz: float = 50.0, field=(0.10, 0.48, -0.87), sigma: float = 0.02,
                 rng=None):
        self.rate_hz = rate_hz
        f = np.asarray(field, dtype=float)
        self.field_world = f / np.linalg.norm(f)
        self.sigma = sigma
        self.rng = rng if rng is not None else np.random.default_rng(4)

    def measure(self, R: np.ndarray) -> np.ndarray:
        return R.T @ self.field_world + self.sigma * self.rng.standard_normal(3)
