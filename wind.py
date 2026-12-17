"""Wind model: steady wind + random turbulence + scripted gusts.

Turbulence is a first-order Gauss-Markov (Ornstein-Uhlenbeck) process on each
axis, a simple stand-in for the Dryden model: it wanders around zero with a
chosen strength (sigma) and "memory" (tau). Gusts use the standard 1-cosine
shape, which ramps smoothly up to a peak and back down.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Gust:
    t_start: float          # s
    duration: float         # s
    amplitude: np.ndarray   # m/s, peak wind vector (world frame)

    def velocity(self, t: float) -> np.ndarray:
        if t < self.t_start or t > self.t_start + self.duration:
            return np.zeros(3)
        phase = (t - self.t_start) / self.duration
        return 0.5 * np.asarray(self.amplitude) * (1.0 - np.cos(2.0 * np.pi * phase))


class WindModel:
    def __init__(self, mean=(0.0, 0.0, 0.0), turbulence_sigma: float = 0.0,
                 turbulence_tau: float = 2.0, gusts=(), rng=None):
        self.mean = np.asarray(mean, dtype=float)
        # Vertical turbulence is usually weaker than horizontal.
        self.sigma = turbulence_sigma * np.array([1.0, 1.0, 0.5])
        self.tau = turbulence_tau
        self.gusts = list(gusts)
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.turbulence = np.zeros(3)

    def step(self, t: float, dt: float) -> np.ndarray:
        """Advance turbulence by dt and return the wind velocity at time t."""
        if np.any(self.sigma > 0.0):
            a = np.exp(-dt / self.tau)
            self.turbulence = (a * self.turbulence
                               + self.sigma * np.sqrt(1.0 - a * a) * self.rng.standard_normal(3))
        wind = self.mean + self.turbulence
        for g in self.gusts:
            wind = wind + g.velocity(t)
        return wind
