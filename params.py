"""Physical parameters of the simulated quadrotor.

The numbers describe a ~1.5 kg, 450 mm-class quadrotor in an "X" layout with a
2:1 thrust-to-weight ratio. They are in the range of common hobby/research
frames; they are not taken from any specific commercial vehicle.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

GRAVITY = 9.81  # m/s^2


@dataclass
class QuadParams:
    mass: float = 1.5                      # kg
    inertia: np.ndarray = field(            # kg m^2, body frame
        default_factory=lambda: np.diag([0.029, 0.029, 0.055]))
    arm_length: float = 0.225               # m, center to motor
    k_thrust: float = 1.1e-5                # N / (rad/s)^2   thrust = k * w^2
    k_yaw: float = 0.016                    # m   reaction torque = k_yaw * thrust
    motor_tau: float = 0.03                 # s   first-order motor spin-up lag
    rotor_speed_max: float = 820.0          # rad/s (~7800 rpm)
    rotor_speed_min: float = 0.0            # rad/s
    drag_coeff: float = 0.06                # N / (m/s)^2, lumped 0.5*rho*Cd*A

    # Motor layout ("X" frame), listed in this order:
    #   0 = front-left, 1 = front-right, 2 = rear-right, 3 = rear-left
    # Spin directions: diagonal pairs spin the same way so yaw torques cancel.
    spin: tuple = (1.0, -1.0, 1.0, -1.0)

    @property
    def weight(self) -> float:
        return self.mass * GRAVITY

    @property
    def thrust_max_per_motor(self) -> float:
        return self.k_thrust * self.rotor_speed_max ** 2

    @property
    def hover_rotor_speed(self) -> float:
        return float(np.sqrt(self.weight / (4.0 * self.k_thrust)))

    def motor_positions(self) -> np.ndarray:
        """(4, 2) array of motor [x, y] positions in the body frame."""
        d = self.arm_length / np.sqrt(2.0)
        return np.array([[d, d], [d, -d], [-d, -d], [-d, d]])


def allocation_matrix(p: QuadParams) -> np.ndarray:
    """Maps the four motor thrusts to [total thrust, roll, pitch, yaw torque].

    A thrust f pushing up (+z_body) at body position (x, y) creates torque
    r x F = (y*f, -x*f, 0). Each spinning rotor also twists the frame the
    opposite way it spins, which gives the yaw row.
    """
    pos = p.motor_positions()
    spin = np.asarray(p.spin)
    return np.vstack([
        np.ones(4),
        pos[:, 1],
        -pos[:, 0],
        spin * p.k_yaw,
    ])
