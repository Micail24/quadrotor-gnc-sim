"""6-degree-of-freedom rigid-body model of a quadrotor.

State (17 numbers):
    position p (3, world)      velocity v (3, world)
    attitude q (4, quaternion) body rates w (3, body)
    rotor speeds (4, rad/s)

Equations of motion:
    p'     = v
    m v'   = R @ [0, 0, T] + F_drag + m g
    q'     = 0.5 * q ⊗ [0, w]
    J w'   = tau - w x (J w)
    rotor' = (rotor_cmd - rotor) / motor_tau          (motor lag)

Thrust per motor is k * rotor^2; the allocation matrix turns the four thrusts
into total thrust T and body torques tau. Drag uses the air-relative velocity,
which is how wind pushes the vehicle around. Integration is 4th-order
Runge-Kutta with a fixed step.
"""
from __future__ import annotations

import numpy as np

from .params import GRAVITY, QuadParams, allocation_matrix
from .rotations import quat_multiply, quat_normalize, quat_to_rotmat

G_VEC = np.array([0.0, 0.0, -GRAVITY])


class Quadrotor:
    def __init__(self, params: QuadParams | None = None, mass_scale: float = 1.0):
        self.params = params if params is not None else QuadParams()
        p = self.params
        # The "true" mass may differ from the nominal one the controller assumes.
        self.mass = p.mass * mass_scale
        self.J = p.inertia.copy()
        self.J_inv = np.linalg.inv(self.J)
        self.alloc = allocation_matrix(p)
        self.state = np.zeros(17)
        self.contact_dv = np.zeros(3)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self, position=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0),
              rotor_speed: float = 0.0):
        self.state[:] = 0.0
        self.state[0:3] = position
        self.state[6:10] = quat
        self.state[13:17] = rotor_speed

    @property
    def position(self): return self.state[0:3]

    @property
    def velocity(self): return self.state[3:6]

    @property
    def quat(self): return self.state[6:10]

    @property
    def omega(self): return self.state[10:13]

    @property
    def rotor_speed(self): return self.state[13:17]

    @property
    def rotation(self): return quat_to_rotmat(self.quat)

    @property
    def on_ground(self) -> bool:
        return self.state[2] <= 1e-9

    # ---------------------------------------------------------------- physics
    def motor_thrusts(self, rotor_speed: np.ndarray) -> np.ndarray:
        return self.params.k_thrust * rotor_speed * rotor_speed

    def _derivative(self, x: np.ndarray, rotor_cmd: np.ndarray, wind: np.ndarray) -> np.ndarray:
        p = self.params
        vel = x[3:6]
        q = x[6:10]
        w = x[10:13]
        rotor = x[13:17]

        R = quat_to_rotmat(q)
        u = self.alloc @ self.motor_thrusts(rotor)          # [T, tau_x, tau_y, tau_z]
        air = vel - wind
        drag = -p.drag_coeff * np.linalg.norm(air) * air

        dx = np.empty(17)
        dx[0:3] = vel
        dx[3:6] = (R[:, 2] * u[0] + drag) / self.mass + G_VEC
        dx[6:10] = 0.5 * quat_multiply(q, np.array([0.0, w[0], w[1], w[2]]))
        dx[10:13] = self.J_inv @ (u[1:] - np.cross(w, self.J @ w))
        dx[13:17] = (rotor_cmd - rotor) / p.motor_tau
        return dx

    def acceleration(self, wind: np.ndarray, rotor_cmd: np.ndarray | None = None) -> np.ndarray:
        """World-frame acceleration from thrust, drag and gravity right now.

        Ground reaction forces are not included here; they show up through
        pop_contact_dv() instead, so resting on the ground still reads
        correctly once both are added.
        """
        cmd = self.rotor_speed if rotor_cmd is None else rotor_cmd
        return self._derivative(self.state, cmd, wind)[3:6]

    def step(self, dt: float, rotor_cmd: np.ndarray, wind: np.ndarray) -> None:
        """Advance the state by dt seconds with RK4."""
        p = self.params
        rotor_cmd = np.clip(rotor_cmd, p.rotor_speed_min, p.rotor_speed_max)
        x = self.state
        k1 = self._derivative(x, rotor_cmd, wind)
        k2 = self._derivative(x + 0.5 * dt * k1, rotor_cmd, wind)
        k3 = self._derivative(x + 0.5 * dt * k2, rotor_cmd, wind)
        k4 = self._derivative(x + dt * k3, rotor_cmd, wind)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[6:10] = quat_normalize(x[6:10])

        # Very simple ground: no sinking below z = 0; sitting still while on it.
        if x[2] <= 0.0:
            x[2] = 0.0
            if x[5] < 0.0:
                # Record the sudden velocity change so the accelerometer can
                # "feel" the touchdown bump, like a real one would.
                self.contact_dv += -x[3:6]
                x[3:6] = 0.0
            x[10:13] = 0.0
        self.state = x

    def pop_contact_dv(self) -> np.ndarray:
        """Velocity change from ground impacts since the last call."""
        dv = self.contact_dv.copy()
        self.contact_dv[:] = 0.0
        return dv
