"""Flight controllers and the motor mixer.

Two controllers share one interface, update(dt, state_estimate, reference)
-> (total_thrust, body_torque):

1. CascadedController - the classic design used by most flight stacks:
   an outer PID loop on position picks a desired acceleration, which sets
   the desired thrust direction (tilt) and size; an inner geometric attitude
   controller on SO(3) (Lee, Leok & McClamroch, 2010) turns the vehicle to
   that tilt. Works directly on rotation matrices, so no Euler-angle
   singularities.

2. LQRController - one linear-quadratic regulator for the whole vehicle,
   designed on the model linearized about hover and augmented with position
   integrators (so it removes steady wind offsets). Gains come from solving
   the continuous algebraic Riccati equation with Bryson's-rule weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_continuous_are

from .params import GRAVITY, QuadParams, allocation_matrix
from .rotations import rot_z, rotmat_to_euler, vee, wrap_angle
from .trajectory import Reference

E3 = np.array([0.0, 0.0, 1.0])


@dataclass
class StateEstimate:
    position: np.ndarray
    velocity: np.ndarray
    rotation: np.ndarray   # body-to-world
    omega: np.ndarray      # body rates, rad/s


# --------------------------------------------------------------------- mixer
class Mixer:
    """Turns [thrust, torques] into rotor speed commands.

    If a motor would need more than it can give (or less than zero), the
    mixer first gives up yaw, then shifts all four motors together. Shifting
    together changes only total thrust, so roll/pitch control - what keeps
    the vehicle upright - is protected.
    """

    def __init__(self, params: QuadParams):
        self.params = params
        self.A = allocation_matrix(params)
        self.A_inv = np.linalg.inv(self.A)
        self.f_max = params.thrust_max_per_motor
        self.saturated = False

    def motor_thrusts(self, thrust: float, torque: np.ndarray) -> np.ndarray:
        f = self.A_inv @ np.array([thrust, torque[0], torque[1], torque[2]])
        self.saturated = bool(f.min() < 0.0 or f.max() > self.f_max)
        if self.saturated:
            f = self.A_inv @ np.array([thrust, torque[0], torque[1], 0.0])
            lo, hi = f.min(), f.max()
            if lo < 0.0:
                f = f - lo
            elif hi > self.f_max:
                f = f - (hi - self.f_max)
            f = np.clip(f, 0.0, self.f_max)
        return f

    def __call__(self, thrust: float, torque: np.ndarray) -> np.ndarray:
        f = self.motor_thrusts(thrust, torque)
        return np.sqrt(f / self.params.k_thrust)


# ------------------------------------------------------- cascaded controller
class CascadedController:
    name = "PID + geometric attitude"

    def __init__(self, params: QuadParams | None = None):
        self.params = params if params is not None else QuadParams()
        p = self.params
        self.m = p.mass                      # nominal mass (may be wrong!)
        self.J = p.inertia
        # Position loop gains by pole placement. Each axis behaves like
        #   e''' + kd e'' + kp e' + ki e = 0
        # x/y poles at -0.5, -2, -2 rad/s:   (s+0.5)(s+2)^2   = s^3 + 4.5 s^2 + 6 s + 2
        # z   poles at -0.5, -2.5, -2.5:     (s+0.5)(s+2.5)^2 = s^3 + 5.5 s^2 + 8.75 s + 3.125
        self.kp = np.array([6.0, 6.0, 8.75])
        self.kd = np.array([4.5, 4.5, 5.5])
        self.ki = np.array([2.0, 2.0, 3.125])
        self.integral_limit = 3.0            # m*s
        self.max_tilt = np.radians(35.0)
        # Attitude loop: ~12 rad/s roll/pitch, ~4 rad/s yaw (yaw authority is weak).
        wn = np.array([12.0, 12.0, 4.0])
        zeta = np.array([0.8, 0.8, 0.9])
        Jd = np.diag(self.J)
        self.kR = Jd * wn ** 2
        self.kw = Jd * 2.0 * zeta * wn
        self.integral = np.zeros(3)
        self.last_R_des = np.eye(3)

    def reset(self):
        self.integral[:] = 0.0

    def update(self, dt: float, est: StateEstimate, ref: Reference):
        # ---- outer loop: position PID -> desired acceleration
        e_p = ref.position - est.position
        e_v = ref.velocity - est.velocity
        self.integral = np.clip(self.integral + e_p * dt, -self.integral_limit, self.integral_limit)
        a_cmd = ref.acceleration + self.kp * e_p + self.kd * e_v + self.ki * self.integral

        a_cmd[2] = np.clip(a_cmd[2], -0.7 * GRAVITY, 0.8 * GRAVITY)
        a_h_max = (a_cmd[2] + GRAVITY) * np.tan(self.max_tilt)
        a_h = np.linalg.norm(a_cmd[:2])
        if a_h > a_h_max:
            a_cmd[:2] *= a_h_max / a_h

        # ---- desired thrust vector and attitude
        F = self.m * (a_cmd + GRAVITY * E3)
        R = est.rotation
        thrust = float(F @ R[:, 2])
        b3 = F / np.linalg.norm(F)
        b1c = np.array([np.cos(ref.yaw), np.sin(ref.yaw), 0.0])
        b2 = np.cross(b3, b1c)
        b2 /= np.linalg.norm(b2)
        b1 = np.cross(b2, b3)
        R_des = np.column_stack([b1, b2, b3])
        self.last_R_des = R_des

        # ---- inner loop: geometric attitude control on SO(3)
        e_R = 0.5 * vee(R_des.T @ R - R.T @ R_des)
        omega_des = R.T @ R_des @ np.array([0.0, 0.0, ref.yaw_rate])
        e_w = est.omega - omega_des
        w = est.omega
        torque = -self.kR * e_R - self.kw * e_w + np.cross(w, self.J @ w)
        return thrust, torque


# ------------------------------------------------------------ LQR controller
def hover_linear_model(params: QuadParams):
    """Linearized hover model with position integrators.

    States: [p(3), v(3), roll, pitch, yaw, body rates(3), integral of p (3)]
    Inputs: [extra thrust, tau_x, tau_y, tau_z]
    Small-angle physics: x'' = g*pitch, y'' = -g*roll, z'' = dT/m.
    """
    m, J = params.mass, params.inertia
    A = np.zeros((15, 15))
    B = np.zeros((15, 4))
    A[0:3, 3:6] = np.eye(3)
    A[3, 7] = GRAVITY
    A[4, 6] = -GRAVITY
    A[6:9, 9:12] = np.eye(3)
    A[12:15, 0:3] = np.eye(3)
    B[5, 0] = 1.0 / m
    B[9:12, 1:4] = np.linalg.inv(J)
    return A, B


class LQRController:
    name = "LQR + integral"

    def __init__(self, params: QuadParams | None = None):
        self.params = params if params is not None else QuadParams()
        p = self.params
        self.m = p.mass
        self.J = p.inertia
        A, B = hover_linear_model(p)
        # Bryson's rule: weight = 1 / (largest acceptable value)^2
        # (Tuned so nominal tracking is close to the PID design, for a fair comparison.)
        x_max = np.array([0.3, 0.3, 0.25,       # position error, m
                          1.2, 1.2, 1.0,        # velocity error, m/s
                          0.35, 0.35, 0.5,      # roll, pitch, yaw error, rad
                          3.0, 3.0, 2.0,        # body rates, rad/s
                          0.5, 0.5, 0.4])       # integrated position error, m*s
        u_max = np.array([6.0, 0.6, 0.6, 0.08])  # N, N*m, N*m, N*m
        Q = np.diag(1.0 / x_max ** 2)
        R = np.diag(1.0 / u_max ** 2)
        P = solve_continuous_are(A, B, Q, R)
        self.K = np.linalg.solve(R, B.T @ P)
        self.closed_loop_poles = np.linalg.eigvals(A - B @ self.K)
        self.integral = np.zeros(3)
        self.integral_limit = 3.0
        self.max_tilt = np.radians(35.0)

    def reset(self):
        self.integral[:] = 0.0

    def update(self, dt: float, est: StateEstimate, ref: Reference):
        roll, pitch, yaw = rotmat_to_euler(est.rotation)
        Rz = rot_z(yaw)
        e_p_world = est.position - ref.position
        self.integral = np.clip(self.integral + e_p_world * dt, -self.integral_limit, self.integral_limit)

        # Work in a frame that turns with the vehicle's heading so the
        # roll/pitch-to-x/y coupling matches the linear model.
        e_p = Rz.T @ e_p_world
        e_v = Rz.T @ (est.velocity - ref.velocity)
        e_i = Rz.T @ self.integral
        a_ref = Rz.T @ ref.acceleration
        pitch_ref = np.clip(a_ref[0] / GRAVITY, -self.max_tilt, self.max_tilt)
        roll_ref = np.clip(-a_ref[1] / GRAVITY, -self.max_tilt, self.max_tilt)
        e_att = np.array([roll - roll_ref, pitch - pitch_ref, wrap_angle(yaw - ref.yaw)])
        e_w = est.omega - np.array([0.0, 0.0, ref.yaw_rate])

        x = np.concatenate([e_p, e_v, e_att, e_w, e_i])
        u = -self.K @ x
        tilt_comp = max(np.cos(roll) * np.cos(pitch), 0.5)
        thrust = self.m * (GRAVITY + ref.acceleration[2]) / tilt_comp + u[0]
        w = est.omega
        torque = u[1:] + np.cross(w, self.J @ w)
        return float(thrust), torque


def make_controller(kind: str, params: QuadParams | None = None):
    kind = kind.lower()
    if kind in ("pid", "cascaded", "geometric"):
        return CascadedController(params)
    if kind == "lqr":
        return LQRController(params)
    raise ValueError(f"unknown controller '{kind}'")
