"""Error-state extended Kalman filter (ES-EKF) for GPS-aided inertial navigation.

The filter keeps two things:
  * a "nominal" state - its best guess - integrated forward with the IMU:
        position p, velocity v, attitude q, accelerometer bias b_a, gyro bias b_g
  * a 15x15 covariance P describing how unsure it is about the small error
    between that guess and the truth:
        [dp(3), dv(3), dtheta(3), db_a(3), db_g(3)]

Predict (every IMU sample): push the nominal state through the motion model
and grow P. Update (whenever GPS / barometer / compass data arrives): compare
the measurement with what the nominal state predicts, use the Kalman gain to
compute the most likely error, fold it into the nominal state, and shrink P.

Attitude errors are small rotation vectors in the body frame, so the filter
never runs into the problems of Euler angles or 4-number quaternion
covariances. Equations follow J. Sola, "Quaternion kinematics for the
error-state Kalman filter" (2017), with a local (body-frame) angular error.
"""
from __future__ import annotations

import numpy as np

from .params import GRAVITY
from .rotations import (quat_from_rotvec, quat_multiply, quat_normalize, quat_to_rotmat,
                        rotmat_from_rotvec, skew)
from .sensors import IMUSpec

G_VEC = np.array([0.0, 0.0, -GRAVITY])
I3 = np.eye(3)


class ErrorStateEKF:
    P_IDX, V_IDX, TH_IDX, BA_IDX, BG_IDX = (slice(0, 3), slice(3, 6), slice(6, 9),
                                            slice(9, 12), slice(12, 15))

    def __init__(self, imu_spec: IMUSpec | None = None, position=(0, 0, 0), velocity=(0, 0, 0),
                 quat=(1, 0, 0, 0), init_sigma=None):
        self.imu = imu_spec if imu_spec is not None else IMUSpec()
        self.p = np.array(position, dtype=float)
        self.v = np.array(velocity, dtype=float)
        self.q = np.array(quat, dtype=float)
        self.ba = np.zeros(3)
        self.bg = np.zeros(3)
        if init_sigma is None:
            s = self.imu
            init_sigma = np.concatenate([
                [1.0, 1.0, 1.0],                       # position, m
                [0.1, 0.1, 0.1],                       # velocity, m/s
                [0.05, 0.05, 0.3],                     # roll, pitch, yaw, rad
                np.full(3, 2.0 * s.accel_bias_sigma),  # accel bias
                np.full(3, 2.0 * s.gyro_bias_sigma),   # gyro bias
            ])
        self.P = np.diag(np.asarray(init_sigma, dtype=float) ** 2)
        self.last_gyro = np.zeros(3)
        self.nis = {"gps": [], "baro": [], "mag": []}  # normalized innovation squared

    # ------------------------------------------------------------ accessors
    @property
    def rotation(self) -> np.ndarray:
        return quat_to_rotmat(self.q)

    @property
    def omega(self) -> np.ndarray:
        """Bias-corrected body rates from the latest gyro sample."""
        return self.last_gyro - self.bg

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P))

    # -------------------------------------------------------------- predict
    def predict(self, accel: np.ndarray, gyro: np.ndarray, dt: float) -> None:
        self.last_gyro = gyro
        R = quat_to_rotmat(self.q)
        a_b = accel - self.ba
        w_b = gyro - self.bg
        a_w = R @ a_b + G_VEC

        # Nominal state
        self.p = self.p + self.v * dt + 0.5 * a_w * dt * dt
        self.v = self.v + a_w * dt
        self.q = quat_normalize(quat_multiply(self.q, quat_from_rotvec(w_b * dt)))

        # Error-state transition matrix
        F = np.eye(15)
        F[0:3, 3:6] = I3 * dt
        F[3:6, 6:9] = -R @ skew(a_b) * dt
        F[3:6, 9:12] = -R * dt
        F[6:9, 6:9] = rotmat_from_rotvec(w_b * dt).T
        F[6:9, 12:15] = -I3 * dt

        s = self.imu
        Q = np.zeros(15)
        Q[3:6] = (s.accel_noise * dt) ** 2
        Q[6:9] = (s.gyro_noise * dt) ** 2
        Q[9:12] = s.accel_bias_walk ** 2 * dt
        Q[12:15] = s.gyro_bias_walk ** 2 * dt

        self.P = F @ self.P @ F.T
        self.P[np.diag_indices(15)] += Q

    # --------------------------------------------------------------- update
    def _update(self, H: np.ndarray, residual: np.ndarray, Rm: np.ndarray) -> float:
        PHt = self.P @ H.T
        S = H @ PHt + Rm
        K = np.linalg.solve(S, PHt.T).T
        dx = K @ residual
        IKH = np.eye(15) - K @ H
        # Joseph form keeps P symmetric and positive definite.
        self.P = IKH @ self.P @ IKH.T + K @ Rm @ K.T
        self._inject(dx)
        return float(residual @ np.linalg.solve(S, residual))

    def _inject(self, dx: np.ndarray) -> None:
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.q = quat_normalize(quat_multiply(self.q, quat_from_rotvec(dx[6:9])))
        self.ba = self.ba + dx[9:12]
        self.bg = self.bg + dx[12:15]
        # Covariance reset after moving the attitude reference point.
        G = np.eye(15)
        G[6:9, 6:9] = I3 - skew(0.5 * dx[6:9])
        self.P = G @ self.P @ G.T

    def update_gps(self, pos: np.ndarray, vel: np.ndarray, pos_sigma, vel_sigma) -> None:
        H = np.zeros((6, 15))
        H[0:3, 0:3] = I3
        H[3:6, 3:6] = I3
        residual = np.concatenate([pos - self.p, vel - self.v])
        Rm = np.diag(np.concatenate([np.asarray(pos_sigma) ** 2, np.asarray(vel_sigma) ** 2]))
        self.nis["gps"].append(self._update(H, residual, Rm))

    def update_baro(self, altitude: float, sigma: float) -> None:
        H = np.zeros((1, 15))
        H[0, 2] = 1.0
        residual = np.array([altitude - self.p[2]])
        self.nis["baro"].append(self._update(H, residual, np.array([[sigma ** 2]])))

    def update_mag(self, field_body: np.ndarray, field_world: np.ndarray, sigma: float) -> None:
        predicted = quat_to_rotmat(self.q).T @ field_world
        H = np.zeros((3, 15))
        H[:, 6:9] = skew(predicted)
        residual = field_body - predicted
        self.nis["mag"].append(self._update(H, residual, np.eye(3) * sigma ** 2))
