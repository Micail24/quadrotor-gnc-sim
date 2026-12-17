"""Rotation helpers.

Conventions used everywhere in this project:
  * World frame is ENU-style with z pointing UP (gravity = [0, 0, -g]).
  * Body frame is FLU: x forward, y left, z up (thrust points along +z_body).
  * Quaternions are Hamilton, scalar-first [w, x, y, z], and rotate vectors
    from the body frame into the world frame: v_world = R(q) @ v_body.
  * Euler angles are ZYX (yaw, then pitch, then roll).
"""
from __future__ import annotations

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """Matrix [v]x such that [v]x @ u == np.cross(v, u)."""
    return np.array([[0.0, -v[2], v[1]],
                     [v[2], 0.0, -v[0]],
                     [-v[1], v[0], 0.0]])


def vee(M: np.ndarray) -> np.ndarray:
    """Inverse of skew(): pulls the vector back out of a skew-symmetric matrix."""
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


def quat_multiply(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Hamilton product q ⊗ r."""
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array([
        w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
        w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
        w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
        w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
    ])


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    # Keep w >= 0 so the same rotation always has the same quaternion.
    return q if q[0] >= 0.0 else -q


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Body-to-world rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_from_rotvec(theta: np.ndarray) -> np.ndarray:
    """Exponential map: rotation vector (axis * angle, radians) -> quaternion."""
    angle = float(np.linalg.norm(theta))
    if angle < 1e-10:
        q = np.array([1.0, 0.5 * theta[0], 0.5 * theta[1], 0.5 * theta[2]])
        return q / np.linalg.norm(q)
    s = np.sin(0.5 * angle) / angle
    return np.array([np.cos(0.5 * angle), theta[0] * s, theta[1] * s, theta[2] * s])


def rotmat_from_rotvec(theta: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: rotation vector -> rotation matrix."""
    angle = float(np.linalg.norm(theta))
    K = skew(theta)
    if angle < 1e-8:
        return np.eye(3) + K
    return (np.eye(3) + (np.sin(angle) / angle) * K
            + ((1.0 - np.cos(angle)) / angle ** 2) * (K @ K))


def quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def rotmat_to_euler(R: np.ndarray) -> np.ndarray:
    """Returns [roll, pitch, yaw] (ZYX) from a body-to-world rotation matrix."""
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def quat_to_euler(q: np.ndarray) -> np.ndarray:
    return rotmat_to_euler(quat_to_rotmat(q))


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap_angle(a):
    """Wrap an angle (or array of angles) to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi
