import numpy as np

from quadsim.rotations import (quat_from_euler, quat_from_rotvec, quat_to_euler, quat_to_rotmat,
                               rotmat_from_rotvec, skew, vee, wrap_angle)


def test_rotation_matrix_is_proper():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        R = quat_to_rotmat(q)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0)


def test_euler_round_trip():
    for rpy in [(0.1, -0.2, 0.3), (-0.5, 0.4, 2.5), (0.0, 0.0, -3.0)]:
        assert np.allclose(quat_to_euler(quat_from_euler(*rpy)), rpy, atol=1e-12)


def test_exp_maps_agree():
    theta = np.array([0.3, -0.7, 0.2])
    assert np.allclose(quat_to_rotmat(quat_from_rotvec(theta)), rotmat_from_rotvec(theta))


def test_skew_and_vee():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([-2.0, 0.5, 4.0])
    assert np.allclose(skew(a) @ b, np.cross(a, b))
    assert np.allclose(vee(skew(a)), a)


def test_wrap_angle():
    assert np.isclose(wrap_angle(3 * np.pi / 2), -np.pi / 2)
    assert np.isclose(wrap_angle(-3 * np.pi / 2), np.pi / 2)
