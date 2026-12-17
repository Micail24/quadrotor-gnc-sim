import numpy as np

from quadsim.control import Mixer
from quadsim.dynamics import Quadrotor
from quadsim.params import GRAVITY, QuadParams, allocation_matrix
from quadsim.rotations import quat_from_euler, quat_to_rotmat

NO_WIND = np.zeros(3)


def test_hover_is_an_equilibrium():
    p = QuadParams()
    quad = Quadrotor(p)
    w = p.hover_rotor_speed
    quad.reset(position=(0, 0, 5), rotor_speed=w)
    for _ in range(500):  # 1 s
        quad.step(0.002, np.full(4, w), NO_WIND)
    assert np.linalg.norm(quad.position - [0, 0, 5]) < 1e-6
    assert np.linalg.norm(quad.omega) < 1e-9


def test_free_fall_matches_physics():
    quad = Quadrotor()
    quad.reset(position=(0, 0, 100))
    for _ in range(500):  # 1 s with the motors off
        quad.step(0.002, np.zeros(4), NO_WIND)
    # With drag the drop is a little less than g/2 = 4.905 m, never more.
    drop = 100 - quad.position[2]
    assert 4.6 < drop <= 4.905 + 1e-6


def test_drag_gives_terminal_velocity():
    p = QuadParams()
    quad = Quadrotor(p)
    quad.reset(position=(0, 0, 5000))
    for _ in range(30000):  # 60 s of falling
        quad.step(0.002, np.zeros(4), NO_WIND)
    expected = np.sqrt(p.mass * GRAVITY / p.drag_coeff)  # m g = c v^2
    assert np.isclose(-quad.velocity[2], expected, rtol=1e-3)


def test_torque_free_spin_conserves_angular_momentum():
    quad = Quadrotor()
    quad.reset(position=(0, 0, 1000), quat=quat_from_euler(0.2, -0.1, 0.5))
    quad.state[10:13] = [3.0, -1.0, 2.0]

    def world_momentum():
        return quat_to_rotmat(quad.quat) @ (quad.J @ quad.omega)

    L0 = world_momentum()
    for _ in range(1000):
        quad.step(0.001, np.zeros(4), NO_WIND)
    assert np.allclose(world_momentum(), L0, rtol=1e-5, atol=1e-7)
    assert np.isclose(np.linalg.norm(quad.quat), 1.0)


def test_allocation_signs():
    A = allocation_matrix(QuadParams())
    # Speeding up the two left motors (0 = front-left, 3 = rear-left) rolls right-side down:
    # positive torque about +x (forward).
    assert A[1] @ np.array([1, 0, 0, 1]) > 0
    # Speeding up the two front motors pitches nose-up, i.e. negative torque about +y (left).
    assert A[2] @ np.array([1, 1, 0, 0]) < 0
    # Equal thrust everywhere gives no torque at all.
    assert np.allclose(A[1:] @ np.ones(4), 0)


def test_mixer_round_trip():
    p = QuadParams()
    mixer = Mixer(p)
    A = allocation_matrix(p)
    T, tau = 16.0, np.array([0.1, -0.05, 0.01])
    f = mixer.motor_thrusts(T, tau)
    assert not mixer.saturated
    assert np.allclose(A @ f, [T, *tau])


def test_mixer_protects_roll_and_pitch_when_saturated():
    p = QuadParams()
    mixer = Mixer(p)
    A = allocation_matrix(p)
    tau = np.array([0.4, -0.3, 0.05])
    f = mixer.motor_thrusts(4 * p.thrust_max_per_motor, tau)  # asks for too much thrust
    assert mixer.saturated
    assert f.max() <= p.thrust_max_per_motor + 1e-9
    assert np.allclose((A @ f)[1:3], tau[:2])  # roll/pitch torque kept exactly
