import numpy as np
import pytest

from quadsim.control import CascadedController, LQRController
from quadsim.sim import SimConfig, run_simulation
from quadsim.trajectory import Waypoint, WaypointTrajectory, hover_mission
from quadsim.wind import WindModel


def test_pid_gains_place_the_intended_poles():
    c = CascadedController()
    xy = np.sort(np.roots([1, c.kd[0], c.kp[0], c.ki[0]]).real)
    z = np.sort(np.roots([1, c.kd[2], c.kp[2], c.ki[2]]).real)
    assert np.allclose(xy, [-2, -2, -0.5], atol=1e-3)
    assert np.allclose(z, [-2.5, -2.5, -0.5], atol=1e-3)


def test_lqr_is_stable():
    assert np.all(LQRController().closed_loop_poles.real < 0)


@pytest.mark.parametrize("controller", ["pid", "lqr"])
def test_step_to_new_position(controller):
    traj = WaypointTrajectory([Waypoint((0, 0, 5), hold=0.5), Waypoint((3, -2, 6), 45, hold=5.0)])
    log = run_simulation(traj, SimConfig(controller=controller, use_estimator=False))
    assert np.linalg.norm(log.pos[-1] - [3, -2, 6]) < 0.03
    assert np.isclose(np.degrees(log.euler[-1, 2]), 45, atol=1.0)


@pytest.mark.parametrize("controller", ["pid", "lqr"])
def test_integral_action_removes_steady_wind_offset(controller):
    wind = WindModel(mean=(5.0, -3.0, 0.0))
    log = run_simulation(hover_mission(duration=15.0), SimConfig(controller=controller,
                                                                   use_estimator=False), wind=wind)
    assert np.linalg.norm(log.pos[-1] - [0, 0, 5]) < 0.03


@pytest.mark.parametrize("controller", ["pid", "lqr"])
def test_handles_wrong_mass(controller):
    cfg = SimConfig(controller=controller, use_estimator=False, mass_scale=1.15)
    log = run_simulation(hover_mission(duration=10.0), cfg)
    assert np.linalg.norm(log.pos[-1] - [0, 0, 5]) < 0.03
