import numpy as np

from quadsim.trajectory import Waypoint, WaypointTrajectory, default_mission


def test_passes_through_waypoints_at_rest():
    traj = default_mission()
    for t0, T, p0, p1, *_ in traj.pieces:
        start, end = traj.sample(t0 + 1e-9), traj.sample(t0 + T - 1e-9)
        assert np.allclose(start.position, p0, atol=1e-6)
        assert np.allclose(end.position, p1, atol=1e-6)
        assert np.linalg.norm(start.velocity) < 1e-6
        assert np.linalg.norm(end.velocity) < 1e-6


def test_speed_limit_respected():
    traj = WaypointTrajectory([Waypoint((0, 0, 0)), Waypoint((20, 0, 0))], max_speed=3.0)
    speeds = [np.linalg.norm(traj.sample(t).velocity) for t in np.linspace(0, traj.duration, 2000)]
    assert max(speeds) <= 3.0 + 1e-6
    assert max(speeds) > 2.9  # and it actually uses the allowed speed


def test_velocity_is_derivative_of_position():
    traj = default_mission()
    h = 1e-5
    for t in np.linspace(0.5, traj.duration - 0.5, 40):
        numeric = (traj.sample(t + h).position - traj.sample(t - h).position) / (2 * h)
        assert np.allclose(numeric, traj.sample(t).velocity, atol=1e-4)
