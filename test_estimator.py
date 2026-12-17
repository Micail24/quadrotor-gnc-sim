import numpy as np
import pytest

from quadsim.estimator import ErrorStateEKF
from quadsim.experiments import OUTAGE, outage_metrics, run_mission
from quadsim.sensors import GPS, IMU, Barometer, Magnetometer


@pytest.fixture(scope="module")
def mission_log():
    return run_mission("pid", use_estimator=True)


def test_stationary_filter_stays_put_and_healthy():
    rng = np.random.default_rng(5)
    imu, gps, baro, mag = IMU(rng=rng), GPS(rng=rng), Barometer(rng=rng), Magnetometer(rng=rng)
    ekf = ErrorStateEKF(imu.spec)
    R, a, w = np.eye(3), np.zeros(3), np.zeros(3)
    dt = 0.004
    for k in range(5000):  # 20 s sitting still
        ekf.predict(*imu.measure(R, a, w, dt), dt)
        if k % 25 == 0:
            ekf.update_gps(*gps.measure(np.zeros(3), np.zeros(3)), gps.pos_sigma, gps.vel_sigma)
        if k % 10 == 0:
            ekf.update_baro(baro.measure(0.0), baro.sigma)
        if k % 5 == 0:
            ekf.update_mag(mag.measure(R), mag.field_world, mag.sigma)
    assert np.linalg.norm(ekf.p) < 0.5
    assert np.linalg.norm(ekf.v) < 0.1
    assert np.allclose(ekf.P, ekf.P.T)
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0)


def test_filter_beats_raw_gps(mission_log):
    m = mission_log.metrics()
    assert m["ekf_pos_rms_m"] < m["gps_pos_rms_m"] / 4


def test_filter_is_consistent(mission_log):
    # A well-tuned filter's errors should sit inside its own 3-sigma bound
    # almost all the time (99.7% for a perfect Gaussian).
    assert mission_log.metrics()["ekf_within_3sigma_pct"] > 97.0


def test_filter_innovations_have_the_right_size(mission_log):
    # Normalized innovation squared averages to the measurement dimension
    # when the filter's noise model matches reality.
    assert 4.0 < mission_log.nis["gps"].mean() < 8.0      # 6-dim GPS update
    assert 0.6 < mission_log.nis["baro"].mean() < 1.4     # 1-dim baro update


def test_gyro_bias_is_learned(mission_log):
    err = np.abs(mission_log.est_gyro_bias[-1] - mission_log.gyro_bias[-1])
    assert np.all(err < np.radians(0.15))   # within 0.15 deg/s


def test_tracking_with_filter_in_the_loop(mission_log):
    m = mission_log.metrics()
    assert m["tracking_rms_m"] < 0.3
    assert m["tracking_max_m"] < 0.8


def test_gps_outage_error_grows_but_is_bounded():
    m = outage_metrics(run_mission("pid", gps_outage=OUTAGE))
    assert m["error_within_3sigma_during_pct"] > 97.0
    assert m["max_horizontal_error_during_m"] < 3.0
    assert m["horizontal_error_2s_after_m"] < 0.4
