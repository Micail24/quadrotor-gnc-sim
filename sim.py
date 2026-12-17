"""Closed-loop simulation: physics -> sensors -> Kalman filter -> controller -> motors.

Timing:
  * physics (RK4)           500 Hz
  * IMU, filter, controller 250 Hz
  * magnetometer 50 Hz, barometer 25 Hz, GPS 10 Hz
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .control import Mixer, StateEstimate, make_controller
from .dynamics import Quadrotor
from .estimator import ErrorStateEKF
from .params import QuadParams
from .rotations import quat_to_euler
from .sensors import GPS, IMU, Barometer, IMUSpec, Magnetometer
from .trajectory import WaypointTrajectory
from .wind import WindModel


@dataclass
class SimConfig:
    controller: str = "pid"            # "pid" or "lqr"
    use_estimator: bool = True         # False = controller sees the true state
    physics_dt: float = 0.002
    control_divider: int = 2           # control rate = 1 / (physics_dt * divider)
    extra_time: float = 0.0            # run this long after the trajectory ends
    mass_scale: float = 1.0            # true mass / nominal mass
    gps_outage: tuple | None = None    # (t_start, t_end): no GPS fixes in this window
    seed: int = 0
    imu_spec: IMUSpec = field(default_factory=IMUSpec)


@dataclass
class SimLog:
    t: np.ndarray
    pos: np.ndarray
    vel: np.ndarray
    euler: np.ndarray
    quat: np.ndarray
    omega: np.ndarray
    ref_pos: np.ndarray
    ref_vel: np.ndarray
    ref_yaw: np.ndarray
    est_pos: np.ndarray
    est_vel: np.ndarray
    est_euler: np.ndarray
    est_sigma: np.ndarray
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    est_accel_bias: np.ndarray
    est_gyro_bias: np.ndarray
    rotor_speed: np.ndarray
    rotor_cmd: np.ndarray
    wind: np.ndarray
    gps_t: np.ndarray
    gps_pos: np.ndarray
    saturated: np.ndarray
    nis: dict
    controller_name: str
    used_estimator: bool

    # ---- summary numbers
    def tracking_error(self) -> np.ndarray:
        return np.linalg.norm(self.pos - self.ref_pos, axis=1)

    def estimation_error(self) -> np.ndarray:
        return np.linalg.norm(self.est_pos - self.pos, axis=1)

    def metrics(self) -> dict:
        err = self.tracking_error()
        airborne = self.pos[:, 2] > 0.3
        out = {
            "controller": self.controller_name,
            "used_estimator": self.used_estimator,
            "tracking_rms_m": float(np.sqrt(np.mean(err[airborne] ** 2))) if airborne.any() else 0.0,
            "tracking_max_m": float(err[airborne].max()) if airborne.any() else 0.0,
            "motor_saturation_pct": float(100.0 * self.saturated.mean()),
            "final_position_error_m": float(err[-1]),
        }
        if self.used_estimator and len(self.gps_t):
            est_err = self.estimation_error()
            idx = np.searchsorted(self.t, self.gps_t)
            idx = np.clip(idx, 0, len(self.t) - 1)
            gps_err = np.linalg.norm(self.gps_pos - self.pos[idx], axis=1)
            out["ekf_pos_rms_m"] = float(np.sqrt(np.mean(est_err ** 2)))
            out["gps_pos_rms_m"] = float(np.sqrt(np.mean(gps_err ** 2)))
            yaw_err = np.degrees(np.abs((self.est_euler[:, 2] - self.euler[:, 2] + np.pi)
                                        % (2 * np.pi) - np.pi))
            out["ekf_yaw_rms_deg"] = float(np.sqrt(np.mean(yaw_err ** 2)))
            # Fraction of time each position error component sits inside +/-3 sigma.
            comp_err = np.abs(self.est_pos - self.pos)
            out["ekf_within_3sigma_pct"] = float(100.0 * np.mean(comp_err <= 3.0 * self.est_sigma[:, 0:3]))
        return out


def run_simulation(trajectory: WaypointTrajectory, config: SimConfig | None = None,
                   wind: WindModel | None = None, params: QuadParams | None = None) -> SimLog:
    cfg = config if config is not None else SimConfig()
    params = params if params is not None else QuadParams()
    root = np.random.default_rng(cfg.seed)
    seeds = root.integers(0, 2 ** 31, size=6)

    quad = Quadrotor(params, mass_scale=cfg.mass_scale)
    start = trajectory.sample(0.0)
    # Start spun up at hover speed if the mission begins in the air.
    spin = params.hover_rotor_speed * np.sqrt(cfg.mass_scale) if start.position[2] > 0 else 0.0
    quad.reset(position=start.position, rotor_speed=spin)

    controller = make_controller(cfg.controller, params)
    mixer = Mixer(params)
    wind = wind if wind is not None else WindModel(rng=np.random.default_rng(seeds[0]))

    imu = IMU(cfg.imu_spec, rng=np.random.default_rng(seeds[1]))
    gps = GPS(rng=np.random.default_rng(seeds[2]))
    baro = Barometer(rng=np.random.default_rng(seeds[3]))
    mag = Magnetometer(rng=np.random.default_rng(seeds[4]))
    ekf = ErrorStateEKF(cfg.imu_spec, position=start.position)

    dt = cfg.physics_dt
    dt_c = dt * cfg.control_divider
    rate_c = 1.0 / dt_c
    gps_every = int(round(rate_c / gps.rate_hz))
    baro_every = int(round(rate_c / baro.rate_hz))
    mag_every = int(round(rate_c / mag.rate_hz))

    t_end = trajectory.duration + cfg.extra_time
    n_steps = int(round(t_end / dt))

    rotor_cmd = np.zeros(4)
    wind_vec = np.zeros(3)
    rows = []
    gps_t, gps_pos = [], []
    tick = 0

    for k in range(n_steps):
        t = k * dt
        wind_vec = wind.step(t, dt)

        if k % cfg.control_divider == 0:
            R_true = quad.rotation
            accel_true = quad.acceleration(wind_vec, rotor_cmd) + quad.pop_contact_dv() / dt_c
            am, wm = imu.measure(R_true, accel_true, quad.omega, dt_c)
            ekf.predict(am, wm, dt_c)
            gps_ok = cfg.gps_outage is None or not (cfg.gps_outage[0] <= t < cfg.gps_outage[1])
            if tick % gps_every == 0 and tick > 0 and gps_ok:
                gp, gv = gps.measure(quad.position, quad.velocity)
                ekf.update_gps(gp, gv, gps.pos_sigma, gps.vel_sigma)
                gps_t.append(t)
                gps_pos.append(gp)
            if tick % baro_every == 0 and tick > 0:
                ekf.update_baro(baro.measure(quad.position[2]), baro.sigma)
            if tick % mag_every == 0 and tick > 0:
                ekf.update_mag(mag.measure(R_true), mag.field_world, mag.sigma)

            if cfg.use_estimator:
                est = StateEstimate(ekf.p.copy(), ekf.v.copy(), ekf.rotation, ekf.omega)
            else:
                est = StateEstimate(quad.position.copy(), quad.velocity.copy(), R_true,
                                    quad.omega.copy())

            ref = trajectory.sample(t)
            # Landed logic: on the pad before take-off / after touchdown,
            # keep the motors off instead of fighting the ground.
            landed = (ref.position[2] <= 0.05 and abs(ref.velocity[2]) < 0.05
                      and est.position[2] < 0.25)
            if landed:
                controller.reset()
                mixer.saturated = False
                rotor_cmd = np.zeros(4)
            else:
                thrust, torque = controller.update(dt_c, est, ref)
                rotor_cmd = mixer(thrust, torque)

            rows.append(np.concatenate([
                [t], quad.position, quad.velocity, quat_to_euler(quad.quat), quad.quat, quad.omega,
                ref.position, ref.velocity, [ref.yaw],
                ekf.p, ekf.v, quat_to_euler(ekf.q), ekf.sigma,
                imu.accel_bias, imu.gyro_bias, ekf.ba, ekf.bg,
                quad.rotor_speed, rotor_cmd, wind_vec, [float(mixer.saturated)],
            ]))
            tick += 1

        quad.step(dt, rotor_cmd, wind_vec)

    D = np.array(rows)
    cols = iter(np.split(D, np.cumsum([1, 3, 3, 3, 4, 3, 3, 3, 1, 3, 3, 3, 15,
                                       3, 3, 3, 3, 4, 4, 3]), axis=1))
    nxt = lambda: next(cols)  # noqa: E731
    return SimLog(
        t=nxt()[:, 0], pos=nxt(), vel=nxt(), euler=nxt(), quat=nxt(), omega=nxt(),
        ref_pos=nxt(), ref_vel=nxt(), ref_yaw=nxt()[:, 0],
        est_pos=nxt(), est_vel=nxt(), est_euler=nxt(), est_sigma=nxt(),
        accel_bias=nxt(), gyro_bias=nxt(), est_accel_bias=nxt(), est_gyro_bias=nxt(),
        rotor_speed=nxt(), rotor_cmd=nxt(), wind=nxt(), saturated=nxt()[:, 0].astype(bool),
        gps_t=np.array(gps_t), gps_pos=np.array(gps_pos).reshape(-1, 3),
        nis={k: np.array(v) for k, v in ekf.nis.items()},
        controller_name=controller.name, used_estimator=cfg.use_estimator,
    )
