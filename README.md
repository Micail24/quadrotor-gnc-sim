# Quadrotor GNC Simulator

A from-scratch guidance, navigation and control (GNC) stack for a quadrotor
drone, in Python. It models a 1.5 kg quadrotor in 6 degrees of freedom and
gives it simulated noisy sensors. It then flies the drone through wind and
gusts using a 15-state error-state Kalman filter and two controllers: a
cascaded PID with geometric attitude control, and LQR.

![Flight animation](results/flight_preview.gif)

*Full video: [`results/flight.mp4`](results/flight.mp4)*

## What's inside

- **6-DOF rigid-body dynamics.** Quaternion attitude, motor spin-up lag,
  thrust/torque allocation for an X-frame, quadratic air drag and RK4
  integration at 500 Hz.
- **Wind.** Steady wind, Gauss-Markov turbulence and 1-cosine discrete gusts.
- **Sensors with realistic flaws.** IMU (noise plus slowly drifting biases),
  10 Hz GPS, barometer and magnetometer.
- **Error-state EKF (15 states).** Estimates position, velocity, attitude,
  and the accelerometer and gyro biases. It fuses the IMU with GPS, barometer
  and compass, runs closed-loop (the controller only sees the filter's
  estimate) and is checked for statistical consistency.
- **Two controllers, compared fairly:**
  - Cascaded PID position control with a geometric attitude controller on
    SO(3) (Lee et al., 2010). Gains are set by pole placement.
  - LQR with integral action, designed on the linearized hover model. Weights
    are set by Bryson's rule and the gains come from the continuous algebraic
    Riccati equation.
- **Mixer with saturation handling.** When the motors max out, the mixer
  gives up yaw first to protect roll and pitch.
- **Minimum-jerk waypoint trajectories** with speed and yaw-rate limits.
- **Experiments.** A waypoint mission, a gust sweep, a GPS outage and a
  100-flight Monte Carlo study.
- **30 unit tests.** They check the physics against hand calculations,
  controller stability and the filter's consistency.

## Results

All numbers come from `python scripts/run_all.py` and are in
[`results/summary.json`](results/summary.json).

| Test | PID + geometric | LQR + integral |
|---|---|---|
| Tracking error, perfect state knowledge (RMS, mission in 3 m/s wind) | 7.8 cm | 7.1 cm |
| Tracking error, Kalman filter in the loop (median RMS, 50 randomized flights) | 16.2 cm | 15.7 cm |
| Worst tracking error in any randomized flight | 57 cm | 64 cm |
| Peak drift, 8 m/s gust | 26 cm | 27 cm |
| Time to get back within 10 cm, 8 m/s gust | 2.0 s | 3.1 s |
| Peak drift, 14 m/s gust | 85 cm | 69 cm |

| Navigation | Result |
|---|---|
| Position error, raw GPS vs Kalman filter (median RMS, 50 flights) | 1.56 m → **0.16 m** (~10x better) |
| Filter error inside its own ±3σ bound (mission) | 100% of samples |
| 8 s GPS outage: worst horizontal error | 1.8 m (still inside the filter's 3σ bound) |
| 8 s GPS outage: error 2 s after GPS returns | 0.12 m |

**Monte Carlo setup:** 50 flights per controller. Each flight draws random
values for wind speed (0–6 m/s, any direction), turbulence (0.3–1.5 m/s) and
the true mass (±15% from the mass the controllers assume). Each flight also
gets its own random sensor biases and noise. Both controllers see the same 50
cases.

### What the results show

1. **Navigation is the bottleneck, not control.** With perfect knowledge of
   its state, the drone tracks the path within ~8 cm RMS. With the realistic
   filter in the loop it's ~16 cm, which is about the filter's own error.
2. **PID and LQR perform the same in normal flight once tuned to similar
   bandwidth.** They separate only in strong gusts. At 14 m/s, the PID hits its
   35° tilt safety limit, while the LQR (which has no equivalent cap on its
   feedback) tilts to ~46° and drifts 19% less. This is a trade-off between
   safety margin and disturbance rejection, not a clear winner.
3. **Integral action has a cost.** It removes steady wind offsets and copes
   with a wrong mass estimate, but after a gust it overshoots slightly and
   creeps back over a few seconds as the integrator unwinds (see the gust plot).
4. **Observability shows up in the data.** On the pad, an accelerometer bias
   and a small tilt produce identical readings, so the filter can't separate
   them. Once the drone maneuvers and turns, the bias estimates converge (see
   the bias plot).

### Plots

| | |
|---|---|
| ![Mission](results/mission_3d.png) | ![Tracking](results/mission_tracking.png) |
| ![EKF errors](results/ekf_errors.png) | ![Biases](results/bias_estimation.png) |
| ![Gusts](results/gust_response.png) | ![GPS outage](results/gps_outage.png) |

![Monte Carlo](results/monte_carlo.png)

## How it works

```mermaid
flowchart LR
    T[Waypoint trajectory] --> C[Controller<br/>PID+geometric or LQR]
    C --> M[Mixer]
    M --> D[Motors + 6-DOF physics]
    W[Wind + gusts] --> D
    D --> S[IMU / GPS / baro / compass<br/>noise + bias]
    S --> K[Error-state EKF]
    K --> C
```

| Loop | Rate |
|---|---|
| Physics (RK4) | 500 Hz |
| IMU, Kalman filter prediction, controller | 250 Hz |
| Magnetometer / barometer / GPS updates | 50 / 25 / 10 Hz |

For a plain-English walkthrough of every block, with the reasoning behind
each design choice, see [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md).

### Key equations

Translational and rotational dynamics (world z up, body z along thrust):

```
m v' = R [0, 0, ΣTᵢ]ᵀ − c_d |v − v_wind| (v − v_wind) + m g
J ω' = τ − ω × Jω,          q' = ½ q ⊗ [0, ω]
```

Geometric attitude error (Lee et al.): `e_R = ½ vee(R_dᵀR − RᵀR_d)`,
`τ = −K_R e_R − K_ω e_ω + ω × Jω`.

Error-state EKF (Solà, 2017): nominal state integrated with the IMU. The
15-dim error state `[δp, δv, δθ, δb_a, δb_g]` is propagated by
`P ← F P Fᵀ + Q`, then corrected with a Joseph-form update and a reset after
each injection.

## Run it

```bash
pip install -r requirements.txt
python -m pytest              # 30 tests, ~25 s
python scripts/run_all.py     # all experiments, plots and the video (~6 min on 2 cores)
python scripts/run_all.py --quick   # 10 Monte Carlo runs, no video
```

Use it from Python:

```python
from quadsim import SimConfig, run_simulation, default_mission, WindModel

log = run_simulation(default_mission(),
                     SimConfig(controller="lqr", use_estimator=True),
                     wind=WindModel(mean=(4, 0, 0), turbulence_sigma=1.0))
print(log.metrics())
```

## Project structure

```
quadsim/
  dynamics.py     6-DOF rigid body, motors, ground contact
  params.py       vehicle parameters, allocation matrix
  control.py      cascaded PID + geometric controller, LQR, mixer
  estimator.py    15-state error-state EKF
  sensors.py      IMU, GPS, barometer, magnetometer models
  trajectory.py   minimum-jerk waypoint trajectories
  wind.py         turbulence and gust models
  sim.py          closed-loop simulation and logging
  experiments.py  the scenarios behind every result above
  plotting.py, animate.py
scripts/run_all.py
tests/            physics, control, estimator and trajectory tests
docs/HOW_IT_WORKS.md
```

## Limitations

- GPS noise is white (independent each fix). Real GPS errors are
  time-correlated, which makes filtering harder.
- No sensor latency, IMU vibration, magnetic interference or motor failures.
- Simple aerodynamics: one lumped drag coefficient, no ground effect, rotor
  drag or blade flapping.
- The ground is a rigid floor, and landing uses a simple rule-based detector.
- Simulation only. Not validated against flight hardware.

## References

- T. Lee, M. Leok, N. H. McClamroch, "Geometric Tracking Control of a
  Quadrotor UAV on SE(3)," IEEE CDC, 2010.
- J. Solà, "Quaternion kinematics for the error-state Kalman filter,"
  arXiv:1711.02508, 2017.
- R. Mahony, V. Kumar, P. Corke, "Multirotor Aerial Vehicles: Modeling,
  Estimation, and Control of Quadrotor," IEEE Robotics & Automation
  Magazine, 2012.
- A. E. Bryson, Y.-C. Ho, *Applied Optimal Control*, 1975 (weight selection
  rule).
