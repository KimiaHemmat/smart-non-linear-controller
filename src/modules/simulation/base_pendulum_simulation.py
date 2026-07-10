"""
Base inverted pendulum simulation.

This file contains the model equations, controller, integration loop, and
basic experiment metrics. Dataclasses and visualization code are kept in
separate files inside the same `simulation` folder.

Angle convention:
- theta = 0 means the pendulum is hanging downward.
- theta = pi means the pendulum is upright.
"""

import numpy as np

from modules.controllers.pid_controller import PIDController, PIDControllerConfig
from modules.simulation.pendulum_dataclasses import (
    DisturbanceConfig,
    PendulumParameters,
    SimulationConfig,
    SimulationMetrics,
    SimulationResult,
)


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
    """
    Wrap an angle to the range [-pi, pi].

    Formula:
        wrapped_angle = atan2(sin(angle), cos(angle))

    This avoids discontinuities when comparing angles near -pi and pi.
    """
    return np.arctan2(np.sin(angle), np.cos(angle))


def clip_torque(torque: float, torque_limit: float) -> float:
    """
    Apply actuator saturation.

    Formula:
        clipped_torque = min(max(torque, -torque_limit), torque_limit)

    This prevents the controller from using unrealistic motor torque.
    """
    return float(np.clip(torque, -torque_limit, torque_limit))


def disturbance_torque(time_value: float, config: DisturbanceConfig) -> float:
    """
    Return the external disturbance torque at a given time.

    Base experiment disturbance:
        d(t) = amplitude, if start_time <= t <= end_time
        d(t) = 0.00 N*m, otherwise

    This small pulse is useful for checking disturbance rejection.
    """
    if not config.enabled:
        return 0.0
    if config.start_time <= time_value <= config.end_time:
        return float(config.amplitude)
    return 0.0


def pendulum_acceleration(
    theta: float,
    omega: float,
    control: float,
    disturbance: float,
    params: PendulumParameters,
) -> float:
    """
    Compute angular acceleration for the nonlinear pendulum.

    Variables:
        theta: pendulum angle in radians.
        omega: angular velocity in rad/s.
        control: motor torque u in N*m.
        disturbance: external torque d in N*m.
        mass: pendulum mass m in kg.
        length: pendulum length l in m.
        damping: damping coefficient b in N*m*s/rad.
        gravity: gravitational acceleration g in m/s^2.

    Equation of motion:
        I * theta_ddot = u + d - b*theta_dot - m*g*l*sin(theta)

    With point-mass inertia:
        I = m*l^2

    Rearranged formula used by the code:
        theta_ddot = (u + d - b*theta_dot - m*g*l*sin(theta)) / (m*l^2)
    """
    inertia = params.mass * params.length**2
    damping_term = params.damping * omega
    gravity_term = params.mass * params.gravity * params.length * np.sin(theta)
    return (control + disturbance - damping_term - gravity_term) / inertia


def rk4_step(
    theta: float,
    omega: float,
    control: float,
    disturbance: float,
    dt: float,
    params: PendulumParameters,
) -> tuple[float, float]:
    """
    Advance the state by one fourth-order Runge-Kutta step.

    State vector:
        x = [theta, omega]

    State derivative:
        dtheta/dt = omega
        domega/dt = theta_ddot

    RK4 is used instead of simple Euler integration because it is still easy to
    understand but gives a more reliable numerical simulation.
    """

    def derivative(state_theta: float, state_omega: float) -> tuple[float, float]:
        # Convert the current state into [theta_dot, omega_dot].
        angular_acceleration = pendulum_acceleration(
            state_theta,
            state_omega,
            control,
            disturbance,
            params,
        )
        return state_omega, angular_acceleration

    # Evaluate the slope at the beginning, two midpoints, and the end.
    k1_theta, k1_omega = derivative(theta, omega)
    k2_theta, k2_omega = derivative(
        theta + 0.5 * dt * k1_theta,
        omega + 0.5 * dt * k1_omega,
    )
    k3_theta, k3_omega = derivative(
        theta + 0.5 * dt * k2_theta,
        omega + 0.5 * dt * k2_omega,
    )
    k4_theta, k4_omega = derivative(
        theta + dt * k3_theta,
        omega + dt * k3_omega,
    )

    # Weighted average of the four slopes gives the next state.
    next_theta = theta + (dt / 6.0) * (
        k1_theta + 2.0 * k2_theta + 2.0 * k3_theta + k4_theta
    )
    next_omega = omega + (dt / 6.0) * (
        k1_omega + 2.0 * k2_omega + 2.0 * k3_omega + k4_omega
    )
    return next_theta, next_omega


def run_simulation(
    params: PendulumParameters | None = None,
    config: SimulationConfig | None = None,
    controller: PIDControllerConfig | None = None,
    disturbance_config: DisturbanceConfig | None = None,
) -> SimulationResult:
    """
    Run one closed-loop simulation.

    The simulation loop repeats these steps:
        1. Read current theta and omega.
        2. Compute PID control torque.
        3. Add external disturbance torque.
        4. Integrate the nonlinear dynamics one time step.
        5. Store all values for plotting and metrics.
    """
    params = params or PendulumParameters()
    config = config or SimulationConfig()
    controller_config = controller or PIDControllerConfig()
    disturbance_config = disturbance_config or DisturbanceConfig()
    pid_controller = PIDController(controller_config)
    pid_controller.reset()

    # Allocate arrays before the loop so every time step is recorded.
    step_count = int(round(config.duration / config.dt)) + 1
    time = np.arange(step_count, dtype=float) * config.dt
    theta = np.zeros(step_count)
    omega = np.zeros(step_count)
    control = np.zeros(step_count)
    disturbance = np.zeros(step_count)

    theta[0] = config.initial_theta
    omega[0] = config.initial_omega

    for index in range(step_count - 1):
        # Controller and disturbance are calculated from the current state.
        control[index] = pid_controller.act(
            theta=theta[index],
            omega=omega[index],
            target_theta=config.target_theta,
            dt=config.dt,
            torque_limit=params.torque_limit,
        )
        disturbance[index] = disturbance_torque(time[index], disturbance_config)

        # The dynamics then move the system one step forward.
        theta[index + 1], omega[index + 1] = rk4_step(
            theta[index],
            omega[index],
            control[index],
            disturbance[index],
            config.dt,
            params,
        )

    # Copy the final input values so all stored arrays have matching meaning.
    control[-1] = control[-2]
    disturbance[-1] = disturbance[-2]

    # Use wrapped angle error so errors near pi/-pi are handled correctly.
    theta_error = wrap_angle(theta - config.target_theta)

    return SimulationResult(
        time=time,
        theta=theta,
        omega=omega,
        control=control,
        disturbance=disturbance,
        theta_error=theta_error,
    )


def estimate_settling_time(
    time: np.ndarray,
    error: np.ndarray,
    tolerance: float,
) -> float:
    """
    Estimate the settling time.

    Definition:
        settling_time is the first time when abs(error) is below tolerance
        and remains below tolerance until the end of the simulation.

    Returns:
        NaN if the response never settles.
    """
    inside_band = np.abs(error) <= tolerance

    for index in range(len(inside_band)):
        if np.all(inside_band[index:]):
            return float(time[index])

    return float("nan")


def calculate_metrics(
    result: SimulationResult,
    tolerance: float = 0.05,
    torque_limit: float | None = None,
) -> SimulationMetrics:
    """
    Calculate base metrics for one simulation result.

    Formulas:
        RMSE = sqrt(mean(error^2))
        IAE = sum(abs(error)) * dt
        control_effort = sum(u^2) * dt
    """
    dt = float(result.time[1] - result.time[0])
    error = result.theta_error
    abs_error = np.abs(error)
    abs_control = np.abs(result.control)
    failed = bool(
        np.any(~np.isfinite(result.theta)) or np.any(~np.isfinite(result.omega))
    )
    if torque_limit is None:
        saturation_rate = 0.0
    else:
        saturation_rate = float(
            np.mean(np.isclose(abs_control, torque_limit, atol=1e-9))
        )

    # Metrics are calculated from saved arrays so all controllers can reuse them.
    return SimulationMetrics(
        rmse=float(np.sqrt(np.mean(error**2))),
        iae=float(np.sum(abs_error) * dt),
        control_effort=float(np.sum(result.control**2) * dt),
        max_abs_error=float(np.max(abs_error)),
        max_abs_control=float(np.max(abs_control)),
        settling_time=estimate_settling_time(result.time, error, tolerance),
        overshoot=float(np.max(np.maximum(error, 0.0))),
        saturation_rate=saturation_rate,
        failed=failed,
    )
