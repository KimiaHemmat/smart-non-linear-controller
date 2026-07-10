import math

import numpy as np
import pytest

from modules.controllers.pid_controller import PIDControllerConfig
from modules.simulation.base_pendulum_simulation import (
    calculate_metrics,
    clip_torque,
    pendulum_acceleration,
    run_simulation,
    wrap_angle,
)
from modules.simulation.pendulum_dataclasses import (
    DisturbanceConfig,
    PendulumParameters,
    SimulationConfig,
)


def short_simulation():
    return run_simulation(
        params=PendulumParameters(),
        config=SimulationConfig(duration=0.2, dt=0.02),
        controller=PIDControllerConfig(),
    )


def test_wrap_angle_returns_values_inside_expected_range():
    wrapped = wrap_angle(
        np.array([-4.0 * np.pi, -1.5 * np.pi, 0.0, 1.5 * np.pi, 4.0 * np.pi])
    )

    assert np.all(wrapped >= -np.pi)
    assert np.all(wrapped <= np.pi)


def test_clip_torque_respects_positive_and_negative_limits():
    assert clip_torque(5.0, 2.0) == 2.0
    assert clip_torque(-5.0, 2.0) == -2.0
    assert clip_torque(1.5, 2.0) == 1.5


@pytest.mark.parametrize(
    ("duration", "dt", "message"),
    [
        (1.0, 0.3, "duration must be an integer multiple of dt"),
        (0.01, 0.02, "duration must be at least dt"),
    ],
)
def test_simulation_config_rejects_invalid_duration(duration, dt, message):
    with pytest.raises(ValueError, match=message):
        SimulationConfig(duration=duration, dt=dt)


def test_pendulum_acceleration_returns_float():
    acceleration = pendulum_acceleration(
        theta=np.pi,
        omega=0.0,
        control=0.0,
        disturbance=0.0,
        params=PendulumParameters(),
    )

    assert isinstance(acceleration, float)


def test_run_simulation_returns_arrays_with_matching_lengths():
    result = short_simulation()
    expected_length = len(result.time)

    for values in (
        result.theta,
        result.omega,
        result.control,
        result.disturbance,
        result.theta_error,
    ):
        assert len(values) == expected_length


def test_run_simulation_can_disable_disturbance():
    result = run_simulation(
        config=SimulationConfig(duration=0.12, dt=0.02),
        disturbance_config=DisturbanceConfig(enabled=False),
    )

    assert np.all(result.disturbance == 0.0)


def test_run_simulation_uses_configured_disturbance_pulse():
    result = run_simulation(
        config=SimulationConfig(duration=0.12, dt=0.02),
        disturbance_config=DisturbanceConfig(
            enabled=True,
            start_time=0.04,
            end_time=0.08,
            amplitude=0.5,
        ),
    )
    pulse_mask = (result.time >= 0.04) & (result.time <= 0.08)
    outside_pulse = ~pulse_mask

    assert np.allclose(result.disturbance[pulse_mask], 0.5)
    assert np.allclose(result.disturbance[outside_pulse], 0.0)


def test_calculate_metrics_returns_finite_core_metrics():
    metrics = calculate_metrics(short_simulation())

    for value in (
        metrics.rmse,
        metrics.iae,
        metrics.control_effort,
        metrics.max_abs_error,
        metrics.max_abs_control,
    ):
        assert math.isfinite(value)
    assert math.isfinite(metrics.settling_time) or math.isnan(metrics.settling_time)


def test_calculate_metrics_includes_protocol_metrics():
    metrics = calculate_metrics(short_simulation(), torque_limit=2.0)

    assert math.isfinite(metrics.overshoot)
    assert 0.0 <= metrics.saturation_rate <= 1.0
    assert metrics.failed is False
