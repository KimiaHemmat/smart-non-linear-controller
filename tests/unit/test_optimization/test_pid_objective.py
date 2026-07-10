import math

import numpy as np

from modules.controllers.pid_controller import PIDControllerConfig
from modules.optimization.pid_objective import evaluate_pid_gains, pid_cost
from modules.simulation.pendulum_dataclasses import (
    DisturbanceConfig,
    LoadedSimulationConfig,
    OutputConfig,
    PendulumParameters,
    SimulationConfig,
    SimulationMetrics,
    VisualizationConfig,
)


def metrics(settling_time=2.0, failed=False):
    return SimulationMetrics(
        rmse=1.0,
        iae=0.0,
        control_effort=3.0,
        max_abs_error=1.0,
        max_abs_control=2.0,
        settling_time=settling_time,
        overshoot=0.0,
        saturation_rate=0.0,
        failed=failed,
    )


def tiny_loaded_config():
    return LoadedSimulationConfig(
        pendulum=PendulumParameters(torque_limit=5.0),
        simulation=SimulationConfig(duration=0.2, dt=0.02),
        controller=PIDControllerConfig(kp=20.0, ki=0.0, kd=3.0, integral_limit=1.0),
        disturbance=DisturbanceConfig(enabled=False),
        outputs=OutputConfig(),
        visualization=VisualizationConfig(show_plots=False, show_animation=False),
    )


def test_pid_cost_uses_weighted_metric_formula():
    cost = pid_cost(
        metrics(),
        control_effort_weight=0.2,
        settling_time_weight=0.5,
        failure_penalty=100.0,
    )

    assert cost == 1.0 + 0.2 * 3.0 + 0.5 * 2.0


def test_pid_cost_adds_penalty_for_failed_run():
    cost = pid_cost(
        metrics(failed=True),
        control_effort_weight=0.0,
        settling_time_weight=0.0,
        failure_penalty=100.0,
    )

    assert cost == 101.0


def test_pid_cost_adds_penalty_when_not_settled():
    cost = pid_cost(
        metrics(settling_time=np.nan),
        control_effort_weight=0.0,
        settling_time_weight=1.0,
        failure_penalty=100.0,
    )

    assert cost == 101.0


def test_evaluate_pid_gains_returns_mean_and_case_costs():
    mean_cost, case_costs = evaluate_pid_gains(
        {
            "kp": 20.0,
            "ki": 0.0,
            "kd": 3.0,
            "integral_limit": 1.0,
        },
        loaded_config=tiny_loaded_config(),
        initial_conditions=[
            {"initial_theta": math.pi + 0.1, "initial_omega": 0.0},
            {"initial_theta": math.pi - 0.1, "initial_omega": 0.0},
        ],
        control_effort_weight=0.01,
        settling_time_weight=0.01,
        failure_penalty=100.0,
    )

    assert len(case_costs) == 2
    assert math.isfinite(mean_cost)
    assert mean_cost == sum(case_costs) / len(case_costs)
