"""
Objective helpers for Bayesian PID tuning.

The optimizer only needs one scalar value, but the simulation produces several
metrics. This file keeps that conversion small and easy to inspect.
"""

from dataclasses import replace

import numpy as np

from modules.controllers.pid_controller import PIDControllerConfig
from modules.simulation.base_pendulum_simulation import calculate_metrics, run_simulation
from modules.simulation.pendulum_dataclasses import LoadedSimulationConfig, SimulationMetrics


def pid_cost(
    metrics: SimulationMetrics,
    control_effort_weight: float,
    settling_time_weight: float,
    failure_penalty: float,
) -> float:
    """
    Convert simulation metrics into one minimization cost.

    Formula:
        cost = RMSE
             + control_effort_weight * control_effort
             + settling_time_weight * settling_time
             + failure_penalty, if the run failed or did not settle
    """
    settling = 0.0 if np.isnan(metrics.settling_time) else metrics.settling_time
    failure = (
        failure_penalty
        if getattr(metrics, "failed", False) or np.isnan(metrics.settling_time)
        else 0.0
    )
    return float(
        metrics.rmse
        + control_effort_weight * metrics.control_effort
        + settling_time_weight * settling
        + failure
    )


def build_controller_config(gains: dict[str, float] | PIDControllerConfig) -> PIDControllerConfig:
    """Return a PID config from either an existing config or a gain dictionary."""
    if isinstance(gains, PIDControllerConfig):
        return gains
    return PIDControllerConfig(**gains)


def evaluate_pid_gains(
    gains: dict[str, float] | PIDControllerConfig,
    loaded_config: LoadedSimulationConfig,
    initial_conditions: list[dict[str, float]],
    control_effort_weight: float,
    settling_time_weight: float,
    failure_penalty: float,
) -> tuple[float, list[float]]:
    """
    Run the same PID gains over several initial conditions.

    Returns:
        mean_cost: average cost across all cases.
        case_costs: one cost value per initial condition.
    """
    controller_config = build_controller_config(gains)
    case_costs: list[float] = []

    for initial_condition in initial_conditions:
        # Keep the base config unchanged and override only the starting state.
        simulation_config = replace(loaded_config.simulation, **initial_condition)
        result = run_simulation(
            params=loaded_config.pendulum,
            config=simulation_config,
            controller=controller_config,
            disturbance_config=loaded_config.disturbance,
        )
        metrics = calculate_metrics(
            result,
            torque_limit=loaded_config.pendulum.torque_limit,
        )
        case_costs.append(
            pid_cost(
                metrics,
                control_effort_weight=control_effort_weight,
                settling_time_weight=settling_time_weight,
                failure_penalty=failure_penalty,
            )
        )

    return float(np.mean(case_costs)), case_costs
