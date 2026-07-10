"""
Simple output writers for simulation results.
"""

import csv
from pathlib import Path

import numpy as np

from modules.simulation.pendulum_dataclasses import (
    OutputConfig,
    SimulationMetrics,
    SimulationResult,
)
from modules.utils.config_loader import resolve_path


def output_file(directory: str | Path, run_name: str, suffix: str, overwrite: bool) -> Path:
    """Create an output path and make sure its folder exists."""
    output_dir = resolve_path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)

    path = output_dir / f"{run_name}_{suffix}"
    if overwrite or not path.exists():
        return path

    counter = 1
    while True:
        candidate = output_dir / f"{run_name}_{counter}_{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def save_trajectory(result: SimulationResult, config: OutputConfig) -> Path:
    """Save trajectory arrays to an `.npz` file."""
    path = output_file(config.data_dir, config.run_name, "trajectory.npz", config.overwrite)
    np.savez(
        path,
        time=result.time,
        theta=result.theta,
        omega=result.omega,
        control=result.control,
        disturbance=result.disturbance,
        theta_error=result.theta_error,
    )
    return path


def save_metrics(metrics: SimulationMetrics, config: OutputConfig) -> Path:
    """Save one metrics row to a CSV file."""
    path = output_file(config.results_dir, config.run_name, "metrics.csv", config.overwrite)
    row = {
        "run_name": config.run_name,
        "rmse": metrics.rmse,
        "iae": metrics.iae,
        "control_effort": metrics.control_effort,
        "max_abs_error": metrics.max_abs_error,
        "max_abs_control": metrics.max_abs_control,
        "settling_time": metrics.settling_time,
        "overshoot": metrics.overshoot,
        "saturation_rate": metrics.saturation_rate,
        "failed": metrics.failed,
    }

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)

    return path
