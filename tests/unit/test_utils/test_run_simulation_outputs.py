import csv

import numpy as np

from modules.simulation.base_pendulum_simulation import calculate_metrics, run_simulation
from modules.simulation.pendulum_dataclasses import OutputConfig, SimulationConfig
from modules.utils.output_writer import save_metrics, save_trajectory


EXPECTED_TRAJECTORY_ARRAYS = {
    "time",
    "theta",
    "omega",
    "control",
    "disturbance",
    "theta_error",
}

EXPECTED_METRIC_COLUMNS = {
    "run_name",
    "rmse",
    "iae",
    "control_effort",
    "max_abs_error",
    "max_abs_control",
    "settling_time",
    "overshoot",
    "saturation_rate",
    "failed",
}


def output_config(tmp_path):
    return OutputConfig(
        data_dir=str(tmp_path / "data"),
        results_dir=str(tmp_path / "results"),
        run_name="test_run",
    )


def short_simulation():
    return run_simulation(config=SimulationConfig(duration=0.2, dt=0.02))


def test_save_trajectory_writes_npz_with_required_arrays(tmp_path):
    output_path = save_trajectory(short_simulation(), output_config(tmp_path))

    assert output_path.exists()
    with np.load(output_path) as saved:
        assert set(saved.files) == EXPECTED_TRAJECTORY_ARRAYS


def test_save_metrics_writes_csv_with_expected_columns(tmp_path):
    metrics = calculate_metrics(short_simulation())
    output_path = save_metrics(metrics, output_config(tmp_path))

    assert output_path.exists()
    with output_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert set(rows[0]) == EXPECTED_METRIC_COLUMNS
    assert rows[0]["run_name"] == "test_run"
