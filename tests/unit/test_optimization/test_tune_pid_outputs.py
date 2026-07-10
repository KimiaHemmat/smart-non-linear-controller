import csv

import yaml

from modules.optimization.tune_pid import run_tuning


def write_yaml(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_run_tuning_writes_trials_and_best_config(tmp_path):
    base_config_path = tmp_path / "base_pendulum.yaml"
    trials_path = tmp_path / "bo_pid_trials.csv"
    best_config_path = tmp_path / "bo_pid_best_controller.yaml"

    write_yaml(
        base_config_path,
        {
            "pendulum": {"torque_limit": 5.0},
            "simulation": {
                "dt": 0.02,
                "duration": 0.2,
                "initial_theta": 3.24,
                "initial_omega": 0.0,
                "target_theta": 3.14159,
            },
            "disturbance": {"enabled": False},
            "visualization": {"show_plots": False, "show_animation": False},
        },
    )

    config_path = tmp_path / "bo_pid.yaml"
    write_yaml(
        config_path,
        {
            "base_config": str(base_config_path),
            "study": {
                "name": "unit_test_bo_pid",
                "seed": 3,
                "trials": 3,
                "direction": "minimize",
            },
            "search_space": {
                "kp": [5.0, 20.0],
                "ki": [0.0, 1.0],
                "kd": [0.0, 5.0],
                "integral_limit": [0.2, 2.0],
            },
            "objective": {
                "control_effort_weight": 0.01,
                "settling_time_weight": 0.01,
                "failure_penalty": 100.0,
            },
            "training_initial_conditions": [
                {"initial_theta": 3.24, "initial_omega": 0.0},
            ],
            "held_out_initial_conditions": [
                {"initial_theta": 3.04, "initial_omega": 0.0},
            ],
            "outputs": {
                "trials_csv": str(trials_path),
                "best_config": str(best_config_path),
            },
        },
    )

    result = run_tuning(config_path)

    assert trials_path.exists()
    assert best_config_path.exists()
    assert result["best_cost"] < float("inf")
    assert result["held_out_cost"] < float("inf")
    assert result["baseline_training_cost"] < float("inf")
    assert result["baseline_held_out_cost"] < float("inf")

    with trials_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 3
    assert set(rows[0]) == {
        "trial_number",
        "kp",
        "ki",
        "kd",
        "integral_limit",
        "cost",
        "state",
    }

    best_config = yaml.safe_load(best_config_path.read_text(encoding="utf-8"))
    assert set(best_config["controller"]) == {"kp", "ki", "kd", "integral_limit"}
