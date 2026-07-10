"""
Bayesian optimization CLI for PID gain tuning.

Run with:
    uv run python -m modules.optimization.tune_pid --config src/config/bo_pid.yaml
"""

import argparse
from pathlib import Path

import optuna
import pandas as pd
import yaml

from modules.optimization.pid_objective import evaluate_pid_gains
from modules.utils.config_loader import load_simulation_config, read_yaml, resolve_path


TRIAL_COLUMNS = [
    "trial_number",
    "kp",
    "ki",
    "kd",
    "integral_limit",
    "cost",
    "state",
]


def parse_args() -> argparse.Namespace:
    """Read command-line arguments for the tuner."""
    parser = argparse.ArgumentParser(description="Tune PID gains with Optuna.")
    parser.add_argument(
        "--config",
        default="src/config/bo_pid.yaml",
        help="Path to BO-PID tuning YAML config.",
    )
    return parser.parse_args()


def get_section(config: dict, name: str) -> dict:
    """Return a required config section."""
    value = config.get(name)
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{name}' must be a mapping")
    return value


def get_conditions(config: dict, name: str) -> list[dict[str, float]]:
    """Return a list of initial-condition dictionaries."""
    value = config.get(name)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Config section '{name}' must be a non-empty list")
    return value


def suggest_gains(trial: optuna.Trial, search_space: dict) -> dict[str, float]:
    """Ask Optuna for one set of PID gains inside the configured ranges."""
    gains = {}
    for name in ("kp", "ki", "kd", "integral_limit"):
        low, high = search_space[name]
        gains[name] = trial.suggest_float(name, low, high)
    return gains


def trial_rows(study: optuna.Study) -> list[dict]:
    """Convert Optuna trials into simple CSV rows."""
    rows = []
    for trial in study.trials:
        rows.append(
            {
                "trial_number": trial.number,
                "kp": trial.params.get("kp"),
                "ki": trial.params.get("ki"),
                "kd": trial.params.get("kd"),
                "integral_limit": trial.params.get("integral_limit"),
                "cost": trial.value,
                "state": trial.state.name,
            }
        )
    return rows


def save_trials_csv(study: optuna.Study, output_path: str | Path) -> Path:
    """Save one row per optimization trial."""
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trial_rows(study), columns=TRIAL_COLUMNS).to_csv(path, index=False)
    return path


def save_best_controller(best_params: dict[str, float], output_path: str | Path) -> Path:
    """Save the best PID gains in the same controller section style as the base config."""
    path = resolve_path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump({"controller": best_params}, file, sort_keys=False)
    return path


def run_tuning(config_path: str | Path = "src/config/bo_pid.yaml") -> dict:
    """Run the tuning study and save output files."""
    tuning_config = read_yaml(config_path)
    study_config = get_section(tuning_config, "study")
    search_space = get_section(tuning_config, "search_space")
    objective_config = get_section(tuning_config, "objective")
    output_config = get_section(tuning_config, "outputs")
    training_conditions = get_conditions(tuning_config, "training_initial_conditions")
    held_out_conditions = get_conditions(tuning_config, "held_out_initial_conditions")

    loaded_config = load_simulation_config(tuning_config["base_config"])
    sampler = optuna.samplers.TPESampler(seed=study_config.get("seed", 7))
    study = optuna.create_study(
        study_name=study_config.get("name", "bo_pid_pendulum"),
        direction=study_config.get("direction", "minimize"),
        sampler=sampler,
    )

    baseline_training_cost, baseline_training_case_costs = evaluate_pid_gains(
        loaded_config.controller,
        loaded_config=loaded_config,
        initial_conditions=training_conditions,
        control_effort_weight=objective_config["control_effort_weight"],
        settling_time_weight=objective_config["settling_time_weight"],
        failure_penalty=objective_config["failure_penalty"],
    )

    def objective(trial: optuna.Trial) -> float:
        gains = suggest_gains(trial, search_space)
        mean_cost, _ = evaluate_pid_gains(
            gains,
            loaded_config=loaded_config,
            initial_conditions=training_conditions,
            control_effort_weight=objective_config["control_effort_weight"],
            settling_time_weight=objective_config["settling_time_weight"],
            failure_penalty=objective_config["failure_penalty"],
        )
        return mean_cost

    study.optimize(objective, n_trials=int(study_config["trials"]))

    baseline_held_out_cost, baseline_held_out_case_costs = evaluate_pid_gains(
        loaded_config.controller,
        loaded_config=loaded_config,
        initial_conditions=held_out_conditions,
        control_effort_weight=objective_config["control_effort_weight"],
        settling_time_weight=objective_config["settling_time_weight"],
        failure_penalty=objective_config["failure_penalty"],
    )
    held_out_cost, held_out_case_costs = evaluate_pid_gains(
        study.best_params,
        loaded_config=loaded_config,
        initial_conditions=held_out_conditions,
        control_effort_weight=objective_config["control_effort_weight"],
        settling_time_weight=objective_config["settling_time_weight"],
        failure_penalty=objective_config["failure_penalty"],
    )

    trials_path = save_trials_csv(study, output_config["trials_csv"])
    best_config_path = save_best_controller(study.best_params, output_config["best_config"])

    return {
        "study": study,
        "trials_path": trials_path,
        "best_config_path": best_config_path,
        "best_cost": float(study.best_value),
        "held_out_cost": held_out_cost,
        "held_out_case_costs": held_out_case_costs,
        "baseline_training_cost": baseline_training_cost,
        "baseline_training_case_costs": baseline_training_case_costs,
        "baseline_held_out_cost": baseline_held_out_cost,
        "baseline_held_out_case_costs": baseline_held_out_case_costs,
    }


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    result = run_tuning(args.config)

    print("BO-PID tuning complete")
    print(f"  manual baseline training cost: {result['baseline_training_cost']:.4f}")
    print(f"  tuned training cost: {result['best_cost']:.4f}")
    print(f"  manual baseline held-out cost: {result['baseline_held_out_cost']:.4f}")
    print(f"  tuned held-out mean cost: {result['held_out_cost']:.4f}")
    print(f"  trials CSV: {result['trials_path']}")
    print(f"  best config: {result['best_config_path']}")


if __name__ == "__main__":
    main()
