"""
Simple YAML config loader for the pendulum simulation.
"""

from pathlib import Path

import yaml

from modules.controllers.pid_controller import PIDControllerConfig
from modules.simulation.pendulum_dataclasses import (
    DisturbanceConfig,
    LoadedSimulationConfig,
    OutputConfig,
    PendulumParameters,
    SimulationConfig,
    VisualizationConfig,
)


DEFAULT_CONFIG_PATH = Path("src") / "config" / "base_pendulum.yaml"


def project_root() -> Path:
    """Return the repository root based on this file location."""
    return Path(__file__).resolve().parents[3]


def resolve_path(path_value: str | Path) -> Path:
    """Resolve absolute paths directly and relative paths from the repo root."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (project_root() / path).resolve()


def read_yaml(path_value: str | Path) -> dict:
    """Read a YAML file and return a dictionary."""
    path = resolve_path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Could not parse YAML config: {path}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def section(data: dict, name: str) -> dict:
    """Return one config section as a dictionary."""
    value = data.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{name}' must be a mapping")
    return value


def load_simulation_config(path_value: str | Path = DEFAULT_CONFIG_PATH) -> LoadedSimulationConfig:
    """Load YAML config and build the simulation dataclasses."""
    data = read_yaml(path_value)

    return LoadedSimulationConfig(
        pendulum=PendulumParameters(**section(data, "pendulum")),
        simulation=SimulationConfig(**section(data, "simulation")),
        controller=PIDControllerConfig(**section(data, "controller")),
        disturbance=DisturbanceConfig(**section(data, "disturbance")),
        outputs=OutputConfig(**section(data, "outputs")),
        visualization=VisualizationConfig(**section(data, "visualization")),
    )
