"""
Dataclasses for the base inverted pendulum simulation.

The classes in this file only describe data. They do not run the simulation.
Keeping them separate makes the experiment settings easier to inspect, reuse,
and later save to configuration files.
"""

from dataclasses import dataclass

import numpy as np

from modules.controllers.pid_controller import PIDControllerConfig


@dataclass(frozen=True)
class PendulumParameters:
    """Physical constants for the torque-controlled pendulum."""

    # Pendulum bob mass in kilograms. A larger mass increases inertia.
    mass: float = 1.0

    # Distance from pivot to the center of mass in meters.
    length: float = 1.0

    # Viscous damping coefficient at the joint in N*m*s/rad.
    # This models energy loss from friction.
    damping: float = 0.08

    # Gravitational acceleration in m/s^2.
    gravity: float = 9.81

    # Maximum motor torque in N*m. Control commands are clipped to this range.
    torque_limit: float = 2.0

    def __post_init__(self) -> None:
        if self.mass <= 0:
            raise ValueError("mass must be positive")
        if self.length <= 0:
            raise ValueError("length must be positive")
        if self.gravity <= 0:
            raise ValueError("gravity must be positive")
        if self.torque_limit <= 0:
            raise ValueError("torque_limit must be positive")


@dataclass(frozen=True)
class SimulationConfig:
    """Time settings and initial condition for one simulation run."""

    # Integration time step in seconds.
    dt: float = 0.02

    # Total simulated time in seconds.
    duration: float = 12.0

    # Initial pendulum angle in radians.
    # In this model, theta = 0 is hanging down and theta = pi is upright.
    initial_theta: float = np.pi + 0.30

    # Initial angular velocity in rad/s.
    initial_omega: float = 0.0

    # Desired target angle in radians. The base experiment stabilizes upright.
    target_theta: float = np.pi

    def __post_init__(self) -> None:
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if self.duration <= 0:
            raise ValueError("duration must be positive")
        if self.duration < self.dt:
            raise ValueError("duration must be at least dt")

        steps = self.duration / self.dt
        if not np.isclose(steps, round(steps), rtol=0.0, atol=1e-9):
            raise ValueError("duration must be an integer multiple of dt")


@dataclass(frozen=True)
class DisturbanceConfig:
    """External torque pulse settings for one simulation run."""

    # Enable or disable the external torque pulse.
    enabled: bool = True

    # Start time of the pulse in seconds.
    start_time: float = 6.0

    # End time of the pulse in seconds.
    end_time: float = 6.8

    # Torque amplitude of the pulse in N*m.
    amplitude: float = 0.20

    def __post_init__(self) -> None:
        if self.start_time < 0:
            raise ValueError("disturbance start_time must be non-negative")
        if self.end_time < self.start_time:
            raise ValueError(
                "disturbance end_time must be greater than or equal to start_time"
            )


@dataclass(frozen=True)
class SimulationResult:
    """Recorded arrays from one closed-loop simulation."""

    # Time vector in seconds.
    time: np.ndarray

    # Pendulum angle in radians, using theta = 0 downward and theta = pi upright.
    theta: np.ndarray

    # Angular velocity in rad/s.
    omega: np.ndarray

    # Applied control torque in N*m after saturation.
    control: np.ndarray

    # External disturbance torque in N*m.
    disturbance: np.ndarray

    # Wrapped tracking error in radians: wrap(theta - target_theta).
    theta_error: np.ndarray


@dataclass(frozen=True)
class SimulationMetrics:
    """Summary values used to compare simulation runs."""

    # Root mean squared error of the wrapped angle error in radians.
    rmse: float

    # Integral absolute error in rad*s.
    iae: float

    # Integral of squared control torque in (N*m)^2*s.
    control_effort: float

    # Largest absolute wrapped angle error in radians.
    max_abs_error: float

    # Largest absolute applied control torque in N*m.
    max_abs_control: float

    # First time where error enters and stays inside the tolerance band.
    # NaN means the response did not settle.
    settling_time: float

    # Largest positive tracking error in radians.
    overshoot: float

    # Fraction of time steps where control reaches the actuator limit.
    saturation_rate: float

    # True if the simulated state contains non-finite values.
    failed: bool


@dataclass(frozen=True)
class OutputConfig:
    """File output settings for one simulation run."""

    # Folder used for saved trajectory arrays. Relative paths are project-root relative.
    data_dir: str = "outputs/data"

    # Folder used for saved metrics CSV files. Relative paths are project-root relative.
    results_dir: str = "outputs/results"

    # Short name used in output filenames.
    run_name: str = "base_pendulum"

    # If true, existing files for this run name are replaced.
    overwrite: bool = True


@dataclass(frozen=True)
class VisualizationConfig:
    """Default visualization settings for the command-line runner."""

    # Show the static time-series plots.
    show_plots: bool = True

    # Show the animated pendulum view.
    show_animation: bool = True


@dataclass(frozen=True)
class LoadedSimulationConfig:
    """All config sections needed to run one experiment."""

    pendulum: PendulumParameters
    simulation: SimulationConfig
    controller: PIDControllerConfig
    disturbance: DisturbanceConfig
    outputs: OutputConfig
    visualization: VisualizationConfig
