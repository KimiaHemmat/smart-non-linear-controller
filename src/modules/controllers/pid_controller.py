"""
Discrete PID controller for pendulum angle control.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PIDControllerConfig:
    """Discrete PID gains and state limits."""

    # Proportional gain. Reacts to current angle error.
    kp: float = 30.0

    # Integral gain. Reacts to accumulated angle error.
    ki: float = 0.0

    # Derivative gain. Reacts to the rate of change of angle error.
    kd: float = 6.0

    # Maximum absolute value allowed for the stored integral error.
    integral_limit: float = 2.0

    def __post_init__(self) -> None:
        if self.integral_limit <= 0:
            raise ValueError("integral_limit must be positive")


def wrap_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def clip_torque(torque: float, torque_limit: float) -> float:
    """Clip torque to the actuator range."""
    return float(np.clip(torque, -torque_limit, torque_limit))


class PIDController:
    """Stateful discrete PID controller for pendulum angle regulation."""

    def __init__(self, config: PIDControllerConfig) -> None:
        self.config = config
        self.integral_error = 0.0
        self.previous_error: float | None = None

    def reset(self) -> None:
        """Clear internal controller state before a new simulation run."""
        self.integral_error = 0.0
        self.previous_error = None

    def act(
        self,
        theta: float,
        omega: float,
        target_theta: float,
        dt: float,
        torque_limit: float,
    ) -> float:
        """
        Calculate the next control torque.

        Error is wrapped so the controller uses the shortest angular distance.
        The integral state is clipped to avoid unlimited windup.
        """
        if dt <= 0:
            raise ValueError("dt must be positive")
        if torque_limit <= 0:
            raise ValueError("torque_limit must be positive")

        error = wrap_angle(theta - target_theta)
        candidate_integral = self.integral_error + error * dt
        self.integral_error = float(
            np.clip(
                candidate_integral,
                -self.config.integral_limit,
                self.config.integral_limit,
            )
        )

        if self.previous_error is None:
            derivative = omega
        else:
            derivative = (error - self.previous_error) / dt

        raw_torque = -(
            self.config.kp * error
            + self.config.ki * self.integral_error
            + self.config.kd * derivative
        )
        applied_torque = clip_torque(raw_torque, torque_limit)
        self.previous_error = error
        return applied_torque
