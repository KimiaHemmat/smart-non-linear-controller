"""
Visualization functions for the base inverted pendulum simulation.

The simulation logic is intentionally kept out of this file. These functions
only receive saved arrays and turn them into plots or an animation.
"""

import matplotlib.pyplot as plt
from matplotlib import animation
import numpy as np

from modules.simulation.pendulum_dataclasses import PendulumParameters, SimulationResult


def plot_timeseries(result: SimulationResult) -> plt.Figure:
    """Plot angle error, angular velocity, control torque, and disturbance."""
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(result.time, result.theta_error, linewidth=1.4)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_ylabel("error [rad]")
    axes[0].set_title("Inverted pendulum base simulation")
    axes[0].grid(True)

    axes[1].plot(result.time, result.omega, color="tab:orange", linewidth=1.4)
    axes[1].set_ylabel("omega [rad/s]")
    axes[1].grid(True)

    axes[2].plot(result.time, result.control, label="control", linewidth=1.4)
    axes[2].plot(
        result.time,
        result.disturbance,
        label="disturbance",
        linewidth=1.2,
        linestyle="--",
    )
    axes[2].set_xlabel("time [s]")
    axes[2].set_ylabel("torque [N*m]")
    axes[2].legend(loc="upper right")
    axes[2].grid(True)

    fig.tight_layout()
    return fig


def animate_pendulum(
    result: SimulationResult,
    params: PendulumParameters | None = None,
) -> animation.FuncAnimation:
    """
    Animate the pendulum and the angle error.

    The pendulum tip position is calculated from:
        x = l * sin(theta)
        y = -l * cos(theta)

    This matches the angle convention where theta = 0 points downward.
    """
    params = params or PendulumParameters()
    length = params.length

    fig, (ax_pendulum, ax_error) = plt.subplots(2, 1, figsize=(8, 8))

    ax_pendulum.set_title("Pendulum motion")
    ax_pendulum.set_xlim(-1.2 * length, 1.2 * length)
    ax_pendulum.set_ylim(-1.2 * length, 1.2 * length)
    ax_pendulum.set_aspect("equal", adjustable="box")
    ax_pendulum.grid(True)

    rod_line, = ax_pendulum.plot([], [], "o-", linewidth=3)
    trail_line, = ax_pendulum.plot([], [], color="tab:red", linewidth=1)
    trail_x: list[float] = []
    trail_y: list[float] = []

    ax_error.set_title("Angle error")
    ax_error.set_xlim(result.time[0], result.time[-1])
    error_limit = max(0.5, float(np.max(np.abs(result.theta_error))) + 0.2)
    ax_error.set_ylim(-error_limit, error_limit)
    ax_error.set_xlabel("time [s]")
    ax_error.set_ylabel("error [rad]")
    ax_error.grid(True)

    error_line, = ax_error.plot([], [], linewidth=1.4)
    status_text = ax_error.text(0.02, 0.92, "", transform=ax_error.transAxes)

    def init() -> tuple:
        rod_line.set_data([], [])
        trail_line.set_data([], [])
        error_line.set_data([], [])
        status_text.set_text("")
        return rod_line, trail_line, error_line, status_text

    def update(frame: int) -> tuple:
        tip_x = length * np.sin(result.theta[frame])
        tip_y = -length * np.cos(result.theta[frame])

        rod_line.set_data([0.0, tip_x], [0.0, tip_y])

        trail_x.append(tip_x)
        trail_y.append(tip_y)
        trail_line.set_data(trail_x, trail_y)

        error_line.set_data(
            result.time[: frame + 1],
            result.theta_error[: frame + 1],
        )
        status_text.set_text(
            f"t={result.time[frame]:.2f}s, "
            f"error={result.theta_error[frame]:.3f} rad, "
            f"u={result.control[frame]:.2f} N*m"
        )
        return rod_line, trail_line, error_line, status_text

    dt = float(result.time[1] - result.time[0])
    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(result.time),
        init_func=init,
        interval=dt * 1000.0,
        blit=False,
        repeat=False,
    )

    fig.tight_layout()
    return anim
