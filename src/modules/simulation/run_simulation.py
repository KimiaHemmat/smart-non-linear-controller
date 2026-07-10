"""
Single entry point for running the PID baseline pendulum simulation.

Examples:
    uv run python -m modules.simulation.run_simulation
    uv run python -m modules.simulation.run_simulation --config src/config/base_pendulum.yaml
    uv run python -m modules.simulation.run_simulation --no-animation
    uv run python -m modules.simulation.run_simulation --no-plots
    uv run python -m modules.simulation.run_simulation --no-visualization
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from modules.simulation.base_pendulum_simulation import calculate_metrics, run_simulation
from modules.simulation.pendulum_visualization import animate_pendulum, plot_timeseries
from modules.simulation.pendulum_dataclasses import SimulationMetrics, VisualizationConfig
from modules.utils.config_loader import DEFAULT_CONFIG_PATH, load_simulation_config
from modules.utils.output_writer import save_metrics, save_trajectory


def parse_args() -> argparse.Namespace:
    """Read simple command-line options for the PID baseline simulation."""
    parser = argparse.ArgumentParser(
        description="Run the PID baseline inverted pendulum simulation."
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Do not show time-series plots.",
    )
    parser.add_argument(
        "--no-animation",
        action="store_true",
        help="Do not show pendulum animation.",
    )
    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Disable all matplotlib visualization.",
    )
    return parser.parse_args()


def print_metrics(metrics: SimulationMetrics) -> None:
    """Print metrics in a compact readable format."""
    print("PID baseline simulation metrics")
    for name, value in metrics.__dict__.items():
        if isinstance(value, bool):
            print(f"  {name}: {value}")
        elif np.isnan(value):
            print(f"  {name}: not settled")
        else:
            print(f"  {name}: {value:.4f}")


def can_show_matplotlib_window() -> bool:
    """Return false for non-interactive matplotlib backends such as Agg."""
    return "agg" not in plt.get_backend().lower()


def resolve_visualization_flags(
    args: argparse.Namespace,
    visualization_config: VisualizationConfig,
) -> tuple[bool, bool]:
    """Combine config defaults with command-line disable flags."""
    if args.no_visualization:
        return False, False

    return (
        visualization_config.show_plots and not args.no_plots,
        visualization_config.show_animation and not args.no_animation,
    )


def main() -> None:
    """Run the simulation once and optionally show visual outputs."""
    args = parse_args()

    try:
        loaded_config = load_simulation_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    result = run_simulation(
        params=loaded_config.pendulum,
        config=loaded_config.simulation,
        controller=loaded_config.controller,
        disturbance_config=loaded_config.disturbance,
    )
    metrics = calculate_metrics(result, torque_limit=loaded_config.pendulum.torque_limit)
    print_metrics(metrics)

    trajectory_path = save_trajectory(result, loaded_config.outputs)
    metrics_path = save_metrics(metrics, loaded_config.outputs)
    print(f"Saved trajectory: {trajectory_path}")
    print(f"Saved metrics: {metrics_path}")

    show_plots, show_animation = resolve_visualization_flags(
        args,
        loaded_config.visualization,
    )

    if show_plots:
        plot_timeseries(result)

    interactive_backend = can_show_matplotlib_window()
    animations = []
    if show_animation and interactive_backend:
        animations.append(animate_pendulum(result, loaded_config.pendulum))
    elif show_animation:
        print("Animation skipped: matplotlib backend is non-interactive.")

    if (show_plots or show_animation) and interactive_backend:
        plt.show()
    elif show_plots or show_animation:
        plt.close("all")

    # Keep animation objects alive until after plt.show() returns.
    _ = animations


if __name__ == "__main__":
    main()
