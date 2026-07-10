# Base Simulation, PID Baseline, And BO-PID

This package contains the first runnable implementation phase of the thesis project. It introduces the active `src/` code path, a nonlinear pendulum simulation, a manual PID controller baseline, and Bayesian optimization for tuning PID gains.

## How To run

```bash
uv sync
uv run pytest tests/unit/test_simulation/test_base_pendulum_simulation.py -v
uv run pytest tests/unit/test_controllers/test_pid_controller.py -v
uv run pytest tests/unit/test_optimization/test_pid_objective.py tests/unit/test_optimization/test_tune_pid_outputs.py -v
uv run python -m modules.simulation.run_simulation --config src/config/base_pendulum.yaml --no-visualization
uv run python -m modules.optimization.tune_pid --config src/config/bo_pid.yaml
```


## Generated Outputs

- `outputs/results/base_pendulum_metrics.csv`
- `outputs/results/bo_pid_trials.csv`
- `outputs/results/bo_pid_best_controller.yaml`

