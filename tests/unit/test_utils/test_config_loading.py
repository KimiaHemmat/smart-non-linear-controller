import pytest

from modules.utils.config_loader import load_simulation_config


def write_config(tmp_path, text):
    config_path = tmp_path / "base_pendulum.yaml"
    config_path.write_text(text, encoding="utf-8")
    return config_path


def test_load_simulation_config_reads_yaml_values(tmp_path):
    config_path = write_config(
        tmp_path,
        """
pendulum:
  mass: 2.0
  length: 1.5
simulation:
  duration: 0.5
  dt: 0.01
controller:
  kp: 12.0
  ki: 0.4
  kd: 3.0
  integral_limit: 1.2
outputs:
  data_dir: saved/data
  results_dir: saved/results
  run_name: test_run
visualization:
  show_plots: false
  show_animation: false
""",
    )

    loaded = load_simulation_config(config_path)

    assert loaded.pendulum.mass == 2.0
    assert loaded.pendulum.length == 1.5
    assert loaded.simulation.duration == 0.5
    assert loaded.simulation.dt == 0.01
    assert loaded.controller.kp == 12.0
    assert loaded.controller.ki == 0.4
    assert loaded.controller.kd == 3.0
    assert loaded.controller.integral_limit == 1.2
    assert loaded.outputs.run_name == "test_run"
    assert loaded.visualization.show_plots is False
    assert loaded.visualization.show_animation is False


def test_load_simulation_config_uses_defaults_for_missing_optional_values(tmp_path):
    config_path = write_config(
        tmp_path,
        """
simulation:
  duration: 0.3
""",
    )

    loaded = load_simulation_config(config_path)

    assert loaded.simulation.duration == 0.3
    assert loaded.simulation.dt == 0.02
    assert loaded.pendulum.mass == 1.0
    assert loaded.controller.kp == 30.0
    assert loaded.controller.ki == 0.0
    assert loaded.outputs.run_name == "base_pendulum"


def test_load_simulation_config_reads_disturbance_values(tmp_path):
    config_path = write_config(
        tmp_path,
        """
disturbance:
  enabled: true
  start_time: 1.0
  end_time: 1.5
  amplitude: 0.4
""",
    )

    loaded = load_simulation_config(config_path)

    assert loaded.disturbance.enabled is True
    assert loaded.disturbance.start_time == 1.0
    assert loaded.disturbance.end_time == 1.5
    assert loaded.disturbance.amplitude == 0.4


def test_load_simulation_config_missing_file_raises_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_simulation_config(tmp_path / "missing.yaml")


def test_load_simulation_config_malformed_yaml_raises_clear_error(tmp_path):
    config_path = write_config(tmp_path, "pendulum: [\n")

    with pytest.raises(ValueError, match="Could not parse YAML config"):
        load_simulation_config(config_path)
