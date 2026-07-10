import math

from modules.controllers.pid_controller import PIDController, PIDControllerConfig


def test_reset_clears_controller_state():
    controller = PIDController(
        PIDControllerConfig(kp=1.0, ki=1.0, kd=1.0, integral_limit=2.0)
    )
    controller.act(theta=3.2, omega=0.1, target_theta=3.14, dt=0.02, torque_limit=2.0)

    controller.reset()

    assert controller.integral_error == 0.0
    assert controller.previous_error is None


def test_zero_error_gives_near_zero_output():
    controller = PIDController(
        PIDControllerConfig(kp=10.0, ki=1.0, kd=1.0, integral_limit=2.0)
    )

    torque = controller.act(
        theta=math.pi,
        omega=0.0,
        target_theta=math.pi,
        dt=0.02,
        torque_limit=2.0,
    )

    assert abs(torque) < 1e-12


def test_positive_angle_error_produces_negative_corrective_torque():
    controller = PIDController(
        PIDControllerConfig(kp=10.0, ki=0.0, kd=0.0, integral_limit=2.0)
    )

    torque = controller.act(
        theta=math.pi + 0.1,
        omega=0.0,
        target_theta=math.pi,
        dt=0.02,
        torque_limit=2.0,
    )

    assert torque < 0.0


def test_negative_angle_error_produces_positive_corrective_torque():
    controller = PIDController(
        PIDControllerConfig(kp=10.0, ki=0.0, kd=0.0, integral_limit=2.0)
    )

    torque = controller.act(
        theta=math.pi - 0.1,
        omega=0.0,
        target_theta=math.pi,
        dt=0.02,
        torque_limit=2.0,
    )

    assert torque > 0.0


def test_torque_is_clipped_to_limit():
    controller = PIDController(
        PIDControllerConfig(kp=100.0, ki=0.0, kd=0.0, integral_limit=2.0)
    )

    torque = controller.act(
        theta=math.pi + 1.0,
        omega=0.0,
        target_theta=math.pi,
        dt=0.02,
        torque_limit=2.0,
    )

    assert torque == -2.0


def test_integral_limit_is_respected():
    controller = PIDController(
        PIDControllerConfig(kp=0.0, ki=1.0, kd=0.0, integral_limit=0.05)
    )

    for _ in range(100):
        controller.act(
            theta=math.pi + 0.5,
            omega=0.0,
            target_theta=math.pi,
            dt=0.02,
            torque_limit=10.0,
        )

    assert controller.integral_error == 0.05


def test_repeated_calls_update_previous_error():
    controller = PIDController(
        PIDControllerConfig(kp=1.0, ki=0.0, kd=1.0, integral_limit=2.0)
    )

    controller.act(
        theta=math.pi + 0.2,
        omega=0.0,
        target_theta=math.pi,
        dt=0.02,
        torque_limit=10.0,
    )
    controller.act(
        theta=math.pi + 0.1,
        omega=0.0,
        target_theta=math.pi,
        dt=0.02,
        torque_limit=10.0,
    )

    assert controller.previous_error is not None
    assert abs(controller.previous_error - 0.1) < 1e-12
