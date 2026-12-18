import pytest

from robotgym import RoboGym
from robotgym.fake_robot import FakeRobotServer

# No fixed step rate, so tests run as fast as they can. Actions map straight to PWM (no deadzone), so tests can predict the PWM and the
# motion; tests of the deadzone turn it on themselves.
DIRECT = {"pwm_deadzone": 0, "control_hz": None}
# Test defaults: DIRECT, quick resets (short settle, no gyro calibration pause), and actions
# long enough to show their effect in their own observation.
FAST = {"action_duration": 0.1, "reset_settle_time": 0.05, "calibrate_gyro_on_reset": False, **DIRECT}


@pytest.fixture
def fake():
    with FakeRobotServer() as server:
        yield server


@pytest.fixture
def make_env(fake):
    """Factory for envs wired to the `fake` robot; closes them after the test."""
    envs = []

    def _make(**kwargs):
        env = RoboGym(**{**fake.env_kwargs(), **FAST, **kwargs})
        envs.append(env)
        return env

    yield _make
    for env in envs:
        env.close()
