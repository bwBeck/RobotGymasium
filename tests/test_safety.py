"""The safety layer: its checks on their own, then inside the env against the fake robot."""

import math
import re

import numpy as np
import pytest

from robotgym import RoboGym, SafetyConfig, SafetyLayer
from robotgym.fake_robot import FakeRobotServer, SimRobot

from .conftest import FAST


def _step(accel_x=0.0, yaw_deg_s=0.0, distance=2.0, robot_dt=0.2, **info):
    """An env step's (obs, info) with the values the checks read."""
    obs = {"accel": np.array([accel_x, 0.0, 0.0], np.float32),
           "delta_pose": np.array([0.0, 0.0, math.radians(yaw_deg_s) * robot_dt], np.float32),
           "distance": np.array([distance], np.float32),
           "robot_dt": np.array([robot_dt], np.float32)}
    info = {"imu_ok": True, "accel_raw": np.zeros(3), "robot_rebooted": False,
            "watchdog_stopped": False, **info}
    return obs, info


_MOTION_CHECKS = {"check_stall": True, "check_no_turn": True}  # off by default


def _check(prev, pwm, **step):
    layer = SafetyLayer(SafetyConfig(**_MOTION_CHECKS))
    return layer.check(prev, pwm, *_step(**step)), layer


# ------------------------------------------------------------------ stall

def test_stall_trips_when_a_big_pwm_change_brings_no_acceleration():
    trip, layer = _check((0, 0), (150, 150), accel_x=0.03)
    assert trip.trigger == "stall" and layer.tripped and "150" in trip.message


@pytest.mark.parametrize("prev, pwm, accel_x", [
    ((0, 0), (150, 150), 0.5),  # it did accelerate
    ((150, 150), (0, 0), -0.5),  # braking counts too
    ((0, 0), (100, 100), 0.06),  # a small change needs only a little: 0.001 * (100 - 50)
    ((0, 0), (50, 50), 0.0),  # changed by 50: not above b, not checked
    ((110, 110), (160, 160), 0.0),  # same at speed
    ((150, 150), (150, 150), 0.0),  # steady cruise, nothing changed
])
def test_stall_stays_quiet(prev, pwm, accel_x):
    trip, _ = _check(prev, pwm, accel_x=accel_x)
    assert trip is None


def test_stall_judges_the_change_in_forward_speed():
    # Forward speed follows the tracks' mean PWM, so one track counts half.
    assert _check((0, 0), (0, -120), accel_x=0.0)[0].trigger == "stall"  # reversing, right track only: 60
    assert _check((120, 120), (120, 0), accel_x=0.0)[0].trigger == "stall"  # one track stopped: 60
    # Curving (one track slowed by 51 = 25.5) and starting a spin (0) bring little or no
    # forward acceleration on a healthy robot: not a stall. The yaw shows they turned.
    assert _check((153, 153), (153, 102), accel_x=-0.2, yaw_deg_s=-8.0)[0] is None
    assert _check((0, 0), (150, -150), accel_x=0.0, yaw_deg_s=-40.0)[0] is None


@pytest.mark.parametrize("prev, pwm, accel_x, trips", [
    ((0, 0), (150, 150), 0.09, True), ((0, 0), (150, 150), 0.11, False),  # needs 0.1
    ((0, 0), (250, 250), 0.19, True), ((0, 0), (250, 250), 0.21, False),  # bigger change: 0.2
    ((250, 250), (0, 0), -0.19, True), ((250, 250), (0, 0), -0.21, False),  # braking: mirrored
    ((0, 0), (-250, -250), -0.19, True), ((0, 0), (-250, -250), 0.21, False),  # either sign
])
def test_stall_needs_more_acceleration_the_bigger_the_change(prev, pwm, accel_x, trips):
    trip, _ = _check(prev, pwm, accel_x=accel_x)
    assert (trip is not None and trip.trigger == "stall") == trips, trip


def test_motion_checks_are_off_by_default():
    layer = SafetyLayer()
    assert layer.check((0, 0), (150, 150), *_step(accel_x=0.0)) is None  # would be a stall
    assert layer.check((0, 0), (200, -200), *_step(yaw_deg_s=0.0)) is None  # would be no turn


def test_stall_line():
    config = SafetyConfig()  # n = 0.001, b = 50
    assert config.stall_min_accel(50) is None and config.stall_min_accel(-50) is None
    assert config.stall_min_accel(150) == pytest.approx(0.1)
    assert config.stall_min_accel(-250) == pytest.approx(0.2)
    assert SafetyConfig(stall_slope=-0.002).stall_min_accel(150) == pytest.approx(0.2)  # |n (...)|
    assert SafetyConfig(stall_offset=100).stall_min_accel(150) == pytest.approx(0.05)


def test_stall_is_checked_at_any_speed_once_the_change_is_above_b():
    # Both tracks under pwm_threshold (which only gates the no-turn check): still checked.
    assert _check((0, 0), (80, 80), accel_x=0.0)[0].trigger == "stall"  # needs 0.03


def test_stall_counts_from_rest_after_the_robots_hold_timeout_stopped_it():
    trip, _ = _check((150, 150), (150, 150), accel_x=0.0, watchdog_stopped=True)
    assert trip.trigger == "stall"


# --------------------------------------------------------------- no turn

def test_no_turn_trips_when_unequal_tracks_bring_no_yaw():
    trip, _ = _check((150, 110), (150, 110), yaw_deg_s=0.3)
    assert trip.trigger == "no_turn" and "+40" in trip.message


@pytest.mark.parametrize("pwm, yaw", [
    ((150, 110), 15.0),  # it turned
    ((150, 110), -15.0),  # either direction
    ((150, 120), 0.0),  # differ by 30: not above 30
    ((90, 30), 0.0),  # neither above 100
])
def test_no_turn_stays_quiet(pwm, yaw):
    assert _check(pwm, pwm, yaw_deg_s=yaw)[0] is None


def test_motion_checks_skip_steps_they_cant_judge():
    for info in ({"imu_ok": False}, {"accel_raw": None}, {"robot_rebooted": True}):
        assert _check((0, 0), (200, 50), **info)[0] is None, info
    assert _check((0, 0), (200, 50), robot_dt=0.0)[0] is None


# --------------------------------------------------------------- obstacle

def test_obstacle_trips_only_while_driving_forward():
    assert _check((60, 60), (60, 60), distance=0.12)[0].trigger == "obstacle"
    assert _check((60, 60), (60, 60), distance=0.16)[0] is None
    assert _check((-60, -60), (-60, -60), distance=0.05)[0] is None  # backing away
    assert _check((0, 0), (0, 0), distance=0.05)[0] is None  # parked
    assert _check((-80, 80), (-80, 80), distance=0.05, yaw_deg_s=30)[0] is None  # spinning away


def test_forward_command_is_refused_near_an_obstacle():
    layer = SafetyLayer()
    assert layer.command((-80, -80), 0.10) == (-80, -80)  # reversing is fine
    assert layer.command((80, 80), None) == (80, 80)  # no echo: nothing in range
    assert layer.command((80, 80), 0.10) == (0, 0)
    assert layer.trip.trigger == "obstacle" and "refused" in layer.trip.message


# ------------------------------------------------------------------ latch

def test_a_trip_latches_until_cleared():
    trip, layer = _check((0, 0), (150, 150), accel_x=0.0)
    assert layer.command((-200, 200), 3.0) == (0, 0)  # everything held at zero
    assert layer.check((0, 0), (0, 0), *_step(distance=0.01)) is None  # no second trip
    assert layer.trip is trip  # the first reason stays
    layer.clear()
    assert not layer.tripped and layer.command((-200, 200), 3.0) == (-200, 200)


def test_thresholds_come_from_the_config():
    layer = SafetyLayer(SafetyConfig(min_distance=0.5, stall_slope=0.01, **_MOTION_CHECKS))
    assert layer.command((50, 50), 0.4) == (0, 0)
    layer.clear()
    trip = layer.check((0, 0), (150, 150), *_step(accel_x=0.5))  # the default line needs 0.1
    assert trip.trigger == "stall" and "needs ±1.00" in trip.message


# --------------------------------------------------------- in the env

@pytest.fixture
def robot_env(request):
    """An env with the safety layer on, against a fake robot built from ``SimRobot(**param)``."""
    robot_class, kwargs = getattr(request, "param", (SimRobot, {}))
    with FakeRobotServer(robot=robot_class(**kwargs)) as fake:
        env = RoboGym(**fake.env_kwargs(), **FAST, camera="none")
        env.safety.config = SafetyConfig(**_MOTION_CHECKS)  # no recovery: these tests check the latch
        try:
            yield env, fake.robot
        finally:
            env.close()


def _last_command(robot) -> str:
    return [s for s in robot.received if s.startswith("A,")][-1]


def test_on_by_default_with_the_manual_control_config(make_env):
    env = make_env(camera="none")
    _, info = env.reset()
    assert env.safety.config == SafetyConfig(recover=True) and info["safety_trip"] is None


@pytest.mark.parametrize("robot_env", [(SimRobot, {"start": (2.55, 1.5, 0.0)})], indirect=True)
def test_obstacle_stops_the_robot_at_once_and_latches(robot_env):
    env, robot = robot_env  # 0.36 m from the wall, facing it
    _, info = env.reset()
    assert info["safety_trip"] is None
    for _ in range(20):
        obs, _, _, _, info = env.step_tracks([0.4, 0.4])
        if info["safety_trip"] is not None:
            break
    assert info["safety_trip"].trigger == "obstacle" and obs["distance"][0] < 0.15
    assert info["pwm"] == (102, 102)  # this step still drove...
    assert re.fullmatch(r"A,\d+,0,0,0", _last_command(robot))  # ...and the env stopped it right after
    assert robot.cmd == [0, 0]

    obs, _, _, _, info = env.step_tracks([1.0, -1.0])  # latched: nothing moves
    assert info["pwm"] == (0, 0) and info["safety_trip"].trigger == "obstacle"
    env.reset()
    assert env.safety.tripped  # a reset doesn't clear it

    env.safety.clear()
    _, _, _, _, info = env.step_tracks([0.4, 0.4])  # forward into the wall: refused before moving
    assert info["pwm"] == (0, 0) and "refused" in info["safety_trip"].message
    env.safety.clear()
    obs, _, _, _, info = env.step_tracks([-0.4, -0.4])  # backing away is allowed
    assert info["pwm"] == (-102, -102) and info["safety_trip"] is None


@pytest.mark.parametrize("robot_env", [(SimRobot, {"start": (0.12, 1.5, 0.0)})], indirect=True)
def test_stall_when_reversing_into_a_wall(robot_env):
    env, robot = robot_env  # back against the wall: reversing goes nowhere
    env.reset()
    obs, _, _, _, info = env.step_tracks([-0.6, -0.6])
    assert info["safety_trip"].trigger == "stall" and abs(obs["accel"][0]) < 0.1
    assert robot.cmd == [0, 0]


class _SlippingTracks(SimRobot):
    SKID = 0.0  # the tracks spin but the robot never rotates


@pytest.mark.parametrize("robot_env", [(_SlippingTracks, {})], indirect=True)
def test_no_turn_when_the_robot_does_not_rotate(robot_env):
    env, robot = robot_env
    env.reset()
    _, _, _, _, info = env.step_tracks([0.6, 0.6])  # straight: accelerates fine
    assert info["safety_trip"] is None
    _, _, _, _, info = env.step_tracks([0.6, 0.45])  # 153 vs 115: should turn, doesn't
    assert info["safety_trip"].trigger == "no_turn"
    assert robot.cmd == [0, 0]


def test_normal_driving_does_not_trip(robot_env):
    env, _ = robot_env  # the default arena: 1.4 m of room ahead
    env.reset()
    # Speed up, curve right, straighten out, stop.
    plan = [[0.6, 0.6]] * 3 + [[0.6, 0.4]] * 3 + [[0.6, 0.6]] * 2 + [[0.0, 0.0]] * 2
    for action in plan:
        _, _, _, _, info = env.step_tracks(action)
        assert info["safety_trip"] is None, (action, info["safety_trip"])


def test_safety_judges_the_pwm_the_robot_gets_not_the_action():
    # 0.05 m from the wall, facing it. Deadzone 120, as the env default.
    with FakeRobotServer(robot=SimRobot(start=(2.86, 1.5, 0.0))) as fake:
        env = RoboGym(**{**fake.env_kwargs(), **FAST, "camera": "none", "pwm_deadzone": 120})
        env.safety.config.recover = False
        try:
            env.reset()
            seen = []  # every PWM pair the safety layer was asked about
            command, check = env.safety.command, env.safety.check
            env.safety.command = lambda pwm, distance: seen.append(("command", pwm)) or command(pwm, distance)
            env.safety.check = lambda prev, pwm, obs, info: seen.append(("check", prev, pwm)) or check(
                prev, pwm, obs, info)

            # Forward into the wall, but the PWM is in the deadzone: the robot gets nothing,
            # so there's nothing to refuse.
            for _ in range(2):
                _, _, _, _, info = env.step_tracks([0.4, 0.4])
                assert info["pwm"] == (0, 0) and info["pwm_target"] == (102, 102)
                assert info["safety_trip"] is None
            assert seen == [("command", (0, 0)), ("check", (0, 0), (0, 0))] * 2
            # 153: now the robot would drive forward into the wall. Refused.
            _, _, _, _, info = env.step_tracks([0.6, 0.6])
            assert seen[-2:] == [("command", (153, 153)), ("check", (0, 0), (0, 0))]  # 0 was sent
            assert info["pwm"] == (0, 0) and "refused" in info["safety_trip"].message
            assert fake.robot.cmd == [0, 0]

            env.safety.clear()
            _, _, _, _, info = env.step_tracks([-1.0, -1.0])
            assert info["pwm"] == (-255, -255) and info["safety_trip"] is None
            assert seen[-2:] == [("command", (-255, -255)), ("check", (0, 0), (-255, -255))]
        finally:
            env.close()


@pytest.mark.parametrize("recover", [False, True])
def test_the_tripping_step_gets_the_safety_penalty(recover):
    with FakeRobotServer(robot=SimRobot(start=(2.55, 1.5, 0.0))) as fake:  # 0.36 m from the wall
        env = RoboGym(**{**fake.env_kwargs(), **FAST, "camera": "none"}, reward_fn=lambda *_: 0.5)
        env.safety.config.recover = recover
        try:
            env.reset()
            rewards, penalized = [], []
            done = []
            for _ in range(20):
                _, reward, terminated, _, info = env.step_tracks([0.4, 0.4])
                rewards.append(reward)
                penalized.append(info["safety_penalized"])
                done.append(terminated)
                if info["safety_trip"] is not None:
                    break
            assert rewards[-1] == -1.0 and penalized[-1] and set(rewards[:-1]) == {0.5}
            assert not any(penalized[:-1])
            assert done[-1] and not any(done[:-1])  # the trip ends the episode
            _, reward, terminated, _, info = env.step_tracks([-0.4, -0.4])  # latched (or recovered): no new trip
            assert reward == 0.5 and not info["safety_penalized"] and not terminated
        finally:
            env.close()


def test_safety_penalty_and_termination_can_be_turned_off():
    with FakeRobotServer(robot=SimRobot(start=(2.86, 1.5, 0.0))) as fake:  # 0.05 m from the wall
        env = RoboGym(**{**fake.env_kwargs(), **FAST, "camera": "none"}, reward_fn=lambda *_: 0.5,
                      safety_penalty=None, safety_terminates=False)
        try:
            env.reset()
            _, reward, terminated, _, info = env.step_tracks([0.6, 0.6])  # refused: a trip
            assert info["safety_trip"] is not None and reward == 0.5 and not info["safety_penalized"]
            assert not terminated
        finally:
            env.close()


def test_obstacle_stop_works_at_the_default_step_rate():
    with FakeRobotServer(robot=SimRobot(start=(1.9, 1.5, 0.0))) as fake:  # about 1 m of room
        env = RoboGym(**{**fake.env_kwargs(), **FAST, "camera": "none", "control_hz": 10, "action_duration": 0.0})
        env.safety.config.recover = False
        try:
            env.reset()
            for _ in range(80):
                _, _, _, _, info = env.step_tracks([0.6, 0.6])
                if info["safety_trip"] is not None:
                    break
            assert info["safety_trip"].trigger == "obstacle" and fake.robot.cmd == [0, 0]
        finally:
            env.close()


# ------------------------------------------------------------- recovery

@pytest.mark.parametrize("last_drive, expected", [((150, 150), -175), ((200, 100), -175), ((150, -150), -175),
                                                  ((0, 0), -175), ((-150, -150), 175), ((-200, 50), 175)])
def test_recovery_backs_off_against_the_last_driving_direction(last_drive, expected):
    layer = SafetyLayer(SafetyConfig(recover=True))
    pwm, seconds, _ = layer.recovery_plan(last_drive, np.random.default_rng(0))
    assert pwm == (expected, expected) and seconds == 0.5


def test_recovery_turns_by_random_angles_within_90_degrees_both_ways():
    layer = SafetyLayer(SafetyConfig(recover=True))
    rng = np.random.default_rng(1)
    angles = [layer.recovery_plan((150, 150), rng)[2] for _ in range(200)]
    assert all(-90 <= a <= 90 for a in angles)
    assert min(angles) < -60 and max(angles) > 60  # spread over the whole range


def test_recovery_settings_come_from_the_config():
    layer = SafetyLayer(SafetyConfig(recover=True, recover_reverse_pwm=200, recover_reverse_time=0.8,
                                     recover_max_turn=30))
    pwm, seconds, angle = layer.recovery_plan((100, 100), np.random.default_rng(2))
    assert pwm == (-200, -200) and seconds == 0.8 and -30 <= angle <= 30


def _recovering_env(fake, **config):
    env = RoboGym(**fake.env_kwargs(), **FAST, camera="none")
    env.safety.config = SafetyConfig(recover=True, **config)
    return env


def test_recovery_backs_away_turns_and_rearms():
    with FakeRobotServer(robot=SimRobot(start=(2.55, 1.5, 0.0))) as fake:  # 0.36 m from the wall, facing it
        env = _recovering_env(fake)
        try:
            env.reset(seed=3)
            for _ in range(20):
                obs, _, _, _, info = env.step_tracks([0.4, 0.4])
                if info["safety_trip"] is not None:
                    break
            assert info["safety_trip"].trigger == "obstacle"
            rec = info["safety_recovery"]
            assert rec["reverse"] == ((-175, -175), 0.5)
            assert -90 <= rec["turn_target"] <= 90
            assert rec["turned"] == pytest.approx(rec["turn_target"], rel=0.2, abs=3)  # first turn: model rate
            sent = [s for s in fake.robot.received if s.startswith("A,")]
            assert any(re.fullmatch(r"A,\d+,-175,-175,500", s) for s in sent)
            assert re.fullmatch(r"A,\d+,0,0,0", sent[-1]) and fake.robot.cmd == [0, 0]
            assert not env.safety.tripped  # re-armed

            obs, _, _, _, info = env.step_tracks([0.0, 0.0])  # the next obs covers the recovery
            assert info["safety_trip"] is None and info["safety_recovery"] is None
            assert obs["distance"][0] > 0.15
            assert math.degrees(obs["delta_pose"][2]) == pytest.approx(rec["turned"], abs=3)
        finally:
            env.close()


def test_recovery_turns_by_the_measured_angle_and_learns_the_rate():
    with FakeRobotServer(robot=SimRobot()) as fake:
        env = _recovering_env(fake)
        try:
            env.reset()
            results = []
            for angle in [-45.0, 80.0, -80.0, 30.0, -60.0, 15.0]:
                env.safety.recovery_plan = lambda last_drive, rng, a=angle: ((-175, -175), 0.1, a)
                env.safety._latch("stall", "test")
                theta0 = env.last_state.theta
                turned = env._recover()["turned"]
                env.step_tracks([0.0, 0.0])
                assert math.degrees(env.last_state.theta - theta0) == pytest.approx(turned, abs=1)
                results.append((angle, turned))
            # The first turn relies on the motor model's rate, which ignores track slip: the
            # sim robot turns ~13 % slower. Every later one uses the rate learned from the last.
            (angle, turned), *learned = results
            assert turned == pytest.approx(angle, rel=0.2)
            for angle, turned in learned:
                assert turned == pytest.approx(angle, abs=4), results
        finally:
            env.close()


def test_recovery_backs_off_forwards_after_reversing_into_a_wall():
    with FakeRobotServer(robot=SimRobot(start=(0.12, 1.5, 0.0))) as fake:  # back against the wall
        env = _recovering_env(fake, **_MOTION_CHECKS)
        try:
            env.reset()
            _, _, _, _, info = env.step_tracks([-0.6, -0.6])
            assert info["safety_trip"].trigger == "stall"
            assert info["safety_recovery"]["reverse"] == ((175, 175), 0.5)
        finally:
            env.close()
