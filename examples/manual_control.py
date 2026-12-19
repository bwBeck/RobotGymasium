"""Drive the robot by hand through the RoboGym env, with a live camera feed.

    python examples/manual_control.py           # the real robot (PC on its "ELEGOO-xxxx" WiFi)
    python examples/manual_control.py --fake    # simulated robot, no hardware
    python examples/manual_control.py --policy  # drive with the RL policy's action instead

Three levers set the same two track speeds:
  * the joystick: up/down = forward/reverse, left/right = turn (both tracks at once);
  * the "left" and "right" levers: one track each. They also show what each track is
    getting from the joystick, and the joystick follows them.
Let go of a lever and it springs back, which stops the robot - the joystick stops both
tracks, a side lever its own track. Tick "Hold levers" to make them stay where you leave
them, e.g. to drive tank-style with the two side levers. The STOP button or Space always
stops; Esc, closing the window or Ctrl+C in the terminal stops the robot and quits.

The env turns the levers into PWM like any agent's actions: a PWM below 120 is sent as 0
(``--pwm-deadzone``). The side levers' labels show the PWM the robot actually got in the latest step.

The env's safety layer is always on, with recovery. When it trips
(a stall, a turn that doesn't happen, an obstacle ahead) the env backs out by itself: it
drives at 175 PWM for 0.5 s against the way it was going, turns by a random angle between
-90 and +90 degrees, stops and re-arms. The levers centre and the panel under them turns amber for a few seconds with
the reason and the moves.

The window shows the live camera feed, the image the agent receives in its observation,
and the values of the latest observation. A second window (also opened by the "Plots"
button) plots the PWM sent to each track and the accelerometer over the last 20 s, and
scatters each accelerometer axis against the PWM and against the change in PWM since the
previous step (ΔPWM), and the gyro's yaw rate against the left - right PWM difference
(and their changes), one dot per env step. The env runs in a background thread that steps
at the env's rate (``--control-hz``, 10 by default) with whatever the levers say, so the window never
waits for the robot.

``--policy`` drives the way an RL policy does: the joystick only covers its top half,
and its knob is sent through ``env.step`` as the policy's action. The magnitude is the
knob's distance from the centre (scaled by the max speed) and theta its angle: straight
up = 0, fully left = +90 degrees (spin left on the spot), fully right = -90. Each snaps to
the nearest of the action's 7 levels, the magnitude never above the max speed. The robot can't reverse, just as a policy can't. The side levers only show the
track speeds the env makes of that action.

The "Resolution" button above the camera feed changes the camera's streaming resolution. The
line under the feed shows what that does to the WiFi link: the stream's frame rate and
data rate, and the env's step rate and latency, over the last 10 s at that resolution. Each
resolution's result is also printed in the terminal when you switch away from it or quit.

Needs tkinter, which comes with Python (Debian/Ubuntu: sudo apt install python3-tk).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import logging
import math
import signal
import textwrap
import threading
import time
import tkinter as tk
from collections import deque
from dataclasses import dataclass, field
from tkinter import ttk

import numpy as np
from PIL import Image

from robotgym import RoboGym, RobotConnectionError, SafetyConfig, SafetyTrip
from robotgym.camera import FRAMESIZES
from robotgym.env import MAGNITUDES
from robotgym.fake_robot import FakeRobotServer

logger = logging.getLogger("manual_control")

CAMERA_BOX = (640, 480)  # the live feed is scaled to fit this (width, height)
OBS_ZOOM = 2  # the agent's image is shown enlarged, nearest-neighbour
UI_PERIOD_MS = 40  # window refresh, ~25 fps
UI_STALE_S = 1.0  # the env thread stops the robot if the window stops refreshing
RETRY_S = 2.0  # wait between connection attempts
RECOVERED_SHOW_S = 4.0  # how long the latch panel reports a safety recovery
RATE_WINDOW_S = 10.0  # the link rates cover this long...
RATE_SETTLE_S = 1.0  # ...starting this long after a resolution change (old frames drain)
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def arcade_mix(x: float, y: float) -> tuple[float, float]:
    """Lever position (x = right, y = forward, each -1..1) -> (left, right) track speeds.

    Straight up drives forward, straight right spins clockwise on the spot, diagonals
    pivot around one track. Every [left, right] action is reachable.
    """
    left, right = y + x, y - x
    scale = max(1.0, abs(left), abs(right))
    return left / scale, right / scale


def joystick_to_action(x: float, y: float) -> tuple[float, float]:
    """Knob position in the top half (x = right, y = forward >= 0) -> (magnitude, theta),
    which :func:`policy_action` snaps to an env action: magnitude = distance from the centre (0..1), theta = the
    knob's angle from straight ahead [rad], fully left = +pi/2 and fully right = -pi/2
    (theta > 0 turns left, see RoboGym.action_to_tracks)."""
    y = max(y, 0.0)
    magnitude = min(math.hypot(x, y), 1.0)
    if magnitude == 0.0:
        return 0.0, 0.0
    return magnitude, -math.atan2(x, y) + 0.0  # + 0.0: no -0.0 straight ahead


def policy_action(magnitude: float, theta: float, max_speed: float) -> np.ndarray:
    """The env action (two indices) nearest to the joystick's (magnitude, theta), with the
    magnitude scaled by ``max_speed`` and never above it."""
    action = RoboGym.nearest_action(magnitude * max_speed, theta)
    fastest = np.flatnonzero(MAGNITUDES <= max_speed + 1e-6)[-1]
    action[0] = min(action[0], fastest)
    return action


def to_photo(master: tk.Misc, rgb: np.ndarray) -> tk.PhotoImage:
    """uint8 RGB array -> Tk image, through an in-memory PPM (no PIL.ImageTk needed)."""
    height, width = rgb.shape[:2]
    data = b"P6 %d %d 255 " % (width, height) + np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    return tk.PhotoImage(master=master, width=width, height=height, data=data, format="PPM")


@dataclass
class StepResult:
    obs: dict
    info: dict
    action: np.ndarray
    count: int  # increments with every step and reset
    rate: float  # steps per second, smoothed
    stamp: float = field(default_factory=time.monotonic)  # when the step finished


def _two_lines(text: str) -> str:
    """Wraps the flags under each other; always two lines, so the window keeps its height."""
    lines = textwrap.wrap(text, 65)[:2]
    return ("\n" + " " * 11).join(lines + [""] * (2 - len(lines)))


def format_readout(r: StepResult, policy: bool = False) -> str:
    o, i = r.obs, r.info
    if policy:
        magnitude, theta = RoboGym.action_values(r.action)
    dx, dy, dth = (float(v) for v in o["delta_pose"])
    turns_l, turns_r = (float(v) for v in i["motor_turns"])
    ax, ay, az = (float(v) for v in o["accel"])
    x, y, th = (float(v) for v in i["pose"])
    pwm_l, pwm_r = i.get("pwm", (0, 0))
    target_l, target_r = i.get("pwm_target", (0, 0))
    age = i.get("image_age")
    flags = [name for name, on in (
        ("SAFETY STOP", i.get("safety_trip") is not None and i.get("safety_recovery") is None),
        ("SAFETY RECOVERY", i.get("safety_recovery") is not None),
        ("IMU NOT OK", not i["imu_ok"]),
        ("watchdog stop", i["watchdog_stopped"]),
        ("ROBOT REBOOTED", i["robot_rebooted"]),
        ("no distance reading", not i["distance_valid"]),
        ("image stale", i.get("image_stale", False)),
        ("LOW BATTERY", 3.0 < i["battery_v"] < 7.0),
    ) if on]
    return "\n".join([
        f"distance   {float(o['distance'][0]):5.2f} m     battery {i['battery_v']:5.2f} V"
        + (f"     image age {age:.2f} s" if age is not None else ""),
        f"delta_pose dx {dx:+.4f} m   dy {dy:+.4f} m   dtheta {dth:+.4f} rad",
        f"turns      left {turns_l:+.3f}   right {turns_r:+.3f}   (estimated)",
        f"accel      x {ax:+.2f}   y {ay:+.2f}   z {az:+.2f} m/s^2   (mean over the step)",
        f"dt         {i['dt']:.3f} s   robot_dt {float(o['robot_dt'][0]):.3f} s"
        f"   latency {i.get('latency', 0.0):.3f} s",
        f"pose       x {x:+.3f} m   y {y:+.3f} m   theta {th:+.3f} rad   (since reset)",
        (f"action     [{r.action[0]}, {r.action[1]}]   magnitude {magnitude:.2f}"
         f"   theta {math.degrees(theta):+.0f} deg   {r.rate:.1f} steps/s"
         if policy else
         f"action     left {r.action[0]:+.2f}   right {r.action[1]:+.2f}   {r.rate:.1f} steps/s"),
        f"PWM        sent {pwm_l:+d} / {pwm_r:+d}   target {target_l:+d} / {target_r:+d}"
        "   (target: before the deadzone)",
        "flags      " + _two_lines(", ".join(flags) if flags else "-"),
    ])


def framesize_label(index: int | None) -> str:
    return "%dx%d" % FRAMESIZES[index] if index in FRAMESIZES else "camera default"


class LinkRates:
    """Camera stream and env step rates over the last ``RATE_WINDOW_S``. ``restart()`` on a
    resolution change, so that a result only covers one resolution."""

    def __init__(self):
        self.restart(settle=0.0)

    def restart(self, settle: float = RATE_SETTLE_S) -> None:
        self._from = time.monotonic() + settle
        self._samples: deque[tuple[float, int, int, int]] = deque()  # (time, frames, bytes, steps)
        self._latencies: deque[tuple[float, float]] = deque()

    def sample(self, now: float, frames: int, size: int, steps: int) -> None:
        """Running totals at ``now``: frames and bytes received, env steps done."""
        if now < self._from:
            return
        if self._samples and frames < self._samples[-1][1]:  # the stream was reopened
            self.restart(settle=0.0)
        self._samples.append((now, frames, size, steps))
        for values in (self._samples, self._latencies):
            while values and now - values[0][0] > RATE_WINDOW_S:
                values.popleft()

    def add_latency(self, now: float, latency: float) -> None:
        if now >= self._from:
            self._latencies.append((now, latency))

    def text(self) -> str | None:
        """The rates, or None until there is a second of data."""
        if not self._samples or self._samples[-1][0] - self._samples[0][0] < 1.0:
            return None
        (t0, frames0, size0, steps0), (t1, frames1, size1, steps1) = self._samples[0], self._samples[-1]
        seconds, frames, size = t1 - t0, frames1 - frames0, size1 - size0
        text = (f"stream {frames / seconds:.1f} fps, {size / seconds / 1000:.0f} kB/s, "
                f"{size / frames / 1000 if frames else 0.0:.1f} kB/frame | "
                f"env {(steps1 - steps0) / seconds:.1f} steps/s")
        if self._latencies:
            values = [latency * 1000 for _, latency in self._latencies]
            text += f", latency {sum(values) / len(values):.0f} ms (max {max(values):.0f})"
        return text


class Shared:
    """What the window and the env thread exchange. Every access holds the lock."""

    def __init__(self, max_speed: float, policy: bool = False):
        self._lock = threading.Lock()
        self.policy = policy  # True: the command is the joystick's (magnitude, theta)
        self._command = (0.0, 0.0)  # that, or [left, right] from the levers, -1..1; before max speed
        self._max_speed = max_speed
        self._ui_alive = time.monotonic()
        self._reset_requested = False
        self._result: StepResult | None = None
        self._status = ("starting...", False)
        self._safety_trip: SafetyTrip | None = None  # the env's latched trip, as last seen
        self._safety_clear_requested = False
        self._recovery: tuple[SafetyTrip, dict] | None = None  # the latest (trip, recovery) the env backed out of
        # Every step, for the plots: (time, pwm_left, pwm_right, accel_x, accel_y, accel_z,
        # yaw_rate) - yaw rate in deg/s, counter-clockwise positive
        self._history: deque[tuple[float, ...]] = deque(maxlen=5000)

    def set_command(self, left: float, right: float) -> None:
        with self._lock:
            self._command = (left, right)

    def set_max_speed(self, speed: float) -> None:
        with self._lock:
            self._max_speed = speed

    def touch(self) -> None:
        """Called on every window refresh."""
        with self._lock:
            self._ui_alive = time.monotonic()

    def action(self) -> np.ndarray:
        """The levers as track speeds, or with ``policy`` as an env action (two indices);
        zero if the window has stopped refreshing. The max speed scales the speeds, or only
        the magnitude."""
        with self._lock:
            command, speed, alive = self._command, self._max_speed, self._ui_alive
        if time.monotonic() - alive > UI_STALE_S:
            return self.stop_action()
        if self.policy:
            return policy_action(*command, speed)
        return np.array(command, dtype=np.float32) * speed

    def stop_action(self) -> np.ndarray:
        """What :meth:`action` returns to stand still."""
        return RoboGym.nearest_action(0.0, 0.0) if self.policy else np.zeros(2, dtype=np.float32)

    def request_reset(self) -> None:
        with self._lock:
            self._reset_requested = True

    def take_reset_request(self) -> bool:
        with self._lock:
            requested, self._reset_requested = self._reset_requested, False
        return requested

    def request_safety_clear(self) -> None:
        with self._lock:
            self._safety_clear_requested = True

    def safety_clear_requested(self) -> bool:
        with self._lock:
            return self._safety_clear_requested

    def safety_cleared(self) -> None:
        """The env thread cleared the latch. One update, so the window never sees the
        request gone while the old trip is still there."""
        with self._lock:
            self._safety_clear_requested = False
            self._safety_trip = None

    def safety(self) -> tuple[SafetyTrip | None, bool]:
        """(latched trip or None, clear requested but not done yet)."""
        with self._lock:
            return self._safety_trip, self._safety_clear_requested

    def recovery(self) -> tuple[SafetyTrip, dict] | None:
        """The latest safety recovery as (trip, info["safety_recovery"]), or None if there was none yet. A
        new one is a new tuple."""
        with self._lock:
            return self._recovery

    def publish(self, result: StepResult) -> None:
        pwm_left, pwm_right = result.info.get("pwm", (0, 0))  # resets send no PWM
        accel = result.obs.get("accel", (0.0, 0.0, 0.0))
        # The gyro's mean output over the step: measured heading change / step duration.
        dtheta = float(result.obs["delta_pose"][2])
        robot_dt = float(result.obs["robot_dt"][0])
        yaw_rate = math.degrees(dtheta / robot_dt) if robot_dt > 0 else 0.0
        row = (result.stamp, float(pwm_left), float(pwm_right), *(float(a) for a in accel), yaw_rate)
        with self._lock:
            self._result = result
            self._history.append(row)
            if result.info.get("safety_recovery") is not None:  # the env backed out and re-armed
                self._recovery = (result.info["safety_trip"], result.info["safety_recovery"])
                self._safety_trip = None
            elif "safety_trip" in result.info:  # absent without a safety layer
                self._safety_trip = result.info["safety_trip"]

    def history(self) -> list[tuple[float, ...]]:
        with self._lock:
            return list(self._history)

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()

    def latest(self) -> StepResult | None:
        with self._lock:
            return self._result

    def set_status(self, text: str, error: bool = False) -> None:
        with self._lock:
            self._status = (text, error)

    def status(self) -> tuple[str, bool]:
        with self._lock:
            return self._status


class EnvRunner(threading.Thread):
    """Owns the env: resets it, then steps it with the lever position until stopped."""

    def __init__(self, env: RoboGym, shared: Shared):
        super().__init__(name="env-runner", daemon=True)
        self.env = env
        self.shared = shared
        self.stop_event = threading.Event()
        self._count = 0

    def run(self) -> None:
        try:
            while not self.stop_event.is_set():
                self._clear_safety_if_requested()  # also while the robot is unreachable
                try:
                    self._session()
                except RobotConnectionError as exc:
                    logger.warning("%s", exc)
                    first_line = str(exc).splitlines()[0]
                    self.shared.set_status(f"{first_line} - retrying in {RETRY_S:.0f} s", error=True)
                    self.stop_event.wait(RETRY_S)
        except Exception as exc:  # a bug: show it in the window instead of dying silently
            logger.exception("env thread crashed")
            self.shared.set_status(f"env thread crashed: {exc!r}", error=True)
        finally:
            self.env.close()  # stops the robot

    def _session(self) -> None:
        self.shared.set_status("connecting to the robot...")
        self._reset()
        self.shared.set_status("connected")
        last, rate = time.monotonic(), 0.0
        while not self.stop_event.is_set():
            if self.shared.take_reset_request():
                self._reset()
                last = time.monotonic()
                continue
            self._clear_safety_if_requested()
            action = self.shared.action()
            step = self.env.step if self.shared.policy else self.env.step_tracks
            obs, _, terminated, truncated, info = step(action)
            now = time.monotonic()
            step_rate = 1.0 / max(now - last, 1e-6)
            rate = step_rate if rate == 0.0 else 0.8 * rate + 0.2 * step_rate
            last = now
            self._publish(obs, info, action, rate)
            if terminated or truncated:
                self._reset()

    def _clear_safety_if_requested(self) -> None:
        """The latch is cleared here, on the thread that steps the env, as SafetyLayer requires."""
        if self.shared.safety_clear_requested():
            if self.env.safety is not None:
                self.env.safety.clear()
            self.shared.safety_cleared()

    def _reset(self) -> None:
        obs, info = self.env.reset()
        self._publish(obs, info, self.shared.stop_action(), 0.0)

    def _publish(self, obs: dict, info: dict, action: np.ndarray, rate: float) -> None:
        self._count += 1
        self.shared.publish(StepResult(obs, info, action, self._count, rate))


LEVER_IDLE, LEVER_ACTIVE = "#2f6fd6", "#5b93f2"


class Joystick(tk.Canvas):
    """Joystick-style lever: ``on_move(x, y)`` (x = right, y = forward, each -1..1) while
    dragged, ``on_release()`` when let go. The app decides what a release does."""

    def __init__(self, master: tk.Misc, size: int, on_move, on_release, bg: str | None = None,
                 top_half: bool = False):
        super().__init__(master, width=size, height=size, highlightthickness=0, bg=bg)
        self.top_half = top_half  # the knob stays at y >= 0: forward only, as a policy drives
        self.on_move = on_move
        self.on_release = on_release
        self.position = (0.0, 0.0)  # where the knob is drawn
        self.k = 20  # knob radius
        self.c = size / 2
        self.r = size / 2 - self.k - 19  # travel of the knob's centre; keeps clear of the labels
        c, r = self.c, self.r
        if top_half:
            self.create_arc(c - r, c - r, c + r, c + r, start=0, extent=180, style="pieslice",
                            fill="#eef1f5", outline="#9aa5b1", width=2)
            for deg in (-60, -30, 30, 60):  # rays every 30 degrees of steering angle
                a = math.radians(deg)
                self.create_line(c, c, c + r * math.sin(a), c - r * math.cos(a), fill="#dde3ea")
            self.create_line(c, c, c, c - r, fill="#c8d0d8")
            labels = (("FWD", c, 9), ("L", 9, c), ("R", size - 9, c),
                      ("magnitude = distance,  theta = angle", c, c + 22))
        else:
            self.create_oval(c - r, c - r, c + r, c + r, fill="#eef1f5", outline="#9aa5b1", width=2)
            self.create_line(c - r, c, c + r, c, fill="#c8d0d8")
            self.create_line(c, c - r, c, c + r, fill="#c8d0d8")
            labels = (("FWD", c, 9), ("REV", c, size - 9), ("L", 9, c), ("R", size - 9, c))
        for text, x, y in labels:
            bold = text in ("FWD", "REV", "L", "R")
            self.create_text(x, y, text=text, fill="#5f6b7a",
                             font=("TkDefaultFont", 9, "bold") if bold else ("TkDefaultFont", 8))
        self.stem = self.create_line(c, c, c, c, fill="#7b8794", width=7, capstyle="round")
        self.knob = self.create_oval(0, 0, 0, 0, fill=LEVER_IDLE, outline="#1d4f9e", width=2)
        self.show(0.0, 0.0)
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", lambda _e: self.release())

    def set(self, x: float, y: float) -> None:
        """As if dragged to (x, y)."""
        self.show(x, y)
        self.on_move(x, y)

    def release(self) -> None:
        """As if let go."""
        self.itemconfigure(self.knob, fill=LEVER_IDLE)
        self.on_release()

    def show(self, x: float, y: float) -> None:
        """Draws the knob at (x, y) without reporting a move."""
        c, r, k = self.c, self.r, self.k
        px, py = c + x * r, c - y * r
        self.coords(self.stem, c, c, px, py)
        self.coords(self.knob, px - k, py - k, px + k, py + k)
        self.position = (x, y)

    def _press(self, event) -> None:
        self.itemconfigure(self.knob, fill=LEVER_ACTIVE)
        self._drag(event)

    def _drag(self, event) -> None:
        dx, dy = event.x - self.c, event.y - self.c
        if self.top_half:
            dy = min(dy, 0.0)  # screen y grows downwards: the bottom half pins to the centre line
        dist = math.hypot(dx, dy)
        if dist > self.r:
            dx, dy = dx * self.r / dist, dy * self.r / dist
        self.set(dx / self.r, -dy / self.r)


class TrackLever(tk.Canvas):
    """Vertical lever for one track, up = forward: ``on_move(value)`` (-1..1) while
    dragged, ``on_release()`` when let go. It also displays the track's command, whichever
    lever set it, labelled with the PWM the robot actually got in the latest step."""

    SNAP = 0.05  # this close to the middle counts as exactly 0: that track stopped

    def __init__(self, master: tk.Misc, name: str, height: int, on_move, on_release,
                 bg: str | None = None):
        super().__init__(master, width=58, height=height, highlightthickness=0, bg=bg)
        self.on_move = on_move
        self.on_release = on_release
        self.cx = 29
        self.top, self.bottom = 28, height - 28
        self.mid = (self.top + self.bottom) / 2
        self.half = (self.bottom - self.top) / 2
        cx = self.cx
        self.create_text(cx, 11, text=name, fill="#3c4650", font=("TkDefaultFont", 9, "bold"))
        self.create_rectangle(cx - 7, self.top, cx + 7, self.bottom, fill="#eef1f5", outline="#9aa5b1")
        self.bar = self.create_rectangle(cx - 6, self.mid, cx + 6, self.mid, fill="#3aa757", outline="")
        self.create_line(cx - 13, self.mid, cx + 13, self.mid, fill="#5f6b7a")
        self.handle = self.create_rectangle(0, 0, 0, 0, fill=LEVER_IDLE, outline="#1d4f9e", width=2)
        self.value_text = self.create_text(cx, height - 11, text="+0", fill="#3c4650",
                                           font=("TkFixedFont", 9))
        self.show(0.0, 0)
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<ButtonRelease-1>", lambda _e: self.release())

    def set(self, value: float) -> None:
        """As if dragged to ``value``."""
        self.on_move(value)

    def release(self) -> None:
        """As if let go."""
        self.itemconfigure(self.handle, fill=LEVER_IDLE)
        self.on_release()

    def show(self, value: float, pwm: int) -> None:
        """Draws the lever at ``value``, labelled with the ``pwm`` the robot got."""
        cx, y = self.cx, self.mid - value * self.half
        self.coords(self.bar, cx - 6, min(y, self.mid), cx + 6, max(y, self.mid))
        self.itemconfigure(self.bar, fill="#3aa757" if value >= 0 else "#e8833a")
        self.coords(self.handle, cx - 17, y - 7, cx + 17, y + 7)
        self.itemconfigure(self.value_text, text=f"{pwm:+d}")

    def _press(self, event) -> None:
        self.itemconfigure(self.handle, fill=LEVER_ACTIVE)
        self._drag(event)

    def _drag(self, event) -> None:
        value = max(-1.0, min(1.0, (self.mid - event.y) / self.half))
        self.set(0.0 if abs(value) < self.SNAP else value)


class SafetyLatch(tk.Frame):
    """The env's safety layer: quiet while armed; once it trips, a red latch with the reason
    and a "Clear" button. Every state has the same size, so the window never resizes."""

    RED, RED_DARK, GREEN, GREY, AMBER = "#d93025", "#b3261e", "#1e8e3e", "#5f6b7a", "#e37400"

    def __init__(self, master: tk.Misc, on_clear, bg: str, wrap: int = 320):
        """``wrap``: the reason's line width [px] until the panel knows its own width."""
        super().__init__(master, padx=8, pady=5, highlightthickness=1)
        self.bg = bg
        self.title = tk.Label(self, anchor="w", font=("TkDefaultFont", 10, "bold"))
        self.button = tk.Button(self, text="Clear", width=9, command=on_clear, takefocus=False,
                                font=("TkDefaultFont", 9, "bold"), pady=1)
        self.detail = tk.Label(self, anchor="nw", justify="left", height=2, wraplength=wrap,
                               font=("TkDefaultFont", 9))
        self.title.grid(row=0, column=0, sticky="w")
        self.button.grid(row=0, column=1, sticky="e", padx=(8, 0))
        self.detail.grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 0))
        self.columnconfigure(0, weight=1)
        # Wrap the reason at the panel's width, which the widgets around it decide.
        self.bind("<Configure>", lambda e: self.detail.configure(wraplength=max(wrap, e.width - 20)))

    def show_off(self) -> None:
        self._paint(False, "Safety layer off", "The env has no safety layer (--no-safety): only you and "
                    "the robot's hold timeout stop it.", self.GREY, "Clear", enabled=False)

    def show_armed(self, config: SafetyConfig) -> None:
        action = "Backs the robot out" if config.recover else "Stops the robot"
        self._paint(False, "\u25cf Safety armed" + (" (recovery on)" if config.recover else ""),
                    f"{action} on a stall, a turn that doesn't happen, or an obstacle "
                    f"closer than {config.min_distance:.2f} m ahead.", self.GREEN, "Clear", enabled=False)

    def show_recovered(self, trip: SafetyTrip, recovery: dict) -> None:
        (pwm, _), seconds = recovery["reverse"]
        way = "back" if pwm < 0 else "forward"
        turned = recovery["turned"]
        side = "left" if turned > 0 else "right"  # counter-clockwise positive
        self._paint(False, "\u21ba Safety recovery - re-armed",
                    f"{trip.message}. Drove {way} at {abs(pwm)} PWM for {seconds:.1f} s, turned "
                    f"{side} {abs(turned):.0f}\u00b0 (target {recovery['turn_target']:+.0f}\u00b0).",
                    self.AMBER, "Clear", enabled=False)

    def show_tripped(self, trip: SafetyTrip, clearing: bool) -> None:
        self._paint(True, "SAFETY STOP - robot held stopped", trip.message, "white",
                    "Clearing\u2026" if clearing else "Clear", enabled=not clearing)

    @property
    def latched(self) -> bool:
        return self.cget("bg") == self.RED

    def _paint(self, red: bool, title: str, detail: str, title_fg: str, button: str, enabled: bool) -> None:
        bg = self.RED if red else self.bg
        self.configure(bg=bg, highlightbackground=self.RED_DARK if red else "#c8d0d8")
        self.title.configure(text=title, bg=bg, fg=title_fg)
        self.detail.configure(text=detail, bg=bg, fg="white" if red else self.GREY)
        self.button.configure(text=button, state="normal" if enabled else "disabled",
                              bg="white" if red else self.bg, fg=self.RED_DARK,
                              activebackground="#fde8e7", activeforeground=self.RED_DARK,
                              disabledforeground=_blend(self.RED, 0.45) if red else "#a0a8b0",
                              highlightbackground=bg)


PLOT_COLORS = {"left": "#2f6fd6", "right": "#e8833a", "x": "#d93025", "y": "#1e8e3e", "z": "#8e44ad",
               "yaw": "#00897b", "fwd": "#3c4650"}
# Distinct shapes keep coinciding points visible (e.g. left = right PWM when driving straight).
PLOT_MARKERS = {"left": "dot", "right": "ring", "x": "dot", "y": "square", "z": "ring", "yaw": "dot",
                "fwd": "dot"}
ZONE_FILL, ZONE_EDGE = "#fde3e1", "#d93025"  # the safety layer's trip zone
_MARKER_LAYER = {"square": 0, "dot": 1, "ring": 2}  # big filled first, rings on top


def nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    """Round tick values (1, 2 or 5 x 10^k apart) covering [lo, hi]."""
    span = hi - lo
    if span <= 0:
        return [lo]
    magnitude = 10.0 ** math.floor(math.log10(span / target))
    step = next(m * magnitude for m in (1, 2, 5, 10) if span / (m * magnitude) <= target)
    k = math.ceil(lo / step - 1e-9)
    ticks = []
    while k * step <= hi + 1e-9 * step:
        ticks.append(k * step + 0.0)  # integer multiples: no accumulated rounding; +0.0 kills -0
        k += 1
    return ticks


def _tick_labels(ticks: list[float]) -> list[str]:
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 1.0
    decimals = max(0, -math.floor(math.log10(step) + 1e-9))
    return [f"{t:.{decimals}f}" for t in ticks]


def _blend(color: str, amount: float) -> str:
    """Mixes a #rrggbb colour with white."""
    rgb = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(round(c + (255 - c) * amount) for c in rgb)


def stall_zone(config: SafetyConfig, reach: float = 1e4) -> list[list[tuple[float, float]]]:
    """The stall check's trip zone in the (forward ΔPWM, accel x) plane, as two polygons:
    wedges opening from ΔPWM = ±b between accel x = ±n (|ΔPWM| - b). A step plotted inside
    them trips the safety layer. ``reach`` puts the far edge beyond any axis."""
    b, edge = config.stall_offset, config.stall_min_accel(reach)
    return [[(b, 0.0), (reach, edge), (reach, -edge)], [(-b, 0.0), (-reach, edge), (-reach, -edge)]]


def no_turn_zone(config: SafetyConfig, reach: float = 1e4) -> list[list[tuple[float, float]]]:
    """The no-turn check's trip zone in the (PWM left - right, yaw rate) plane, as two
    bands: |left - right| > ``turn_pwm_diff`` with |yaw rate| < ``min_yaw_rate``. The check
    only applies while a track's |PWM| is above ``pwm_threshold``, which this plane can't
    show: a step inside the bands trips only then."""
    d, m = config.turn_pwm_diff, config.min_yaw_rate
    return [[(d, -m), (reach, -m), (reach, m), (d, m)], [(-d, -m), (-d, m), (-reach, m), (-reach, -m)]]


def _clip_polygon(points, box):
    """The part of a polygon inside the box (x0, y0, x1, y1), Sutherland-Hodgman style."""
    x0, y0, x1, y1 = box

    def at_x(x):
        return lambda p, q: (x, p[1] + (q[1] - p[1]) * (x - p[0]) / (q[0] - p[0]))

    def at_y(y):
        return lambda p, q: (p[0] + (q[0] - p[0]) * (y - p[1]) / (q[1] - p[1]), y)

    for inside, cross in ((lambda p: p[0] >= x0, at_x(x0)), (lambda p: p[0] <= x1, at_x(x1)),
                          (lambda p: p[1] >= y0, at_y(y0)), (lambda p: p[1] <= y1, at_y(y1))):
        clipped = []
        for i, p in enumerate(points):
            q = points[i - 1]  # the previous vertex: each edge q -> p
            if inside(p):
                if not inside(q):
                    clipped.append(cross(q, p))
                clipped.append(p)
            elif inside(q):
                clipped.append(cross(q, p))
        points = clipped
    return points


class Plot(tk.Canvas):
    """A small live plot: auto-scaled axes with round ticks and one marker per point,
    optionally joined by a faint line, over optional shaded zones (polygons in data
    coordinates, ``zones``). Cheap enough to redraw at the step rate."""

    LEFT, RIGHT, TOP, BOTTOM = 52, 12, 26, 34

    def __init__(self, master: tk.Misc, width: int, height: int, title: str, xlabel: str,
                 ylabel: str, series: list[tuple[str, str, str]], *, xlim=None, ylim=None,
                 min_span: float = 1.0, join: bool = False):
        super().__init__(master, width=width, height=height, bg="white", highlightthickness=1,
                         highlightbackground="#c8d0d8")
        self.series = series  # [(name, colour, marker)], marker: "dot", "square" or "ring"
        self.xlim, self.ylim, self.min_span, self.join = xlim, ylim, min_span, join
        self.box = (self.LEFT, self.TOP, width - self.RIGHT, height - self.BOTTOM)
        x0, y0, x1, y1 = self.box
        self.create_text(x0, 13, text=title, anchor="w", fill="#1f2933", font=("TkDefaultFont", 9, "bold"))
        x = x1
        for name, color, marker in reversed(series):  # legend, right-aligned
            label = self.create_text(x, 13, text=name, anchor="e", fill="#3c4650", font=("TkDefaultFont", 8))
            x = self.bbox(label)[0] - 8
            self._marker(x, 13, color, marker, tags=())
            x -= 10
        self.create_text((x0 + x1) / 2, height - 7, text=xlabel, fill="#5f6b7a", font=("TkDefaultFont", 8))
        self.create_text(11, (y0 + y1) / 2, text=ylabel, angle=90, fill="#5f6b7a", font=("TkDefaultFont", 8))
        self.zones: list[list[tuple[float, float]]] = []
        self.redraw({})

    def redraw(self, data: dict, xlim=None) -> None:
        """Redraws axes and points. ``data`` maps a series name to (xs, ys)."""
        self.delete("dyn")
        xlim = xlim or self.xlim or self._limits([v[0] for v in data.values()])
        ylim = self.ylim or self._limits([v[1] for v in data.values()])
        x0, y0, x1, y1 = self.box
        sx = (x1 - x0) / (xlim[1] - xlim[0])
        sy = (y1 - y0) / (ylim[1] - ylim[0])
        small = ("TkDefaultFont", 8)
        for zone in self.zones:  # under everything else; the axes don't scale to them
            pixels = [(x0 + (zx - xlim[0]) * sx, y1 - (zy - ylim[0]) * sy) for zx, zy in zone]
            clipped = _clip_polygon(pixels, self.box)
            if len(clipped) >= 3:
                self.create_polygon(*[c for p in clipped for c in p], fill=ZONE_FILL, outline=ZONE_EDGE,
                                    tags=("dyn", "zone"))
        ticks = nice_ticks(*xlim)
        for v, text in zip(ticks, _tick_labels(ticks)):
            px = x0 + (v - xlim[0]) * sx
            self.create_line(px, y0, px, y1, fill="#eef1f5", tags="dyn")
            self.create_text(px, y1 + 9, text=text, fill="#5f6b7a", font=small, tags="dyn")
        ticks = nice_ticks(*ylim)
        for v, text in zip(ticks, _tick_labels(ticks)):
            py = y1 - (v - ylim[0]) * sy
            self.create_line(x0, py, x1, py, fill="#eef1f5", tags="dyn")
            self.create_text(x0 - 4, py, text=text, anchor="e", fill="#5f6b7a", font=small, tags="dyn")
        if ylim[0] < 0 < ylim[1]:
            py = y1 + ylim[0] * sy
            self.create_line(x0, py, x1, py, fill="#9aa5b1", tags="dyn")
        self.create_rectangle(x0, y0, x1, y1, outline="#9aa5b1", tags="dyn")
        for name, color, marker in sorted(self.series, key=lambda s: _MARKER_LAYER[s[2]]):
            if name not in data:
                continue
            xs = np.clip(x0 + (np.asarray(data[name][0], float) - xlim[0]) * sx, x0, x1)
            ys = np.clip(y1 - (np.asarray(data[name][1], float) - ylim[0]) * sy, y0, y1)
            if self.join and len(xs) > 1:
                self.create_line(*np.column_stack((xs, ys)).ravel().tolist(),
                                 fill=_blend(color, 0.6), tags="dyn")
            for px, py in zip(xs.tolist(), ys.tolist()):
                self._marker(px, py, color, marker, tags=("dyn", "point"))

    def _marker(self, x: float, y: float, color: str, marker: str, tags) -> None:
        if marker == "ring":
            self.create_oval(x - 4, y - 4, x + 4, y + 4, outline=color, width=1.5, tags=tags)
        elif marker == "square":
            self.create_rectangle(x - 3, y - 3, x + 3, y + 3, fill=color, outline="", tags=tags)
        else:
            self.create_oval(x - 2.5, y - 2.5, x + 2.5, y + 2.5, fill=color, outline="", tags=tags)

    def _limits(self, arrays) -> tuple[float, float]:
        values = np.concatenate([np.asarray(a, float) for a in arrays]) if arrays else np.empty(0)
        values = values[np.isfinite(values)]
        lo = min(float(values.min()), 0.0) if values.size else 0.0  # keep 0 in view
        hi = max(float(values.max()), 0.0) if values.size else 0.0
        if hi - lo < self.min_span:
            mid = (hi + lo) / 2
            lo, hi = mid - self.min_span / 2, mid + self.min_span / 2
        pad = 0.08 * (hi - lo)
        return lo - pad, hi + pad


class PlotWindow:
    """Second window: the PWM sent and the accelerometer over a rolling time window; each
    accelerometer axis against the PWM of both tracks and against the change in PWM since
    the previous step; and, for turning, the gyro's yaw rate against the left - right PWM
    difference and its change against the change in that difference.

    Accel x is plotted against the forward ΔPWM (the mean of both tracks' changes), the
    value the safety layer's stall check judges; with ``safety`` given, its trip zone is
    shaded there, and the no-turn check's in the yaw rate vs PWM L-R plot."""

    MAX_STEP_GAP_S = 1.0  # a longer gap (pause, reconnect, reset) has no meaningful PWM change

    def __init__(self, root: tk.Tk, seconds: float, on_close, on_clear, safety: SafetyConfig | None = None):
        self.seconds = seconds
        self.safety = safety
        self.window = tk.Toplevel(root)
        self.window.title("RoboGym plots - PWM and accelerometer")
        self.window.resizable(False, False)
        self.window.protocol("WM_DELETE_WINDOW", on_close)
        frame = ttk.Frame(self.window, padding=8)
        frame.grid(row=0, column=0)
        tracks = [(name, PLOT_COLORS[name], PLOT_MARKERS[name]) for name in ("left", "right")]
        axes = [(name, PLOT_COLORS[name], PLOT_MARKERS[name]) for name in "xyz"]
        yaw = [("yaw", PLOT_COLORS["yaw"], PLOT_MARKERS["yaw"])]
        # Four rows sized to fit a 768-pixel-high screen; the 4th column is for turning.
        self.pwm_plot = Plot(frame, 1040, 140, "Motor PWM sent", "time (s)", "PWM", tracks,
                             ylim=(-275, 275), join=True)
        self.accel_plot = Plot(frame, 1040, 140, "Accelerometer (mean over each step, robot frame)",
                               "time (s)", "m/s²", axes, join=True)
        self.scatters = [Plot(frame, 254, 180, f"accel {a} vs PWM", "PWM", f"accel {a} (m/s²)",
                              tracks, xlim=(-275, 275)) for a in "xyz"]
        forward = [("fwd", PLOT_COLORS["fwd"], PLOT_MARKERS["fwd"])]
        self.change_scatters = [Plot(frame, 254, 180, f"accel {a} vs ΔPWM",
                                     "forward ΔPWM (mean of both tracks)" if a == "x"
                                     else "ΔPWM since the previous step", f"accel {a} (m/s²)",
                                     forward if a == "x" else tracks, xlim=(-540, 540)) for a in "xyz"]
        if safety is not None:
            self.change_scatters[0].zones = stall_zone(safety)
        # Counter-clockwise yaw is positive, so it comes with right > left: a falling slope.
        self.turn_scatter = Plot(frame, 254, 180, "yaw rate vs PWM L-R", "PWM left - right",
                                 "yaw rate (deg/s)", yaw, xlim=(-540, 540), min_span=10.0)
        if safety is not None:
            self.turn_scatter.zones = no_turn_zone(safety)
        self.turn_change_scatter = Plot(frame, 254, 180, "Δyaw rate vs Δ(L-R)", "Δ(PWM left - right)",
                                        "Δyaw rate (deg/s)", yaw, xlim=(-1080, 1080), min_span=10.0)
        self.pwm_plot.grid(row=0, column=0, columnspan=4)
        self.accel_plot.grid(row=1, column=0, columnspan=4, pady=(5, 0))
        for row, plots in ((2, [*self.scatters, self.turn_scatter]),
                           (3, [*self.change_scatters, self.turn_change_scatter])):
            for i, plot in enumerate(plots):
                plot.grid(row=row, column=i, padx=(0 if i == 0 else 6, 0), pady=(5, 0))
        controls = ttk.Frame(frame)
        controls.grid(row=4, column=0, columnspan=4, sticky="w", pady=(5, 0))
        ttk.Button(controls, text="Clear", command=on_clear, takefocus=False).pack(side="left")
        self.info = tk.StringVar()
        ttk.Label(controls, textvariable=self.info, foreground="#5f6b7a").pack(side="left", padx=10)
        self.window.after(300, lambda: self._place_beside(root))

    def redraw(self, history, now: float) -> None:
        """``history`` rows: (time, pwm_left, pwm_right, accel_x, accel_y, accel_z, yaw_rate)."""
        everything = np.array(history, dtype=float).reshape(-1, 7)
        # Changes since the previous step (PWM left, PWM right, yaw rate). A PWM change
        # takes effect at the start of a step, so it pairs with that step's response.
        # Undefined for the first step and after a gap (pause, reconnect, reset).
        change = np.full((len(everything), 3), np.nan)
        change[1:] = np.diff(everything[:, [1, 2, 6]], axis=0)
        change[1:][np.diff(everything[:, 0]) > self.MAX_STEP_GAP_S] = np.nan

        recent = now - everything[:, 0] <= self.seconds
        rows, change = everything[recent], change[recent]
        t = rows[:, 0] - now
        pwm_l, pwm_r, ax, ay, az, yaw = rows[:, 1:].T
        window = (-self.seconds, 0.0)
        self.pwm_plot.redraw({"left": (t, pwm_l), "right": (t, pwm_r)}, xlim=window)
        self.accel_plot.redraw({"x": (t, ax), "y": (t, ay), "z": (t, az)}, xlim=window)
        ok = ~np.isnan(change[:, 0])
        d_left, d_right, d_yaw = change[ok].T
        for accel, plot in zip((ax, ay, az), self.scatters):
            plot.redraw({"left": (pwm_l, accel), "right": (pwm_r, accel)})
        # Accel x against the forward change, as the stall check sees it.
        self.change_scatters[0].redraw({"fwd": ((d_left + d_right) / 2, ax[ok])})
        for accel, change_plot in zip((ay, az), self.change_scatters[1:]):
            change_plot.redraw({"left": (d_left, accel[ok]), "right": (d_right, accel[ok])})
        self.turn_scatter.redraw({"yaw": (pwm_l - pwm_r, yaw)})
        self.turn_change_scatter.redraw({"yaw": (d_left - d_right, d_yaw)})
        text = f"{len(rows)} steps in the last {self.seconds:.0f} s - one dot per env step"
        if self.safety is not None:
            c = self.safety
            text += (f"    red zone: stall trip, |accel x| < {c.stall_slope:g} (|forward ΔPWM| - "
                     f"{c.stall_offset:g}) once |forward ΔPWM| > {c.stall_offset:g}"
                     f"\n    red zone (yaw rate): no-turn trip, |yaw rate| < {c.min_yaw_rate:g} deg/s "
                     f"with |PWM L-R| > {c.turn_pwm_diff:g}, while a track's |PWM| > {c.pwm_threshold:g}")
        self.info.set(text)

    def _place_beside(self, root: tk.Tk) -> None:
        """Next to the main window if the screen has room; otherwise the window manager decides."""
        x = root.winfo_x() + root.winfo_width() + 10
        if x + self.window.winfo_width() <= root.winfo_screenwidth():
            self.window.geometry(f"+{x}+{root.winfo_y()}")


class ManualControlApp:
    """The window. Only this (main) thread touches Tk; the env lives in an EnvRunner."""

    def __init__(self, root: tk.Tk, env: RoboGym, max_speed: float = 0.6, show_plots: bool = True,
                 plot_seconds: float = 20.0, policy: bool = False):
        self.root = root
        self.env = env
        self.policy = policy  # the joystick sends the RL policy's action
        self.shared = Shared(max_speed, policy=policy)
        self.runner = EnvRunner(env, self.shared)
        self.closing = False
        self.steps_shown = 0
        self.camera_frames = 0
        self._camera_probe: np.ndarray | None = None
        self.rates = LinkRates()
        self._framesize_change: threading.Thread | None = None  # running, or done but not shown yet
        self._framesize_ok = False  # that change's outcome
        self._camera_photo: tk.PhotoImage | None = None
        self._obs_photo: tk.PhotoImage | None = None
        self._command = (0.0, 0.0)  # [left, right], -1..1: what all three levers show
        self._action = (0.0, 0.0)  # with policy: the (magnitude, theta) the joystick sets
        self._received = (0, 0)  # [left, right] PWM the robot got in the latest step
        self._max_speed = max_speed
        self._tick_error: str | None = None
        self._safety_trip: SafetyTrip | None = None  # the latched trip the window has seen
        self._latch_shown: tuple | None = None  # what the latch panel shows now
        self._recovery_seen: tuple | None = None  # the latest safety recovery the window has seen
        self._recovered_until = 0.0  # the panel reports that recovery until then
        self.plot_seconds = plot_seconds
        self.plots: PlotWindow | None = None
        self._plots_dirty = False
        self._plots_drawn_at = 0.0
        self._build(max_speed)
        if show_plots:
            self.open_plots()

    def open_plots(self) -> PlotWindow:
        """Opens the plot window, or brings it to the front if it is already open."""
        if self.plots is None:
            safety = self.env.safety.config if self.env.safety is not None else None
            self.plots = PlotWindow(self.root, self.plot_seconds, self._close_plots, self.clear_history,
                                    safety=safety)
            self._plots_dirty = True
        else:
            self.plots.window.deiconify()
            self.plots.window.lift()
        return self.plots

    def clear_history(self) -> None:
        self.shared.clear_history()
        self._plots_dirty = True

    def _close_plots(self) -> None:
        if self.plots is not None:
            self.plots.window.destroy()
            self.plots = None

    def start(self) -> None:
        self.runner.start()
        self._tick()

    def run(self) -> None:
        """start() and run the window until it closes. Ctrl+C quits cleanly too."""
        # Without this, Ctrl+C either escapes mainloop mid-step or gets swallowed by
        # Tk's callback wrapper. Instead: stop the robot and close like the window does.
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in previous:
            signal.signal(sig, lambda *_: self.root.after(0, self.quit))
        self.start()
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.quit()
        finally:  # the handlers reference this app; don't keep it (and Tk) alive
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def stop_robot(self) -> None:
        self.joystick.show(0.0, 0.0)
        if self.policy:
            self._set_action(0.0, 0.0)
        else:
            self._set_command(0.0, 0.0)

    def clear_safety(self) -> None:
        """The latch's "Clear" button: the env thread releases the latch before its next step."""
        self.shared.request_safety_clear()
        self._refresh_safety()  # shows "Clearing..." now, not on the next refresh

    def reset_odometry(self) -> None:
        self.stop_robot()
        self.shared.request_reset()

    def quit(self) -> None:
        if self.closing:
            return
        self.closing = True  # stops _tick, so nothing renders while the env closes
        if self._framesize_change is None:
            self._log_rates()
        self.shared.set_command(0.0, 0.0)
        self.status.set("stopping the robot...")
        self.root.update_idletasks()
        self.runner.stop_event.set()
        if self.runner.is_alive():
            self.runner.join(timeout=8.0)  # finishes its step, stops the robot, closes the env
        self.root.destroy()

    # ------------------------------------------------------------------ layout

    def _build(self, max_speed: float) -> None:
        root = self.root
        root.title("RoboGym manual control" + (" - policy action" if self.policy else ""))
        root.resizable(False, False)
        style = ttk.Style(root)
        if root.tk.call("tk", "windowingsystem") == "x11":
            style.theme_use("clam")
        bg = style.lookup("TFrame", "background") or None
        bold = ("TkDefaultFont", 10, "bold")

        main = ttk.Frame(root, padding=10)
        main.grid(row=0, column=0, sticky="nsew")

        # Left: live camera feed and the observation values.
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="n", padx=(0, 14))
        self.camera_title = tk.StringVar(value="Camera (live)")
        ttk.Label(left, textvariable=self.camera_title, font=bold).grid(row=0, column=0, sticky="w")
        self.resolution_text = tk.StringVar(value=f"Resolution: {framesize_label(self.env.camera_framesize)}")
        self.resolution_button = ttk.Menubutton(left, textvariable=self.resolution_text, takefocus=False)
        menu = tk.Menu(self.resolution_button, tearoff=False)
        for index in FRAMESIZES:
            menu.add_command(label=framesize_label(index),
                             command=lambda index=index: self.set_resolution(index))
        menu.bind("<space>", self._stop_from_menu)  # an open menu has the keyboard
        self.resolution_button["menu"] = menu
        self.resolution_button.grid(row=0, column=0, sticky="e")
        w, h = CAMERA_BOX
        self.camera_canvas = tk.Canvas(left, width=w, height=h, bg="black", highlightthickness=0)
        self.camera_canvas.grid(row=1, column=0, pady=(4, 8))
        self._camera_item = self.camera_canvas.create_image(w // 2, h // 2)
        self._camera_wait = self.camera_canvas.create_text(w // 2, h // 2, fill="#bbbbbb",
                                                           text="waiting for the camera...")
        # width=1 + "we": these texts fill the feed's width but never set it. Otherwise the
        # whole window would resize with every digit that comes and goes.
        self.rates_text = tk.StringVar(value="measuring...")
        ttk.Label(left, textvariable=self.rates_text, width=1).grid(row=2, column=0, sticky="we", pady=(0, 6))
        self.readout = tk.StringVar(value="waiting for the first observation...")
        ttk.Label(left, textvariable=self.readout, font="TkFixedFont", justify="left", width=1).grid(
            row=3, column=0, sticky="we")

        # Right: the agent's image and the controls.
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="n")
        oh, ow = self.env.image_shape
        ttk.Label(right, text=f"Agent observation ({ow}x{oh}, shown {OBS_ZOOM}x)", font=bold).grid(
            row=0, column=0, columnspan=2, sticky="w")
        self.obs_canvas = tk.Canvas(right, width=ow * OBS_ZOOM, height=oh * OBS_ZOOM, bg="black",
                                    highlightthickness=0)
        self.obs_canvas.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 10))
        self._obs_item = self.obs_canvas.create_image(ow * OBS_ZOOM // 2, oh * OBS_ZOOM // 2)

        self.hold = tk.BooleanVar(value=False)
        self.joystick = Joystick(right, size=240, on_move=self._on_joystick,
                                 on_release=self._on_joystick_release, bg=bg, top_half=self.policy)
        self.joystick.grid(row=2, column=0)
        tracks = ttk.Frame(right)
        tracks.grid(row=2, column=1, padx=(4, 0))
        self.left_lever = TrackLever(tracks, "left", 240, lambda v: self._on_track(0, v),
                                     lambda: self._on_track_release(0), bg=bg)
        self.right_lever = TrackLever(tracks, "right", 240, lambda v: self._on_track(1, v),
                                      lambda: self._on_track_release(1), bg=bg)
        self.left_lever.pack(side="left")
        self.right_lever.pack(side="left")

        self.latch = SafetyLatch(right, self.clear_safety, bg=bg or "#dcdad5")
        self.latch.grid(row=3, column=0, columnspan=2, sticky="we", pady=(8, 0))
        if self.env.safety is None:
            self.latch.show_off()
        else:
            self.latch.show_armed(self.env.safety.config)

        speed = ttk.Frame(right)
        speed.grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(speed, text="Max speed").pack(side="left")
        self.speed_text = tk.StringVar()
        scale = ttk.Scale(speed, from_=0.1, to=1.0, orient="horizontal", length=140,
                          command=self._on_speed, takefocus=False)
        scale.set(max_speed)
        scale.pack(side="left", padx=8)
        ttk.Label(speed, textvariable=self.speed_text, width=5).pack(side="left")
        ttk.Button(speed, text="Plots", command=self.open_plots, takefocus=False).pack(
            side="left", padx=(4, 0))
        self._on_speed(max_speed)

        buttons = ttk.Frame(right)
        buttons.grid(row=5, column=0, columnspan=2, sticky="w", pady=(10, 0))
        tk.Button(buttons, text="STOP", command=self.stop_robot, bg="#d93025", fg="white",
                  activebackground="#b3261e", activeforeground="white", font=bold, width=7,
                  takefocus=False).pack(side="left")
        ttk.Checkbutton(buttons, text="Hold levers", variable=self.hold, takefocus=False).pack(
            side="left", padx=12)
        ttk.Button(buttons, text="Reset odometry", command=self.reset_odometry, takefocus=False).pack(
            side="left")
        ttk.Label(right, foreground="#5f6b7a", justify="left",
                  text=("Joystick: the policy's action, 7 speeds x 7 angles.\n"
                        "Side levers: the track speeds it makes (display only).\n"
                        if self.policy else
                        "Joystick: drive and turn.  Side levers: one track each.\n")
                       + "Let go to stop.  Space = stop,  Esc = quit.").grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(10, 0))

        self.status = tk.StringVar(value="starting...")
        self.status_label = ttk.Label(root, textvariable=self.status, anchor="w", padding=(10, 3), width=1,
                                      relief="sunken")
        self.status_label.grid(row=1, column=0, sticky="we")

        root.bind("<space>", lambda _e: self.stop_robot())
        root.bind("<Escape>", lambda _e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)

    # ----------------------------------------------------------------- refresh

    # ------------------------------------------------------------------ levers

    def _on_joystick(self, x: float, y: float) -> None:
        if self.policy:
            self._set_action(*joystick_to_action(x, y))
        else:
            self._set_command(*arcade_mix(x, y))

    def _on_joystick_release(self) -> None:
        if not self.hold.get():
            self.stop_robot()

    def _on_track(self, index: int, value: float) -> None:
        if self.policy:
            return  # a policy can't set the tracks directly: the levers only show them
        command = list(self._command)
        command[index] = value
        left, right = command
        self.joystick.show((left - right) / 2, (left + right) / 2)  # same command, joystick view
        self._set_command(left, right)

    def _on_track_release(self, index: int) -> None:
        if not self.hold.get():
            self._on_track(index, 0.0)  # only this lever's track stops

    def _set_action(self, magnitude: float, theta: float) -> None:
        """Policy mode: sends (magnitude, theta); the side levers show the track speeds of
        the env action it snaps to."""
        self._action = (magnitude, theta)
        self.shared.set_command(magnitude, theta)
        self._command = tuple(float(v) for v in self.env.action_to_tracks(
            policy_action(magnitude, theta, self._max_speed)))
        self._draw_track_levers()

    def _set_command(self, left: float, right: float) -> None:
        self._command = (left, right)
        self.shared.set_command(left, right)
        self._draw_track_levers()

    def _draw_track_levers(self) -> None:
        for lever, value, pwm in zip((self.left_lever, self.right_lever), self._command, self._received):
            lever.show(value, pwm)

    def _on_speed(self, value) -> None:
        speed = float(value)
        self._max_speed = speed
        self.shared.set_max_speed(speed)
        self.speed_text.set(f"{speed:.0%}")
        if self.policy:
            self._set_action(*self._action)  # the max speed changes which action it snaps to
        else:
            self._draw_track_levers()

    def _tick(self) -> None:
        if self.closing:
            return
        try:
            self.shared.touch()
            self._refresh_camera()
            result = self.shared.latest()
            if result is not None and result.count != self.steps_shown:
                self.steps_shown = result.count
                self._show_observation(result)
                self._plots_dirty = True
            self._refresh_rates()
            self._refresh_safety()
            now = time.monotonic()
            # Redraw on new data, and once a second anyway so the time axis keeps rolling.
            if self.plots is not None and (self._plots_dirty or now - self._plots_drawn_at > 1.0):
                self.plots.redraw(self.shared.history(), now)
                self._plots_dirty = False
                self._plots_drawn_at = now
            text, error = self.shared.status()
            self._tick_error = None
        except Exception as exc:  # never let one bad refresh freeze the window
            text, error = f"window refresh failed: {exc!r} (details in the terminal)", True
            if repr(exc) != self._tick_error:  # log each new error once, not 25 times a second
                logger.exception("window refresh failed")
                self._tick_error = repr(exc)
        self.status.set(text)
        self.status_label.configure(foreground="#b3261e" if error else "")
        self.root.after(UI_PERIOD_MS, self._tick)

    def set_resolution(self, index: int) -> None:
        """Changes the camera's streaming resolution, in a thread: the ESP32 may take a while
        to answer, and the window must keep refreshing or the robot stops."""
        if self._framesize_change is not None:
            return  # one at a time
        self._log_rates()
        self.resolution_text.set(f"Resolution: switching to {framesize_label(index)}...")
        self.resolution_button.state(["disabled"])
        self._framesize_ok = False

        def change() -> None:
            self._framesize_ok = self.env.set_camera_framesize(index)

        self._framesize_change = threading.Thread(target=change, name="framesize", daemon=True)
        self._framesize_change.start()

    def _stop_from_menu(self, _event) -> str:
        self.stop_robot()
        return "break"  # Tk would also pick the highlighted entry

    def _refresh_rates(self) -> None:
        if self._framesize_change is not None:
            if self._framesize_change.is_alive():
                return
            self._framesize_change = None
            self.resolution_button.state(["!disabled"])
            self.resolution_text.set(f"Resolution: {framesize_label(self.env.camera_framesize)}"
                                     + ("" if self._framesize_ok else " (change failed)"))
            self.rates.restart()
        received = self.env.camera_received()
        if received is not None:
            self.rates.sample(time.monotonic(), *received, self.steps_shown)
        self.rates_text.set(self.rates.text() or "measuring...")

    def _log_rates(self) -> None:
        text = self.rates.text()
        if text is not None:
            logger.info("%s: %s", framesize_label(self.env.camera_framesize), text)

    def _refresh_safety(self) -> None:
        if self.env.safety is None:
            return  # the panel says "off" for good
        trip, clearing = self.shared.safety()
        recovery = self.shared.recovery()
        new_trip = trip is not None and trip is not self._safety_trip
        new_recovery = recovery is not None and recovery is not self._recovery_seen
        self._safety_trip, self._recovery_seen = trip, recovery
        # Centre the levers, so neither clearing the latch nor the end of a recovery drives
        # straight back into what tripped it.
        if new_trip or new_recovery:
            self.stop_robot()
        if new_recovery:
            self._recovered_until = time.monotonic() + RECOVERED_SHOW_S
        if trip is not None:
            shown = (trip, clearing)
        elif recovery is not None and time.monotonic() < self._recovered_until:
            shown = ("recovered", recovery)
        else:
            shown = (None, False)
        if shown != self._latch_shown:
            self._latch_shown = shown
            if trip is not None:
                self.latch.show_tripped(trip, clearing)
            elif shown[0] == "recovered":
                self.latch.show_recovered(*recovery)
            else:
                self.latch.show_armed(self.env.safety.config)

    def _refresh_camera(self) -> None:
        frame = self.env.render()  # newest full-size frame; safe while the runner steps
        if frame is None:
            return
        probe = frame[::32, ::32]
        if (self._camera_probe is not None and probe.shape == self._camera_probe.shape
                and np.array_equal(probe, self._camera_probe)):
            return  # no new frame since the last refresh
        self._camera_probe = probe.copy()
        h, w = frame.shape[:2]
        scale = min(CAMERA_BOX[0] / w, CAMERA_BOX[1] / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        if size != (w, h):
            frame = np.asarray(Image.fromarray(frame).resize(size, _BILINEAR))
        self._camera_photo = to_photo(self.root, frame)
        self.camera_canvas.itemconfigure(self._camera_item, image=self._camera_photo)
        self.camera_canvas.itemconfigure(self._camera_wait, state="hidden")
        self.camera_frames += 1
        self.camera_title.set(f"Camera (live, {w}x{h})")

    def _show_observation(self, result: StepResult) -> None:
        image = result.obs.get("image")
        if image is not None:
            zoomed = np.repeat(np.repeat(image, OBS_ZOOM, axis=0), OBS_ZOOM, axis=1)
            self._obs_photo = to_photo(self.root, zoomed)
            self.obs_canvas.itemconfigure(self._obs_item, image=self._obs_photo)
        self.readout.set(format_readout(result, policy=self.policy))
        info = result.info
        if "latency" in info:  # resets have none
            self.rates.add_latency(result.stamp, info["latency"])
        # A trip's step drove, but the env stopped the robot right after: it's getting 0 now.
        tripped = info.get("safety_trip") is not None
        self._received = (0, 0) if tripped else tuple(info.get("pwm", (0, 0)))  # resets send none
        self._draw_track_levers()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fake", action="store_true", help="drive the simulated robot instead")
    parser.add_argument("--host", default="192.168.4.1")
    parser.add_argument("--max-speed", type=float, default=0.6, help="initial speed limit, 0.1-1 (default 0.6)")
    parser.add_argument("--min-pwm", type=int, default=0,
                        help="PWM for the smallest lever movement; ~40 (the motor deadband) makes "
                             "small movements drive instead of doing nothing")
    parser.add_argument("--control-hz", type=float, default=None,
                        help="env steps per second (env default 10; 0 = as fast as the robot answers)")
    parser.add_argument("--action-duration", type=float, default=None,
                        help="seconds an action runs before the robot measures its reply (env default 0)")
    parser.add_argument("--pwm-deadzone", type=int, default=None,
                        help="track PWM below this is sent as 0 (env default 120; 0 = off)")
    parser.add_argument("--policy", action="store_true",
                        help="drive with the RL policy's action: a top-half joystick sends "
                             "one of 7 speeds x 7 angles through env.step (forward only)")
    parser.add_argument("--no-plots", action="store_true",
                        help="don't open the plot window at start (the Plots button still does)")
    parser.add_argument("--plot-seconds", type=float, default=20.0,
                        help="how many seconds the plots show (default 20)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        root = tk.Tk()
    except tk.TclError as exc:
        parser.exit(1, f"cannot open a window: {exc}\n")
    max_speed = min(max(args.max_speed, 0.1), 1.0)
    # A safety trip doesn't end the "episode": the env would reset (odometry, a 1 s pause) each time.
    env_kwargs = {"render_mode": "rgb_array", "min_pwm": args.min_pwm, "safety_terminates": False}
    if args.control_hz is not None:
        env_kwargs["control_hz"] = args.control_hz or None
    if args.action_duration is not None:
        env_kwargs["action_duration"] = args.action_duration
    if args.pwm_deadzone is not None:
        env_kwargs["pwm_deadzone"] = args.pwm_deadzone
    app_kwargs = {"max_speed": max_speed, "show_plots": not args.no_plots,
                  "plot_seconds": max(args.plot_seconds, 1.0), "policy": args.policy}
    with contextlib.ExitStack() as stack:
        if args.fake:
            fake = stack.enter_context(FakeRobotServer())
            env = RoboGym(**fake.env_kwargs(), **env_kwargs)
        else:
            env = RoboGym(host=args.host, **env_kwargs)
        app = ManualControlApp(root, env, **app_kwargs)
        app.run()
        # Free Tk now, on the main thread. Tcl aborts the whole process if the garbage
        # collector happens to free its interpreter on another thread (e.g. the fake
        # robot's, still running here); pausing automatic collection rules that out.
        gc.disable()
        del app, env, root
        gc.collect()
        gc.enable()


if __name__ == "__main__":
    main()
