"""Runs arduino/KalmanAccelTest/KalmanAccelTest.ino - compiled for this PC against the Arduino
stand-ins in tests/native - against a simulated MPU6050 on a tilted robot that drives and
spins (tests/native/kalman_main.cpp), and checks that the filter removes gravity: linear
acceleration 0 at rest, the robot's real acceleration while driving.
"""

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SKETCH = ROOT / "arduino" / "KalmanAccelTest" / "KalmanAccelTest.ino"
NATIVE = ROOT / "tests" / "native"
LINE = re.compile(r"^ *(\d+) +([+-]\d+) +([+-]\d+) \|" + r" *([+-] *\d+) *([+-] *\d+) *([+-] *\d+) \|" * 3
                  + r" (\w+)$")


@pytest.fixture(scope="module")
def sketch(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    exe = tmp_path_factory.mktemp("native") / "kalman_native"
    subprocess.run(
        [compiler, "-std=gnu++17", "-O1", "-Wall", "-Wextra", "-Werror", "-I", str(NATIVE / "shim"),
         "-x", "c++", str(SKETCH), "-x", "none", str(NATIVE / "kalman_main.cpp"), "-o", str(exe)],
        check=True,
    )
    return exe


def run(sketch, commands="", seconds=4.0, tilt="slope"):
    """The sketch's lines as dicts, its full output, and the true linear acceleration of
    each line's 0.1 s (the simulator's, averaged like the sketch averages its output)."""
    proc = subprocess.run([str(sketch), commands, str(seconds), tilt], capture_output=True,
                          text=True, timeout=60, check=True)
    out = proc.stdout.replace("\r\n", "\n")
    truth = np.array([[float(v) for v in line.split()[1:]] for line in proc.stderr.splitlines()
                      if line.startswith("TRUTH")])
    rows = []
    for line in out.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        num = [int(v.replace(" ", "")) for v in m.groups()[:12]]
        t = num[0]
        window = truth[(truth[:, 0] > t - 100) & (truth[:, 0] <= t)]
        rows.append({"t": t, "pwm": tuple(num[1:3]), "raw": np.array(num[3:6]), "grav": np.array(num[6:9]),
                     "lin": np.array(num[9:12]), "state": m.group(13),
                     "truth": window[:, 1:].mean(axis=0) if len(window) else np.zeros(3)})
    return rows, out


@pytest.mark.parametrize("tilt", ["level", "slope"])
def test_linear_acceleration_reads_zero_at_rest(sketch, tilt):
    rows, out = run(sketch, tilt=tilt)
    assert "gravity" in out and "CALIBRATION FAILED" not in out
    still = [r for r in rows if r["state"] == "STILL"]
    assert len(still) >= 25
    for r in still:
        assert np.all(np.abs(r["lin"]) <= 40), r
        assert np.linalg.norm(r["grav"]) == pytest.approx(9807, abs=300)
    raw_x = np.mean([r["raw"][0] for r in still])
    if tilt == "slope":  # the 6 deg slope puts ~1 m/s^2 of gravity on x: all of it removed
        assert raw_x < -800
    else:
        assert abs(raw_x) < 250  # just the sensor's offset, removed too


def test_driving_shows_the_robots_acceleration_and_keeps_gravity(sketch):
    rows, _ = run(sketch, "2:w", seconds=4.0)
    before = np.mean([r["grav"] for r in rows if r["state"] == "STILL" and r["t"] < 2000], axis=0)
    driving = [r for r in rows if r["state"] == "DRIVING"]
    assert 8 <= len(driving) <= 11 and all(r["pwm"] == (150, 150) for r in driving)  # 1 s, then it stops
    # The speed-up: linear x follows the true acceleration (the vibration averages out).
    start = driving[:3]
    assert np.mean([r["truth"][0] for r in start]) > 300
    assert np.mean([r["lin"][0] for r in start]) == pytest.approx(np.mean([r["truth"][0] for r in start]),
                                                                  rel=0.35)
    for r in driving:  # gravity barely moves while the accelerometer is busy with the drive
        assert np.linalg.norm(r["grav"] - before) < 250, r


def test_back_to_zero_after_driving_and_spinning(sketch):
    rows, _ = run(sketch, "2:w;4.5:a;7:s", seconds=9.5)
    stops = [b["t"] for a, b in zip(rows, rows[1:]) if a["pwm"] != (0, 0) and b["pwm"] == (0, 0)]
    assert len(stops) == 3
    spins = [r for r in rows if r["pwm"] == (-150, 150)]
    assert spins  # the spin turned gravity in sensor axes (the robot is on a slope)
    assert abs(spins[0]["grav"][0] - spins[-1]["grav"][0]) > 1000
    for stop in stops:
        settled = [r for r in rows if stop + 600 <= r["t"] < stop + 1500]
        assert settled and all(r["state"] == "STILL" for r in settled)
        for r in settled:
            assert np.all(np.abs(r["lin"]) <= 60), (stop, r)


def test_commands(sketch):
    rows, out = run(sketch, "1.5:++;2:d;2.2:x", seconds=3.0)
    assert "PWM 175" in out and "PWM 200" in out
    assert any(r["pwm"] == (200, -200) for r in rows)
    assert all(r["pwm"] == (0, 0) for r in rows if r["t"] > 2300)  # x stopped it early
