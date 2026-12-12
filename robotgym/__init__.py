"""Gymnasium environment for the ELEGOO Conqueror robot tank.

    from robotgym import RoboGym
    env = RoboGym()                      # PC on the robot's "ELEGOO-xxxx" WiFi
    obs, info = env.reset()
    obs, reward, terminated, truncated, info = env.step([0.5, 0.0])        # [magnitude, theta]

Importing the package also registers ``gymnasium.make("RoboGym-v0")``.
"""

import gymnasium as gym

from .env import RobotCalibration, RobotConnectionError, RoboGym
from .protocol import PROTOCOL_VERSION, RobotState
from .safety import SafetyConfig, SafetyLayer, SafetyTrip

__all__ = ["PROTOCOL_VERSION", "RobotCalibration", "RobotConnectionError", "RobotState", "RoboGym",
           "SafetyConfig", "SafetyLayer", "SafetyTrip"]
__version__ = "0.2.0"  # 0.2: accelerometer observation, protocol v2

if "RoboGym-v0" not in gym.registry:
    gym.register(id="RoboGym-v0", entry_point="robotgym.env:RoboGym", nondeterministic=True)
