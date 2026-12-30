#!/usr/bin/env python3
"""Gymnasium environment: turn the desktop turntable to a commanded angle and stop.

Task
----
The robot (MuJoCo bench from ``mujoco_desktop_scene.build_scene_xml``) must rotate
the turntable hinge to a per-episode target angle and come to rest there.

* observation (5,): [target_angle, current_angle, shortest_signed_error,
                     current_velocity, current_control]  (all in rad / rad/s,
                     angles wrapped to (-pi, pi])
* action (1, Box [-1, 1]): scaled velocity command; the actuator's ctrlrange
  is (-2, 2) rad/s, so action is multiplied by 2.0 before being written to
  ``data.ctrl``.
* reward: dense progress term on the shortest signed angle error plus shaping
  for low speed near the target, with a large bonus when settled within
  tolerance and a small per-step time penalty.
* episode end: ``terminated`` when the turntable is within tolerance and slow
  enough for ``SETTLE_STEPS`` consecutive steps; ``truncated`` at
  ``MAX_STEPS`` (timeout).
"""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import os

import numpy as np

import gymnasium as gym
from gymnasium import spaces

import mujoco

# Reuse the exact bench scene built for the capture/replay pipeline so the
# trained task matches the already-accepted physical model.
from mujoco_desktop_scene import build_scene_xml

TURNTABLE_JOINT = "turntable_axis"


def wrap_to_pi(angle):
    """Wrap an angle to (-pi, pi]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class TurntableEnv(gym.Env):
    """Velocity-controlled turntable pointing task on the accepted desktop bench."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    # --- task constants (all in SI units) ---
    CTRL_SCALE = 2.0          # actuator ctrlrange is (-2, 2) rad/s
    TOL = np.radians(2.0)     # success tolerance on final angle error
    VEL_TOL = 0.05            # rad/s, must be below this to count as settled
    SETTLE_STEPS = 20         # consecutive steps within tolerance before success
    MAX_STEPS = 200           # episode timeout (1 step = 0.05 s -> 10 s)
    DT = 0.05                 # 25 physics substeps of 0.002 s, as in the bench
    SUBSTEPS = 25

    def __init__(self, render_mode=None, target=None, xml=None, seed=None):
        super().__init__()
        self.render_mode = render_mode
        self._fixed_target = None if target is None else float(target)
        xml = xml if xml is not None else build_scene_xml()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._joint_qposadr = self.model.jnt_qposadr[self.model.joint(TURNTABLE_JOINT).id]
        self._joint_dofadr = self.model.jnt_dofadr[self.model.joint(TURNTABLE_JOINT).id]
        self._joint_id = self.model.joint(TURNTABLE_JOINT).id

        obs_low = np.array([-np.pi, -np.pi, -np.pi, -np.inf, -self.CTRL_SCALE], dtype=np.float32)
        obs_high = np.array([np.pi, np.pi, np.pi, np.inf, self.CTRL_SCALE], dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self._step_idx = 0
        self._settle_counter = 0
        self._last_ctrl = 0.0
        self._target = 0.0
        self._renderer = None

    # ------------------------------------------------------------------ API
    def _get_obs(self):
        angle = wrap_to_pi(self.data.qpos[self._joint_qposadr])
        velocity = float(self.data.qvel[self._joint_dofadr])
        error = wrap_to_pi(self._target - angle)
        return np.array([self._target, angle, error, velocity, self._last_ctrl], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        # random initial angle and a small random initial spin, as in training
        # curricula that expose the policy to non-rest initial states.
        start_angle = self._rng.uniform(-np.pi, np.pi)
        self.data.qpos[self._joint_qposadr] = start_angle
        self.data.qvel[self._joint_dofadr] = self._rng.uniform(-0.3, 0.3)
        mujoco.mj_forward(self.model, self.data)
        self._target = (
            self._fixed_target
            if self._fixed_target is not None
            else self._rng.uniform(-np.pi, np.pi)
        )
        self._target = wrap_to_pi(self._target)
        self._step_idx = 0
        self._settle_counter = 0
        self._last_ctrl = 0.0
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).flatten(), -1.0, 1.0)
        ctrl = float(action[0]) * self.CTRL_SCALE
        self.data.ctrl[0] = ctrl
        self._last_ctrl = ctrl
        for _ in range(self.SUBSTEPS):
            mujoco.mj_step(self.model, self.data)
        self._step_idx += 1

        obs = self._get_obs()
        error = float(obs[2])
        velocity = float(obs[3])
        at_goal = abs(error) <= self.TOL
        slow = abs(velocity) <= self.VEL_TOL

        # --- reward ------------------------------------------------------
        # progress: reduction of |error| per step (max ~ 2*pi -> 0)
        progress = abs(wrap_to_pi(self._prev_error)) - abs(error) if hasattr(self, "_prev_error") else 0.0
        self._prev_error = error
        reward = 5.0 * progress
        reward += 0.02 * (1.0 if at_goal else 0.0)          # hold-in-tolerance bonus
        reward -= 0.01 * (velocity / self.CTRL_SCALE) ** 2   # penalise spinning
        reward -= 0.001                                       # time penalty
        if at_goal and slow:
            self._settle_counter += 1
        else:
            self._settle_counter = 0
        if self._settle_counter >= self.SETTLE_STEPS:
            reward += 5.0                                    # terminal success bonus
            return obs, float(reward), True, False, {"success": True, "steps": self._step_idx}

        truncated = self._step_idx >= self.MAX_STEPS
        return obs, float(reward), False, truncated, {
            "success": False,
            "steps": self._step_idx,
            "final_error": error,
        }

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=240, width=320)
        self._renderer.update_scene(self.data, camera="fixed")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def rule_policy(obs):
    """Hand-written proportional controller used as a sanity baseline.

    Drives at speed proportional to the shortest signed angle error, with a
    deadband so that it actually settles instead of jittering around the goal.
    """
    error = float(obs[2])
    velocity = float(obs[3])
    target_speed = 2.0 * error  # rad/s per rad error, saturated by CTRL_SCALE
    # deadband: near the goal, counteract current motion and stop
    if abs(error) < 0.03:
        target_speed = 0.0
    cmd = target_speed / TurntableEnv.CTRL_SCALE
    # small damping term so the deadband does not leave residual spin
    cmd -= 0.25 * velocity / TurntableEnv.CTRL_SCALE
    return np.clip(np.array([cmd], dtype=np.float32), -1.0, 1.0)
