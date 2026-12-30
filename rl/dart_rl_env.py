"""High-speed Sim2Real Gymnasium RL environment for the 4-fin guided spacecraft.

Design principles:
- Decoupled perception & control:
  * Vision layer (FastPinholeVision during training; real FrontCamera + GreenLightDetector
    during evaluation/deployment) outputs (detected, dx_norm, dy_norm, vdx, vdy, r_norm, age).
  * RL Policy (Actor) receives ONLY real onboard-available observations (22-dim):
    delayed/DLPF IMU gyro & accel, estimated body gravity vector, delayed/jittered
    green-light vision target, previous 4-fin action, flight time, and on-rail flag.
  * Action space: 4-channel independent free tail fin control in [-1, 1]^4
    (no fixed mixer lock; nonlinear stall aerodynamics teaches physical limits).
- Compile-once MjModel (--fast-physics) with <1 ms in-memory domain-randomized reset().
- Full physical launch sequence: 0.5 m inverted hook-slider rail -> unhooking -> free glide.
- Reward function is cleanly isolated in `compute_reward(step_info)` for modular tuning.
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from collections import deque
import copy
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from flight_aerodynamics import (
    FINS,
    apply_aerodynamics,
    configure as configure_aero,
    disable_passive_callback,
    settings as aero_settings,
)
from flight_environment import FlightEnvironment, settings as env_settings
from front_camera import settings as camera_settings
from imu_sensor import ImuSampler, load_config as load_imu_config
from launch_rail import LaunchRailCatapult, SUPPORT_FOOT_Z_M, add_launch_rail_to_xml, front_support_offset_body
from vision_zone import (VISION_REWARD as _VISION_REWARD,
                         VISION_OUTSIDE_PENALTY as _VISION_OUTSIDE_PENALTY,
                         inside as vision_box_inside)
from ship_launch_trial import release_scene, strip_visual_meshes_for_fast_physics
from simulation_randomization import (
    sample_domain_randomization,
    sample_launch_speed,
    sample_servo_link,
    settings as rand_settings,
)
from stm32_flight_controller import DigitalServoBank330Hz
from vision_mcu_link import Stm32ImuSpiReceiver


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    out = np.empty(4, dtype=float)
    mujoco.mju_mulQuat(out, q1, q2)
    return out


def _rot_from_quat(q: np.ndarray) -> np.ndarray:
    R = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _quat_from_rot(R: np.ndarray) -> np.ndarray:
    q = np.empty(4, dtype=float)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def _ship_quat_from_yaw_pitch_roll(yaw_deg: float, pitch_deg: float, roll_deg: float, invert_180: bool = True) -> np.ndarray:
    """Build base_link world quaternion (nose = -Z_body) from world yaw/pitch/roll.

    Yaw convention matches rail_pitch.py: yaw=0 points along +Y, positive yaw rotates toward -X.
    """
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    # Forward nose direction (-Z_body)
    nose = np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)], dtype=float)
    nose /= np.linalg.norm(nose)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    right = np.cross(nose, world_up)
    rn = np.linalg.norm(right)
    right = right / rn if rn > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=float)
    up = np.cross(right, nose)
    # base_link frame: +X = right, +Y = up, +Z = -nose
    R = np.column_stack([right, up, -nose])
    q = _quat_from_rot(R)
    # Apply axial roll around nose (-Z_body) + optional 180 deg inversion (hooks downward)
    total_roll_deg = roll_deg + (180.0 if invert_180 else 0.0)
    half = 0.5 * math.radians(-total_roll_deg)
    q_roll = np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=float)
    return _quat_mul(q, q_roll)


class FastPinholeVision:
    """Analytic pinhole projector matching GC4653 intrinsics, dynamic FPS/latency, jitter, and dropout.

    Runs in ~5 microseconds per call (1000x faster than 1280x720 OpenGL rendering)
    while producing the exact same observation distribution as NanoVisionNode + GreenLightDetector.
    """

    def __init__(self, cam_cfg: dict, target_radius_m: float = 0.085):
        self.width = float(cam_cfg["width"])
        self.height = float(cam_cfg["height"])
        sensor = cam_cfg["sensor"]
        self.fx = float(sensor["fx"])
        self.fy = float(sensor["fy"])
        self.cx = float(sensor["cx"])
        self.cy = float(sensor["cy"])
        self.cam_pos_body = np.asarray(cam_cfg["position_m"], dtype=float)
        self.target_radius_m = float(target_radius_m)
        self.reset(seed=0)

    def reset(
        self,
        seed: int = 0,
        fps: float = 80.0,
        base_delay_ms: float = 12.0,
        detect_load_ms: float = 6.0,
        uart_delay_ms: float = 5.0,
        pixel_jitter_px: float = 0.0,
        dropout_prob: float = 0.0,
        cam_pitch_off_deg: float = 0.0,
        cam_yaw_off_deg: float = 0.0,
        invert_180: bool = True,
        tx_hz: float | None = None,
    ):
        self.rng = np.random.default_rng(seed)
        self.fps = max(10.0, float(fps))
        self.base_delay_ms = float(base_delay_ms)
        self.detect_load_ms = float(detect_load_ms)
        self.uart_delay_ms = float(uart_delay_ms)
        self.pixel_jitter_px = float(pixel_jitter_px)
        self.dropout_prob = float(dropout_prob)
        self.invert_180 = bool(invert_180)
        self.tx_period_s = (1.0 / float(tx_hz)) if (tx_hz is not None and float(tx_hz) > 0.0) else None

        # Camera mounting misalignment rotation (in upright camera frame)
        pr = math.radians(cam_pitch_off_deg)
        yr = math.radians(cam_yaw_off_deg)
        cp, sp = math.cos(pr), math.sin(pr)
        cy, sy = math.cos(yr), math.sin(yr)
        R_p = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], dtype=float)
        R_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
        # If ship is inverted 180 deg around Z_body, camera is rotated 180 deg around Z to stay upright
        R_inv = np.diag([-1.0, -1.0, 1.0]) if invert_180 else np.eye(3)
        self.R_cam_in_body = R_inv @ R_y @ R_p

        self.next_capture_t = 0.0
        self.next_tx_t = 0.0
        self._pending = None
        self._queue: deque = deque()
        self.last_valid_t = -1.0
        self.last_obs = dict(detected=0.0, dx=0.0, dy=0.0, vdx=0.0, vdy=0.0, r_norm=0.0)
        self._prev_valid = None

    def _apply_delivered(self, stamp_t: float, det: bool, dx: float, dy: float, r_n: float):
        if det:
            if self._prev_valid is not None and (stamp_t - self._prev_valid[0]) > 1e-4:
                dt_v = stamp_t - self._prev_valid[0]
                vdx = float(np.clip((dx - self._prev_valid[1]) / dt_v, -5.0, 5.0)) / 5.0
                vdy = float(np.clip((dy - self._prev_valid[2]) / dt_v, -5.0, 5.0)) / 5.0
            else:
                vdx, vdy = 0.0, 0.0
            self._prev_valid = (stamp_t, dx, dy)
            self.last_valid_t = stamp_t
            self.last_obs = dict(detected=1.0, dx=dx, dy=dy, vdx=vdx, vdy=vdy, r_norm=r_n)
        else:
            self.last_obs["detected"] = 0.0
            self.last_obs["vdx"] = 0.0
            self.last_obs["vdy"] = 0.0

    def step(self, sim_time_s: float, ship_pos: np.ndarray, ship_xmat: np.ndarray, target_world: np.ndarray) -> dict:
        t = float(sim_time_s)
        if t + 1e-9 >= self.next_capture_t:
            # Project target_world into camera optical frame (looks along -Z_cam, +X right, +Y up)
            cam_pos_w = ship_pos + ship_xmat @ self.cam_pos_body
            R_cam_w = ship_xmat @ self.R_cam_in_body
            rel_cam = R_cam_w.T @ (target_world - cam_pos_w)
            depth = -float(rel_cam[2])

            detected = False
            dx_norm = 0.0
            dy_norm = 0.0
            r_norm = 0.0
            if depth > 0.3:
                u = self.cx + self.fx * (float(rel_cam[0]) / depth)
                v = self.cy - self.fy * (float(rel_cam[1]) / depth)
                if 0.0 <= u < self.width and 0.0 <= v < self.height:
                    if self.dropout_prob <= 0.0 or float(self.rng.random()) >= self.dropout_prob:
                        if self.pixel_jitter_px > 0.0:
                            u += float(self.rng.normal(0.0, self.pixel_jitter_px))
                            v += float(self.rng.normal(0.0, self.pixel_jitter_px))
                        dx_norm = float(np.clip((u - self.cx) / (0.5 * self.width), -1.5, 1.5))
                        dy_norm = float(np.clip((self.cy - v) / (0.5 * self.height), -1.5, 1.5))
                        r_px = self.fx * self.target_radius_m / depth
                        r_norm = float(np.clip(r_px / 120.0, 0.0, 1.0))
                        detected = True

            proc_ms = self.base_delay_ms + (self.detect_load_ms if detected else 0.0)
            total_delay_s = max(0.0, (proc_ms + self.uart_delay_ms) / 1000.0)
            # Dynamic frame interval if processing exceeds nominal frame period
            frame_dt = max(1.0 / self.fps, proc_ms / 1000.0)
            if self.tx_period_s is not None:
                # Non-drifting capture clock matching Warp GPU & hardware 80Hz VSYNC
                self.next_capture_t = self.next_capture_t + frame_dt
                if self.next_capture_t <= t + 1e-9:
                    self.next_capture_t = t + frame_dt
            else:
                self.next_capture_t = t + frame_dt
            self._queue.append((t + total_delay_s, detected, dx_norm, dy_norm, r_norm))

        # Deliver frames that have arrived over UART (optionally gated on 50Hz TX tick matching Warp GPU & UART v2)
        if self.tx_period_s is not None:
            while self._queue and self._queue[0][0] <= t + 1e-12:
                _, det, dx, dy, r_n = self._queue.popleft()
                self._pending = (det, dx, dy, r_n)
            if t + 1e-9 >= self.next_tx_t:
                while self.next_tx_t <= t + 1e-9:
                    self.next_tx_t += self.tx_period_s
                if self._pending is not None:
                    det, dx, dy, r_n = self._pending
                    self._pending = None
                    self._apply_delivered(t, det, dx, dy, r_n)
        else:
            while self._queue and self._queue[0][0] <= t + 1e-12:
                arr_t, det, dx, dy, r_n = self._queue.popleft()
                self._apply_delivered(arr_t, det, dx, dy, r_n)

        age_s = (t - self.last_valid_t) if self.last_valid_t >= 0.0 else 1.0
        out = dict(self.last_obs)
        out["age_norm"] = float(np.clip(age_s / 0.5, 0.0, 1.0))
        return out


def decoupled_action_to_fins(act: np.ndarray, mixer_version: int = 2) -> np.ndarray:
    """Anti-saturation orthogonal 4x4 X-tail basis mapping [pitch, yaw, roll, warp] in [-1, 1]^4
    to 4 independent tail fin normalized commands in [-1, 1]^4.
    v2 (default): pitch/yaw <= 0.75 per axis, L1 <= 0.85, roll=0.18, warp=0.06 (higher lateral agility).
    v1 (legacy):  pitch/yaw <= 0.65 per axis, L1 <= 0.72, roll=0.25, warp=0.08."""
    a = np.clip(np.asarray(act, dtype=float).reshape(4), -1.0, 1.0)
    if int(mixer_version) <= 1:
        p = 0.65 * float(a[0])
        y = 0.65 * float(a[1])
        l1_lim, r_gain, w_gain = 0.72, 0.25, 0.08
    else:
        p = 0.75 * float(a[0])
        y = 0.75 * float(a[1])
        l1_lim, r_gain, w_gain = 0.85, 0.18, 0.06
    py_l1 = abs(p) + abs(y)
    if py_l1 > l1_lim:
        sc = l1_lim / py_l1
        p *= sc
        y *= sc
    r = r_gain * float(a[2])
    w = w_gain * float(a[3])
    fins = np.array([
        p - y + r + w,
       -p - y + r - w,
       -p + y + r + w,
        p + y + r - w,
    ], dtype=float)
    return np.clip(fins, -1.0, 1.0)


def build_fast_scene_bundle(
    use_rail: bool = True,
    randomization_config_path: str | None = None,
) -> dict:
    """Compile and strip the scene XML ONCE in the main process, caching any
    remaining collision mesh bytes in RAM so SubprocVecEnv workers never hit
    concurrent WSL2 /mnt/e 9P read errors."""
    rand_cfg = rand_settings(randomization_config_path)
    use_rail = bool(use_rail and rand_cfg.get("launch_rail",{}).get("enabled",True))
    base_aero_cfg = aero_settings()

    xml, _, _ = release_scene(42, randomization=rand_cfg)
    xml, aero_meta = configure_aero(xml, base_aero_cfg)
    base_aero_resolved = copy.deepcopy(aero_meta["config"])

    rail_cfg = dict(rand_cfg.get("launch_rail", {}))
    if isinstance(rail_cfg.get("rail_friction_mu"), dict):
        rail_cfg["rail_friction_mu"] = float(rail_cfg["rail_friction_mu"].get("value", 0.06))
    invert_180 = bool(rail_cfg.get("invert_ship_180", True)) if use_rail else False

    if use_rail:
        _root = ET.fromstring(xml)
        _ship = _root.find("worldbody/body[@name='base_link']")
        _mpos = np.fromstring(_ship.get("pos"), sep=" ")
        _mquat = np.fromstring(_ship.get("quat"), sep=" ")
        xml, base_rail_meta = add_launch_rail_to_xml(xml, _mpos, _mquat, rail_cfg)
    else:
        base_rail_meta = None

    xml_fast = strip_visual_meshes_for_fast_physics(xml)

    # Preload any remaining mesh files referenced by xml_fast into memory
    assets: dict[str, bytes] = {}
    root_fast = ET.fromstring(xml_fast)
    compiler = root_fast.find("compiler")
    meshdir = compiler.get("meshdir", "") if compiler is not None else ""
    base_dir = _REPO_ROOT
    for mesh_el in root_fast.findall(".//asset/mesh"):
        fpath = mesh_el.get("file")
        if not fpath:
            continue
        p = Path(fpath)
        if not p.is_absolute():
            p = (base_dir / meshdir / fpath).resolve() if meshdir else (base_dir / fpath).resolve()
        if p.exists():
            data = p.read_bytes()
            if data and p.name not in assets:
                # MuJoCo indexes assets by stripped filename; keep keys unique
                assets[p.name] = data

    return dict(
        xml_fast=xml_fast,
        assets=assets,
        base_aero_resolved=base_aero_resolved,
        rand_cfg=copy.deepcopy(rand_cfg),  # shared GPU model factory must preserve custom configuration
        base_rail_meta=base_rail_meta,
        invert_180=invert_180,
    )


class DartGlideEnv(gym.Env):
    """High-speed Sim2Real Gymnasium environment for 4-fin unpowered guided spacecraft."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        control_hz: float = 50.0,
        max_flight_s: float = 3.5,
        curriculum_level: float = 1.0,
        use_rail: bool = True,
        domain_randomization: bool = True,
        randomization_config_path: str | None = None,
        seed: int = 0,
        scene_bundle: dict | None = None,
    ):
        super().__init__()
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.max_flight_s = float(max_flight_s)
        self._requested_curriculum_level = float(np.clip(curriculum_level, 0.0, 1.25))
        self.curriculum_level = min(self._requested_curriculum_level, 1.0)
        self.use_rail = bool(use_rail)
        self.domain_randomization = bool(domain_randomization)

        self.rand_cfg = rand_settings(randomization_config_path)
        self.cam_cfg = camera_settings()
        self.base_aero_cfg = aero_settings()
        self.base_imu_cfg = load_imu_config(noise_overrides=self.rand_cfg.get("imu_noise"))

        # Compile MjModel ONCE (--fast-physics) for <1 ms in-memory resets!
        if scene_bundle is None:
            scene_bundle = build_fast_scene_bundle(
                use_rail=self.use_rail,
                randomization_config_path=randomization_config_path,
            )
        self.base_aero_resolved = copy.deepcopy(scene_bundle["base_aero_resolved"])
        self._base_rail_meta = copy.deepcopy(scene_bundle["base_rail_meta"])
        self.invert_180 = bool(scene_bundle["invert_180"])

        xml_fast = scene_bundle["xml_fast"]
        assets = scene_bundle.get("assets") or None
        self.m = mujoco.MjModel.from_xml_string(xml_fast, assets=assets)
        self.d = mujoco.MjData(self.m)
        disable_passive_callback()

        # Cache IDs & nominal model parameters for fast in-memory domain randomization
        self.body_id = self.m.body("base_link").id
        self.ship_bodies = {i for i in range(self.m.nbody) if self.m.body_rootid[i] == self.body_id}
        self.free_jnt = self.m.joint("trial_free").id
        self.qpos_adr = int(self.m.jnt_qposadr[self.free_jnt])
        self.dof_adr = int(self.m.jnt_dofadr[self.free_jnt])
        self.fin_actuators = [self.m.actuator(name + "_joint_position").id for name in FINS]
        self.plate_geom_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "base_landing_plate")
        self.floor_geom_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.green_site_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "base_green_light_center")

        self._nom_body_mass = self.m.body_mass[self.body_id].copy()
        self._nom_body_inertia = self.m.body_inertia[self.body_id].copy()
        self._nom_body_ipos = self.m.body_ipos[self.body_id].copy()
        self._nom_plate_friction = float(self.m.geom_friction[self.plate_geom_id, 0]) if self.plate_geom_id >= 0 else 1.0

        # Separate visual beacon (green circle light) from physical landing goal (top 27.5 deg plate above it):
        # Vision ONLY sees the green light; RL reward & hit detection target the top landing plate!
        mujoco.mj_forward(self.m, self.d)
        if self.green_site_id >= 0:
            self.green_light_world = self.d.site_xpos[self.green_site_id].copy()
        else:
            self.green_light_world = np.array([0.0, 25.0, 1.0], dtype=float)
        if self.plate_geom_id >= 0:
            self.landing_target_world = self.d.geom_xpos[self.plate_geom_id].copy()
        else:
            self.landing_target_world = self.green_light_world + np.array([0.0, 0.15, 0.25], dtype=float)
        # Aim guidance funnel +8 cm above plate center so the glider clears the front black bezel
        # cleanly and drops onto the 13.5x12.5 cm base_landing_plate instead of clipping the front lip.
        self.target_world = self.landing_target_world + np.array([0.0, 0.0, 0.08], dtype=float)

        # Sub-modules
        self.vision = FastPinholeVision(self.cam_cfg)
        self.servos: DigitalServoBank330Hz | None = None
        self.imu_spi: Stm32ImuSpiReceiver | None = None
        self.imu_sampler: ImuSampler | None = None
        self.weather: FlightEnvironment | None = None
        self.rail: LaunchRailCatapult | None = None
        self.action_queue: deque = deque()

        # Spaces:
        #   - Action: 4-channel independent tail fin control [-1, 1]^4
        #   - Observation (Asymmetric Actor-Critic):
        #     * "actor"  (220-dim default): obs_stack (default 10 = 0.20s) frames of 22-dim Sim2Real sensors
        #     * "critic" (232-dim default): actor + 12-dim privileged physics state (training ONLY)
        self.obs_frame_dim = 22
        self.obs_stack = max(1, int(getattr(self, "_obs_stack_override", 10)))
        self.actor_obs_dim = self.obs_frame_dim * self.obs_stack
        self.critic_priv_dim = 12
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "actor": spaces.Box(low=-5.0, high=5.0, shape=(self.actor_obs_dim,), dtype=np.float32),
            "critic": spaces.Box(low=-5.0, high=5.0, shape=(self.actor_obs_dim + self.critic_priv_dim,), dtype=np.float32),
        })
        self.obs_history: deque = deque(maxlen=self.obs_stack)

        self._episode_seed = int(seed)
        self._rng = np.random.default_rng(self._episode_seed)
        self.prev_action = np.zeros(4, dtype=float)
        self.last_gyro = np.zeros(3, dtype=float)
        self.last_accel = np.zeros(3, dtype=float)
        self.last_vis = dict(detected=0.0, dx=0.0, dy=0.0, vdx=0.0, vdy=0.0, r_norm=0.0, age_norm=1.0)
        self.prev_dist_to_target = 25.0
        self.min_dist_to_target = 25.0
        self.fin_neutral_mode = str(self.base_aero_resolved.get("fin_neutral_mode", "flow_aligned"))
        self.fin_neutral_base_rad = np.radians(self.base_aero_resolved.get("resolved_fin_neutral_deg", [0.0, 0.0, 0.0, 0.0])).astype(float)
        self.fin_qpos_adrs = [int(self.m.jnt_qposadr[self.m.joint(name + "_joint").id]) for name in FINS]
        self.fin_neutral_rad = self.fin_neutral_base_rad.copy()
        self.tip_off_deg_s = np.zeros(3, dtype=float)
        self.cmd_delay_s = 0.005
        self.cmd_jitter_s = 0.0
        self.cmd_drop_prob = 0.0
        self.last_g_body = np.array([0.0, 0.0, 1.0], dtype=float)
        self.imu_packet_queue: deque = deque()
        self.imu_uplink_delay_s = 0.0085
        self._imu_rng = np.random.default_rng(self._episode_seed)
        self._cmd_rng = np.random.default_rng(self._episode_seed)

    def set_curriculum_level(self, level: float):
        """Scale domain randomization strength in [0.0, 1.0], or 1.25 for Stage-6 Mixed (0.0~1.0 fusion)."""
        self._requested_curriculum_level = float(np.clip(level, 0.0, 1.25))
        self.curriculum_level = min(self._requested_curriculum_level, 1.0)

    def _lerp_scale(self, nominal: float, sampled: float) -> float:
        return nominal + self.curriculum_level * (sampled - nominal)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._episode_seed = int(seed)
        else:
            self._episode_seed = int(self._rng.integers(0, 2**31 - 1))
        rng = np.random.default_rng(self._episode_seed)
        if self._requested_curriculum_level > 1.05:
            # Stage 6 (Mixed 1-5 Fusion): sample uniformly from all 5 stages each episode
            self.curriculum_level = float(rng.choice([0.0, 0.25, 0.50, 0.75, 1.0]))
        else:
            self.curriculum_level = self._requested_curriculum_level

        # 1. Restore nominal model parameters & reset MjData
        self.m.body_mass[self.body_id] = self._nom_body_mass
        self.m.body_inertia[self.body_id] = self._nom_body_inertia
        self.m.body_ipos[self.body_id] = self._nom_body_ipos
        if self.plate_geom_id >= 0:
            self.m.geom_friction[self.plate_geom_id, 0] = self._nom_plate_friction
        mujoco.mj_resetData(self.m, self.d)

        # 2. Sample launch position (radius, sector, height) and attitude (pitch, yaw)
        #    Scale linearly with curriculum_level so cur=0.15 is genuinely 15% difficulty (matches GPU).
        geom_scale = self.curriculum_level if self.domain_randomization else 0.0
        pos_cfg = self.rand_cfg["position"]
        att_cfg = self.rand_cfg["attitude"]
        r_ref = float(pos_cfg["reference_radius_m"])
        r_lo, r_hi = float(pos_cfg["inner_radius_m"]), float(pos_cfg["outer_radius_m"])
        radius = r_ref + geom_scale * (float(rng.uniform(r_lo, r_hi)) - r_ref) if pos_cfg["enabled"] else r_ref
        sec_half = 0.5 * float(pos_cfg["sector_angle_deg"])
        sec_center = float(pos_cfg.get("sector_center_deg", 0.0))
        sector_deg = sec_center + (geom_scale * float(rng.uniform(-sec_half, sec_half)) if pos_cfg["enabled"] else 0.0)
        h_lo, h_hi = float(pos_cfg["height"]["min_m"]), float(pos_cfg["height"]["max_m"])
        h_mid = 0.5 * (h_lo + h_hi)
        launch_h = h_mid + geom_scale * (float(rng.uniform(h_lo, h_hi)) - h_mid) if pos_cfg["height"]["enabled"] else h_mid

        sec_rad = math.radians(sector_deg)
        muzzle_x = float(self.target_world[0]) + radius * math.sin(sec_rad)
        muzzle_y = float(self.target_world[1]) - radius * math.cos(sec_rad)
        muzzle_pos = np.array([muzzle_x, muzzle_y, launch_h], dtype=float)

        # Reference yaw pointing from muzzle toward green target
        dx_t = float(self.target_world[0]) - muzzle_x
        dy_t = float(self.target_world[1]) - muzzle_y
        ref_yaw_deg = math.degrees(math.atan2(-dx_t, dy_t))
        pitch_c = float(att_cfg["pitch"]["center_deg"])
        pitch_h = float(att_cfg["pitch"]["half_range_deg"]) * geom_scale
        yaw_h = float(att_cfg["yaw"]["half_range_deg"]) * geom_scale
        pitch_deg = pitch_c + (float(rng.uniform(-pitch_h, pitch_h)) if att_cfg["randomize_on_start"] else 0.0)
        yaw_deg = ref_yaw_deg + (float(rng.uniform(-yaw_h, yaw_h)) if att_cfg["randomize_on_start"] else 0.0)

        # 3. Sample distance-matched launch speed v0(R) + domain randomization (scatter scaled by curriculum)
        ls_cfg = self.rand_cfg.get("launch_speed", {})
        if ls_cfg.get("distance_matched", False):
            v_nom = float(ls_cfg["ref_speed_m_s"]) + float(ls_cfg["slope_m_s_per_m"]) * (radius - float(ls_cfg["ref_radius_m"]))
            scat = float(ls_cfg.get("scatter_m_s", 0.0)) * (self.curriculum_level if self.domain_randomization else 0.0)
            v_lo, v_hi = float(ls_cfg["range_m_s"][0]), float(ls_cfg["range_m_s"][1])
            speed = float(np.clip(v_nom + (float(rng.uniform(-scat, scat)) if scat > 0.0 else 0.0), v_lo, v_hi))
        else:
            speed = sample_launch_speed(self.rand_cfg, self._episode_seed, radius_m=radius)
        link_cfg = sample_servo_link(self.rand_cfg, self._episode_seed)
        if not self.domain_randomization:
            link_cfg = {k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in link_cfg.items()}

        init_roll_deg = 0.0
        self.tip_off_deg_s = np.zeros(3, dtype=float)
        pc_nom_cfg = self.rand_cfg.get("perception_and_contact", {})
        cam_p_nom = float(pc_nom_cfg.get("camera_pitch_offset_deg", {}).get("value", 0.0))
        cam_y_nom = float(pc_nom_cfg.get("camera_yaw_offset_deg", {}).get("value", 0.0))
        cam_p_off, cam_y_off = cam_p_nom, cam_y_nom
        vis_jitter, vis_drop = 0.0, 0.0

        if self.domain_randomization:
            dom = sample_domain_randomization(self.rand_cfg, self._episode_seed)
            bd = dom.get("body_dynamics", {})
            if bd.get("randomization_enabled"):
                self.m.body_mass[self.body_id] *= self._lerp_scale(1.0, float(bd["mass_scale"]))
                self.m.body_inertia[self.body_id] *= self._lerp_scale(1.0, float(bd["inertia_scale"]))
                self.m.body_ipos[self.body_id] += self.curriculum_level * np.array([
                    bd["com_offset_x_m"], bd["com_offset_y_m"], bd["com_offset_z_m"]
                ], dtype=float)
            tp = dom.get("launch_tip_off", {})
            if tp.get("randomization_enabled"):
                # On the physical 0.5 m rail, initial roll is mechanically bounded; scale with curriculum
                max_rail_roll = 5.0
                init_roll_deg = float(np.clip(tp.get("initial_roll_deg", 0.0), -max_rail_roll, max_rail_roll)) * self.curriculum_level
                self.tip_off_deg_s = self.curriculum_level * np.array([
                    tp["pitch_rate_deg_s"], tp["yaw_rate_deg_s"], tp["roll_rate_deg_s"]
                ], dtype=float)
            pc = dom.get("perception_and_contact", {})
            if pc.get("randomization_enabled"):
                cam_p_off = cam_p_nom + (float(pc["camera_pitch_offset_deg"]) - cam_p_nom) * self.curriculum_level
                cam_y_off = cam_y_nom + (float(pc["camera_yaw_offset_deg"]) - cam_y_nom) * self.curriculum_level
                vis_jitter = float(pc["vision_pixel_jitter_px"]) * self.curriculum_level
                vis_drop = float(pc["vision_dropout_prob"]) * self.curriculum_level
                if self.plate_geom_id >= 0:
                    self.m.geom_friction[self.plate_geom_id, 0] = self._lerp_scale(1.0, float(pc["landing_plate_friction"]))
            ae = dom.get("aero_uncertainty", {})
            if ae.get("randomization_enabled"):
                self.fin_neutral_rad = self.fin_neutral_base_rad + np.radians(self.curriculum_level * np.asarray(ae["fin_trim_offsets_deg"], dtype=float))
                # Also apply in-memory aerodynamic uncertainty directly onto the compiled panel_strip solver
                from flight_aerodynamics import _get_solver
                solver = _get_solver(self.m)
                if solver is not None:
                    base_ps = self.base_aero_resolved["panel_strip"]
                    cl_s = self._lerp_scale(1.0, float(ae["cl_alpha_scale"]))
                    cd_s = self._lerp_scale(1.0, float(ae["drag_scale"]))
                    st_off = self.curriculum_level * float(ae["stall_angle_offset_deg"])
                    cp_off = self.curriculum_level * float(ae["cp_offset_chord"])
                    solver.cfg["fuselage"]["cd_axial_form"] = float(base_ps["fuselage"]["cd_axial_form"]) * cd_s
                    solver.cfg["fuselage"]["cd_crossflow"] = float(base_ps["fuselage"]["cd_crossflow"]) * cd_s
                    for k_surf in ("fixed_wing", "moving_fin"):
                        solver.cfg[k_surf]["cl_alpha_per_rad"] = float(base_ps[k_surf]["cl_alpha_per_rad"]) * cl_s
                        solver.cfg[k_surf]["cd0"] = float(base_ps[k_surf]["cd0"]) * cd_s
                        solver.cfg[k_surf]["cd90"] = float(base_ps[k_surf]["cd90"]) * cd_s
                        solver.cfg[k_surf]["stall_angle_deg"] = float(np.clip(float(base_ps[k_surf]["stall_angle_deg"]) + st_off, 8.0, 35.0))
                        solver.cfg[k_surf]["cp_attached_fraction"] = float(np.clip(float(base_ps[k_surf]["cp_attached_fraction"]) + cp_off, 0.10, 0.45))
            else:
                self.fin_neutral_rad = self.fin_neutral_base_rad.copy()

        # 4. Weather / wind — scale smoothly with curriculum_level (no 0% -> 100% wind cliff!)
        w_cfg = env_settings(config=self.rand_cfg["weather"])
        wind_scale = self.curriculum_level if self.domain_randomization else 0.0
        if wind_scale < 1e-6:
            w_cfg["wind"]["mean_speed_m_s"]["value"] = 0.0
            w_cfg["wind"]["mean_speed_m_s"]["range"] = [0.0, 0.0]
            w_cfg["wind"]["gust"]["enabled"] = False
            w_cfg["wind"]["gust_pulse"]["enabled"] = False
        else:
            w_cfg["wind"]["mean_speed_m_s"]["value"] = float(w_cfg["wind"]["mean_speed_m_s"]["value"]) * wind_scale
            w_lo, w_hi = w_cfg["wind"]["mean_speed_m_s"]["range"]
            w_cfg["wind"]["mean_speed_m_s"]["range"] = [float(w_lo) * wind_scale, float(w_hi) * wind_scale]
            if "max_total_speed_m_s" in w_cfg["wind"]:
                w_cfg["wind"]["max_total_speed_m_s"] = float(w_cfg["wind"]["max_total_speed_m_s"]) * wind_scale
            if "amplitude_world_m_s" in w_cfg["wind"]["gust"]:
                w_cfg["wind"]["gust"]["amplitude_world_m_s"] = [
                    float(a) * wind_scale for a in w_cfg["wind"]["gust"]["amplitude_world_m_s"]
                ]
            gp = w_cfg["wind"].get("gust_pulse", {})
            if isinstance(gp, dict) and "speed_range_m_s" in gp:
                gp["speed_range_m_s"] = [float(v) * wind_scale for v in gp["speed_range_m_s"]]
        self.weather = FlightEnvironment(w_cfg, seed=self._episode_seed, air_enabled=True)
        self.weather.apply(self.m, 0.0)

        # 5. Place ship on 0.5 m launch rail (or free release)
        muzzle_quat = _ship_quat_from_yaw_pitch_roll(yaw_deg, pitch_deg, init_roll_deg, invert_180=self.invert_180)
        R_ship = _rot_from_quat(muzzle_quat)
        direction = -R_ship[:, 2]
        direction /= np.linalg.norm(direction)
        ship_mass = float(sum(self.m.body_mass[i] for i in self.ship_bodies))

        if self.use_rail and self._base_rail_meta is not None:
            rail_cfg = self.rand_cfg.get("launch_rail", {})
            L = float(rail_cfg.get("rail_length_m", 0.50))
            mu_spec = rail_cfg.get("rail_friction_mu", 0.06)
            mu_val = float(rng.uniform(*mu_spec["range"])) if (isinstance(mu_spec, dict) and self.domain_randomization) else 0.06
            rmeta = dict(self._base_rail_meta)
            support_offset_z = float(R_ship[2] @ front_support_offset_body(rmeta["hook_pos_body_m"], self.invert_180))
            if pos_cfg["height"]["enabled"]:
                muzzle_pos[2] = SUPPORT_FOOT_Z_M + launch_h - support_offset_z
            rmeta.update(
                rail_length_m=L,
                muzzle_height_m=float(muzzle_pos[2]),
                front_support_height_m=float(muzzle_pos[2] + support_offset_z - SUPPORT_FOOT_Z_M),
                start_height_m=float(muzzle_pos[2] - L * direction[2]),
                pitch_deg=pitch_deg,
                muzzle_ship_pos=muzzle_pos.tolist(),
                start_ship_pos=(muzzle_pos - L * direction).tolist(),
                muzzle_ship_quat=muzzle_quat.tolist(),
                direction=direction.tolist(),
                rail_friction_mu=mu_val,
            )
            self.rail = LaunchRailCatapult(self.m, rmeta, speed, ship_mass)
            self.rail.dock(self.d)
        else:
            self.rail = None
            self.d.qpos[self.qpos_adr : self.qpos_adr + 3] = muzzle_pos
            self.d.qpos[self.qpos_adr + 3 : self.qpos_adr + 7] = muzzle_quat
            self.d.qvel[self.dof_adr : self.dof_adr + 3] = speed * direction
            self.d.qvel[self.dof_adr + 3 : self.dof_adr + 6] = np.radians(self.tip_off_deg_s)

        self.d.qpos[self.fin_qpos_adrs] = self.fin_neutral_rad
        self.d.ctrl[self.fin_actuators] = self.fin_neutral_rad
        mujoco.mj_forward(self.m, self.d)

        # 6. Initialize IMU + SPI + Uplink UART delay, 330Hz servos + Downlink UART delay, and on-Nano Vision.
        #    Real hardware topology (Vision + RL both run on LicheeRV Nano; IMU + 330Hz Servos run on STM32):
        #      - Vision -> RL (same board, Nano): camera + vision processing delay ONLY (uart_delay_ms = 0!)
        #      - IMU -> RL (ICM-42688-P -> 50Hz DLPF -> SPI -> STM32 -> Uplink UART -> Nano): imu_delay + link_delay
        #      - RL -> Servos (Nano -> Downlink UART -> STM32 -> 330Hz PWM -> Servo lag): link_delay (counted ONCE!)
        imu_cfg = copy.deepcopy(self.base_imu_cfg)
        imu_cfg["seed"] = self._episode_seed ^ 0x494D55
        self.imu_sampler = ImuSampler(self.m, imu_cfg)
        delay_scale = max(0.2, self.curriculum_level)
        uart_delay_ms = float(link_cfg.get("link_delay_ms", 5.0)) * delay_scale
        uart_jitter_ms = float(link_cfg.get("link_jitter_ms", 1.5)) * self.curriculum_level
        imu_spi_ms = float(link_cfg.get("imu_delay_ms", 3.5)) * delay_scale

        self.imu_spi = Stm32ImuSpiReceiver(
            delay_ms=0.0,  # 50 Hz DLPF applied here; total SPI + Uplink UART delay queued in imu_packet_queue
            jitter_ms=0.0,
            dlpf_hz=50.0,
            seed=self._episode_seed ^ 0x535049,
        )
        self.imu_uplink_delay_s = (imu_spi_ms + uart_delay_ms) / 1000.0
        self.imu_packet_queue = deque()
        self._imu_rng = np.random.default_rng(self._episode_seed ^ 0x494D5532)
        self._cmd_rng = np.random.default_rng(self._episode_seed ^ 0x434D4432)

        self.servos = DigitalServoBank330Hz(link_cfg)
        self.cmd_delay_s = uart_delay_ms / 1000.0
        self.cmd_jitter_s = uart_jitter_ms / 1000.0
        self.cmd_drop_prob = float(link_cfg.get("drop_probability", 0.0)) * self.curriculum_level
        self.action_queue = deque()

        self.vision.reset(
            seed=self._episode_seed ^ 0x564953,
            fps=80.0,
            base_delay_ms=12.0 * max(0.25, self.curriculum_level),
            detect_load_ms=6.0 * self.curriculum_level,
            uart_delay_ms=0.0,  # Vision and RL both run locally on LicheeRV Nano -> zero UART hop here
            pixel_jitter_px=vis_jitter,
            dropout_prob=vis_drop,
            cam_pitch_off_deg=cam_p_off,
            cam_yaw_off_deg=cam_y_off,
            invert_180=self.invert_180,
        )

        self.prev_action = np.zeros(4, dtype=float)
        self.last_gyro = np.zeros(3, dtype=float)
        self.last_accel = np.zeros(3, dtype=float)
        R_init = self.d.xmat[self.body_id].reshape(3, 3)
        self.last_g_body = R_init.T @ np.array([0.0, 0.0, -1.0], dtype=float)
        pos = self.d.xpos[self.body_id].copy()
        xmat = self.d.xmat[self.body_id].reshape(3, 3)
        self.last_vis = self.vision.step(0.0, pos, xmat, self.green_light_world)
        nose_pos0 = pos + xmat @ np.array([0.0, 0.0, -0.095], dtype=float)
        self.prev_dist_to_target = float(np.linalg.norm(nose_pos0 - self.landing_target_world))
        self.min_dist_to_target = self.prev_dist_to_target
        self.closest_rel_xyz = (nose_pos0 - self.landing_target_world).copy()
        self.entered_red_zone = False

        self.obs_history.clear()
        f0 = self._build_actor_frame()
        for _ in range(self.obs_stack):
            self.obs_history.append(f0.copy())
        obs = self._build_obs()
        info = dict(seed=self._episode_seed, target_world=self.target_world.tolist(), launch_speed=float(speed))
        return obs, info

    def _build_actor_frame(self) -> np.ndarray:
        """Single 22-dim 100% Sim2Real onboard-only observation frame."""
        g_body = self.last_g_body
        v = self.last_vis
        on_rail = 1.0 if (self.rail is not None and self.rail.on_rail) else 0.0
        frame = np.array([
            # Delayed + DLPF + noisy IMU gyro (scaled)
            np.clip(self.last_gyro[0] / 5.0, -5.0, 5.0),
            np.clip(self.last_gyro[1] / 5.0, -5.0, 5.0),
            np.clip(self.last_gyro[2] / 5.0, -5.0, 5.0),
            # Noisy IMU accel (scaled)
            np.clip(self.last_accel[0] / 30.0, -5.0, 5.0),
            np.clip(self.last_accel[1] / 30.0, -5.0, 5.0),
            np.clip(self.last_accel[2] / 30.0, -5.0, 5.0),
            # Body-frame gravity direction (pitch/roll without GPS)
            g_body[0], g_body[1], g_body[2],
            # Delayed/jittered green-light vision target
            v["detected"],
            v["dx"], v["dy"],
            v["vdx"], v["vdy"],
            v["r_norm"],
            v["age_norm"],
            # Previous 4-fin action
            self.prev_action[0], self.prev_action[1], self.prev_action[2], self.prev_action[3],
            # Flight time fraction & rail status
            np.clip(float(self.d.time) / self.max_flight_s, 0.0, 1.5),
            on_rail,
        ], dtype=np.float32)
        return frame

    def _compute_aero_angles_rad(self) -> tuple[float, float]:
        """Compute true body-frame AoA and sideslip (rad) for stall penalty & Critic only."""
        R_body = self.d.xmat[self.body_id].reshape(3, 3)
        v_world = self.d.qvel[self.dof_adr : self.dof_adr + 3]
        wind_w = np.asarray(self.m.opt.wind, dtype=float)
        v_air_b = R_body.T @ (v_world - wind_w)
        # Forward nose is -Z_body; dorsal/pitch-up is +Y_body; starboard is +X_body
        v_fwd = max(float(-v_air_b[2]), 1.0)
        aoa = math.atan2(float(-v_air_b[1]), v_fwd)
        beta = math.atan2(float(v_air_b[0]), v_fwd)
        return aoa, beta

    def _build_obs(self) -> dict[str, np.ndarray]:
        actor_obs = np.concatenate(list(self.obs_history), axis=0).astype(np.float32)

        # Privileged 12-dim state for Asymmetric Critic ONLY (never seen by Actor / deployment)
        pos = self.d.xpos[self.body_id]
        vel = self.d.qvel[self.dof_adr : self.dof_adr + 3]
        rel = self.landing_target_world - pos
        dist = float(np.linalg.norm(rel))
        spd = float(np.linalg.norm(vel))
        cos_align = float(np.dot(vel / max(spd, 1e-6), rel / max(dist, 1e-6))) if spd > 0.5 else 0.0
        aoa, beta = self._compute_aero_angles_rad()
        wind_w = np.asarray(self.m.opt.wind, dtype=float)
        priv = np.array([
            np.clip(rel[0] / 25.0, -5.0, 5.0),
            np.clip(rel[1] / 25.0, -5.0, 5.0),
            np.clip(rel[2] / 25.0, -5.0, 5.0),
            np.clip(vel[0] / 25.0, -5.0, 5.0),
            np.clip(vel[1] / 25.0, -5.0, 5.0),
            np.clip(vel[2] / 25.0, -5.0, 5.0),
            np.clip(dist / 25.0, 0.0, 5.0),
            np.clip(cos_align, -1.0, 1.0),
            np.clip(aoa / 0.5, -5.0, 5.0),
            np.clip(beta / 0.5, -5.0, 5.0),
            np.clip(wind_w[0] / 3.0, -5.0, 5.0),
            np.clip(wind_w[1] / 3.0, -5.0, 5.0),
        ], dtype=np.float32)
        critic_obs = np.concatenate([actor_obs, priv], axis=0).astype(np.float32)
        return {"actor": actor_obs, "critic": critic_obs}

    @staticmethod
    def _base_reward_branch(step_info: dict) -> str:
        """Reward tier follows the touched geom, red-zone entry and impact height.
        Keep identical with gpu_dart_env.py and ship_launch_trial.py."""
        names = [str(g) for g in (step_info.get("first_contact_geoms") or [])]
        if any("base_landing_plate" in g for g in names):
            return "plate"
        if any(g.startswith(("base_upper_housing", "base_upper_wing")) for g in names):
            return "upper_impact"
        # The visual red zone (or a nose height at the red band at closest approach)
        # means a near-miss should be graded as red even if the touched geom is the
        # green lower support.
        if step_info.get("entered_red_zone"):
            return "upper_impact"
        if float(step_info.get("closest_nose_z_m", 0.0)) >= 0.87:
            return "upper_impact"
        return "lower"

    def compute_reward(self, step_info: dict) -> tuple[float, dict]:
        """Two-phase physics-informed reward matching real unpowered glider flight:
        - Phase 1 (Blind Ascent: vel_z > 0 and no vision lock):
            Stabilize body, brake roll/wobble, minimize fin drag, keep horizontal heading straight.
        - Phase 2 (Terminal Descent / Vision Lock):
            Sharp Zero-Effort Miss (d_perp + lateral d_lat) guidance onto top landing plate,
            plus sharp terminal proximity funnel (0.80 m / 0.25 m) and +150 plate hit bonus.
        """
        if step_info["on_rail"]:
            return 0.0, {"progress": 0.0, "vel_align": 0.0, "vision": 0.0,
                         "stability": 0.0, "smooth": 0.0, "terminal": 0.0}

        # 1. Potential-based range progress toward top landing plate
        r_prog = 0.8 * float(step_info["prev_dist_to_target"] - step_info["dist_to_target"])

        # 2. Two-phase boosted velocity-ray alignment onto top assembly
        is_ascent_blind = float(step_info.get("vel_z", 0.0)) > 0.0
        d_perp = float(step_info.get("d_perp_m", 5.0))
        d_lat = float(step_info.get("d_lat_m", 5.0))
        if is_ascent_blind:
            # Multi-scale lateral alignment so early -5 deg vision locks can pull laterally before apogee
            r_align = 0.65 * math.exp(-d_lat / 0.35) + 0.35 * math.exp(-d_lat / 0.15)
        else:
            # Near-range weighted multi-scale lateral (broad 0.55m + sharp 0.14m) + 3D velocity-vector alignment
            dist_now = float(step_info.get("dist_to_target", 10.0))
            near_w = 1.0 + 1.5 * math.exp(-dist_now / 5.0)
            r_align = near_w * (
                0.55 * math.exp(-d_perp / 0.30)
                + 0.75 * math.exp(-d_lat / 0.55)
                + 1.35 * math.exp(-d_lat / 0.14)
            )

        # 3. Sim2Real terminal vision reward (DESCENT ONLY, bounded weight 0.35/step, -5 deg tilt band)
        if step_info["vision_detected"] and (not is_ascent_blind):
            vdx = float(step_info.get("vis_vdx", 0.0))
            vdy = float(step_info.get("vis_vdy", 0.0))
            dy_err = max(0.0, abs(float(step_info["vis_dy"])) - 0.38)
            r_vis = (
                0.35
                * math.exp(-10.0 * (float(step_info["vis_dx"]) ** 2) - 8.0 * (dy_err * dy_err))
                * math.exp(-1.5 * (vdx * vdx) - 0.5 * (vdy * vdy))
            )
        else:
            r_vis = 0.0

        # 4. Roll-rate braking + upright bank penalty + relaxed descent maneuver penalties for agile lateral turns
        aoa_deg = abs(float(step_info.get("aoa_deg", 0.0)))
        stall_pen = -0.04 * max(0.0, aoa_deg - 14.0) / 10.0
        w_roll = abs(float(step_info["roll_rate_rad_s"]))
        w_norm = float(step_info["gyro_norm_rad_s"])
        bank_pen = -0.10 * (float(step_info.get("g_body_x", 0.0)) ** 2)
        if is_ascent_blind:
            r_stab = -0.095 * w_roll - 0.025 * min(w_roll * w_roll, 25.0) - 0.018 * w_norm + bank_pen + stall_pen
            r_smooth = -0.045 * float(step_info["action_delta_sq"]) - 0.045 * float(step_info["action_norm_sq"])
        else:
            r_stab = -0.095 * w_roll - 0.025 * min(w_roll * w_roll, 25.0) - 0.006 * w_norm + bank_pen + stall_pen
            r_smooth = -0.022 * float(step_info["action_delta_sq"]) - 0.008 * float(step_info["action_norm_sq"])

        # 6. Terminal rewards: only the top plate is a jackpot; red base boxes are a
        # small consolation; the green lower base and all misses are negative.
        # Keep identical with gpu_dart_env.py and ship_launch_trial.py.
        r_term = 0.0
        term = step_info["termination"]
        if term is not None:
            d_min = float(step_info["min_dist_to_target"])
            r_prox = (
                80.0 * math.exp(-0.5 * (d_min / 0.80) ** 2)
                + 160.0 * math.exp(-0.5 * (d_min / 0.30) ** 2)
                + 200.0 * math.exp(-0.5 * (d_min / 0.12) ** 2)
            )
            if term == "hit_target":
                # Top landing plate dominant jackpot (+800 ~ +1240)
                r_term = 800.0 + r_prox
            else:
                # Near-miss credit: bounded closeness to the plate without creating a
                # high-reward comfort zone on the base. Keep identical with
                # gpu_dart_env.py and ship_launch_trial.py.
                r_close = (
                    180.0 * math.exp(-0.5 * (d_min / 0.20) ** 2)
                    + 60.0 * math.exp(-0.5 * (d_min / 0.50) ** 2)
                )
                if term == "hit_base":
                    if self._base_reward_branch(step_info) == "upper_impact":
                        r_term = 20.0 + r_close      # red box: small tier bonus
                    else:
                        r_term = -5.0 + r_close      # green lower base
                elif d_min < 0.22 and float(step_info.get("closest_nose_z_m", 0.0)) >= 1.10:
                    # Symmetric over-plate near-miss credit (matches gpu_dart_env.py)
                    r_term = 20.0 + r_close
                else:
                    r_term = -40.0 - 30.0 * min(d_min, 5.0)

        if term is not None:
            # A terminal step only carries the terminal score.  In particular the
            # stability/smoothness terms must not be evaluated from the post-impact
            # state (CPU, GPU and replay use the same convention).
            r_prog = r_align = r_vis = r_stab = r_smooth = 0.0

        total = float(r_prog + r_align + r_vis + r_stab + r_smooth + r_term)
        terms = dict(progress=r_prog, vel_align=r_align, vision=r_vis,
                     stability=r_stab, smooth=r_smooth, terminal=r_term)
        return total, terms

    def step(self, action):
        act = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        # Queue 4-fin command through Nano -> STM32 Downlink UART (delay + jitter + packet drop, counted ONCE)
        t_now = float(self.d.time)
        if self.cmd_drop_prob <= 0.0 or float(self._cmd_rng.random()) >= self.cmd_drop_prob:
            jit = float(self._cmd_rng.uniform(-self.cmd_jitter_s, self.cmd_jitter_s)) if self.cmd_jitter_s > 0.0 else 0.0
            deliver_t = t_now + max(0.0, self.cmd_delay_s + jit)
            self.action_queue.append((deliver_t, act.copy()))

        n_substeps = max(1, int(round(self.control_dt / float(self.m.opt.timestep))))
        dt = float(self.m.opt.timestep)
        termination = None
        contact_geom_ids = set()

        for _ in range(n_substeps):
            t = float(self.d.time)
            self.weather.apply(self.m, t)

            # Deliver delayed 4-fin action to 330 Hz servo bank (mapped via 4-DOF decoupled X-basis)
            while self.action_queue and self.action_queue[0][0] <= t + 1e-12:
                _, arrived_act = self.action_queue.popleft()
                if self.rail is not None and self.rail.on_rail:
                    self.servos.set_command_deg(np.zeros(4, dtype=float))
                else:
                    fin_norm = decoupled_action_to_fins(arrived_act)
                    self.servos.set_command_deg(fin_norm * self.servos.limit_deg)

            fin_deg = self.servos.step(t, dt)
            self.d.ctrl[self.fin_actuators] = self.fin_neutral_rad + np.radians(fin_deg)

            if self.rail is not None and self.rail.on_rail:
                released = self.rail.step_on_rail(self.d, dt)
                self.d.time = t + dt
                if released:
                    tip = self.tip_off_deg_s.copy()
                    tip[0] += self.rail.hook_release_pitch_rate_deg_s()
                    self.d.qvel[self.dof_adr + 3 : self.dof_adr + 6] = np.radians(tip)
                mujoco.mj_forward(self.m, self.d)
            else:
                if self.rail is not None:
                    self.rail.keep_slider_parked(self.d)
                apply_aerodynamics(self.m, self.d)
                mujoco.mj_step(self.m, self.d)
                if self.rail is not None:
                    self.rail.keep_slider_parked(self.d)

            # 200 Hz IMU sampling -> 50 Hz DLPF -> SPI + Uplink UART delay buffer (all IMU channels delayed together)
            imu_row = self.imu_sampler.sample(self.d)
            if imu_row is not None:
                t_cur = float(self.d.time)
                g_raw = np.array([imu_row["measured_gyro_x"], imu_row["measured_gyro_y"], imu_row["measured_gyro_z"]], dtype=float)
                a_raw = np.array([imu_row["measured_accel_x"], imu_row["measured_accel_y"], imu_row["measured_accel_z"]], dtype=float)
                self.imu_spi.push(t_cur, g_raw)
                g_filt = self.imu_spi.poll(t_cur)
                if g_filt is None:
                    g_filt = g_raw
                R_now = self.d.xmat[self.body_id].reshape(3, 3)
                g_b = R_now.T @ np.array([0.0, 0.0, -1.0], dtype=float)
                if self.domain_randomization and self.curriculum_level > 0.0:
                    # ~0.5 deg attitude estimation noise on onboard IMU complementary filter
                    g_b = g_b + self._imu_rng.normal(0.0, 0.008 * self.curriculum_level, size=3)
                    g_b = g_b / max(float(np.linalg.norm(g_b)), 1e-8)
                jit_u = float(self._imu_rng.uniform(-self.cmd_jitter_s, self.cmd_jitter_s)) if self.cmd_jitter_s > 0.0 else 0.0
                self.imu_packet_queue.append((t_cur + max(0.0, self.imu_uplink_delay_s + jit_u), g_filt, a_raw, g_b))
            t_cur = float(self.d.time)
            while self.imu_packet_queue and self.imu_packet_queue[0][0] <= t_cur + 1e-12:
                _, g_rx, a_rx, gb_rx = self.imu_packet_queue.popleft()
                self.last_gyro = g_rx
                self.last_accel = a_rx
                self.last_g_body = gb_rx

            # Fast analytic pinhole vision update (ALWAYS tracks the green circle light beacon)
            pos = self.d.xpos[self.body_id]
            xmat = self.d.xmat[self.body_id].reshape(3, 3)
            self.last_vis = self.vision.step(float(self.d.time), pos, xmat, self.green_light_world)

            # High-rate (1 kHz) closest nose-tip tracking near the base
            if pos[1] > float(self.target_world[1]) - 2.5:
                nose_sub = pos + xmat @ np.array([0.0, 0.0, -0.095], dtype=float)
                d_sub = float(np.linalg.norm(nose_sub - self.landing_target_world))
                if d_sub < self.min_dist_to_target:
                    self.min_dist_to_target = d_sub
                    self.closest_rel_xyz = (nose_sub - self.landing_target_world).copy()
                if (
                    abs(float(nose_sub[0]) - float(self.landing_target_world[0])) <= 0.48
                    and abs(float(nose_sub[1]) - (float(self.landing_target_world[1]) + 0.03)) <= 0.16
                    and 0.87 <= float(nose_sub[2]) <= 1.25
                ):
                    self.entered_red_zone = True

            # Check contact / termination (only after leaving rail); prioritize hit_target > hit_base > hit_ground
            if self.rail is None or not self.rail.on_rail:
                if self.d.ncon > 0:
                    hit_target_c = False
                    hit_base_c = False
                    hit_ground_c = False
                    for c in self.d.contact:
                        b1 = self.m.geom_bodyid[c.geom1]
                        b2 = self.m.geom_bodyid[c.geom2]
                        if (b1 in self.ship_bodies) != (b2 in self.ship_bodies):
                            other = c.geom2 if b1 in self.ship_bodies else c.geom1
                            contact_geom_ids.add(other)
                            if other == self.plate_geom_id:
                                hit_target_c = True
                            elif other == self.floor_geom_id:
                                hit_ground_c = True
                            else:
                                hit_base_c = True
                    if hit_target_c:
                        termination = "hit_target"
                    elif hit_base_c:
                        termination = "hit_base"
                    elif hit_ground_c:
                        termination = "hit_ground"
                if termination is None:
                    if pos[2] <= 0.08:
                        termination = "hit_ground"
                    elif pos[1] > float(self.target_world[1]) + 2.5:
                        termination = "overshot"
                if termination is not None:
                    break

        pos = self.d.xpos[self.body_id].copy()
        R_body = self.d.xmat[self.body_id].reshape(3, 3)
        # Measure distance using nose-tip position (-0.095m along Z_body) to remove the +18 cm body-length floor
        nose_pos = pos + R_body @ np.array([0.0, 0.0, -0.095], dtype=float)
        dist = float(np.linalg.norm(nose_pos - self.target_world))
        d_plate_nose = float(np.linalg.norm(nose_pos - self.landing_target_world))
        if d_plate_nose < self.min_dist_to_target:
            self.min_dist_to_target = d_plate_nose
            self.closest_rel_xyz = (nose_pos - self.landing_target_world).copy()

        terminated = termination is not None
        truncated = (not terminated) and (float(self.d.time) >= self.max_flight_s)
        if truncated:
            termination = "timeout"

        g_body = R_body.T @ np.array([0.0, 0.0, -1.0], dtype=float)
        vel = self.d.qvel[self.dof_adr : self.dof_adr + 3]
        spd = float(np.linalg.norm(vel))
        rel_vec = self.target_world - nose_pos
        v_hat = vel / max(spd, 1e-6)
        vel_align_cos = float(np.dot(v_hat, rel_vec / max(dist, 1e-6))) if spd > 0.5 else 0.0
        t_go = min(0.35, max(0.0, dist / max(spd, 4.0)))
        z_lead = min(0.28, 0.5 * 4.5 * t_go * t_go) if float(vel[2]) <= 0.0 else 0.0
        rel_aim = rel_vec.copy()
        rel_aim[2] += z_lead
        proj = max(0.0, float(np.dot(rel_aim, v_hat)))
        d_perp_m = float(np.linalg.norm(rel_aim - proj * v_hat)) if spd > 0.5 else dist
        v_xy_n = float(math.hypot(vel[0], vel[1]))
        d_lat_m = abs(float(rel_vec[0] * vel[1] - rel_vec[1] * vel[0])) / max(v_xy_n, 1e-6) if v_xy_n > 0.5 else dist
        aoa_rad, _ = self._compute_aero_angles_rad()
        step_info = dict(
            sim_time_s=float(self.d.time),
            pos_world_m=pos.tolist(),
            nose_z_m=float(nose_pos[2]),
            closest_nose_z_m=float(self.landing_target_world[2] + self.closest_rel_xyz[2]),
            entered_red_zone=bool(self.entered_red_zone),
            dist_to_target=dist,
            prev_dist_to_target=self.prev_dist_to_target,
            min_dist_to_target=self.min_dist_to_target,
            closest_rel_xyz=self.closest_rel_xyz.tolist(),
            vel_align_cos=vel_align_cos,
            vel_z=float(vel[2]),
            d_perp_m=d_perp_m,
            d_lat_m=d_lat_m,
            aoa_deg=float(math.degrees(aoa_rad)),
            termination=termination,
            is_success=(termination == "hit_target"),
            is_base_hit=(termination in ("hit_target", "hit_base")),
            vision_detected=bool(self.last_vis["detected"] > 0.5),
            vis_dx=float(self.last_vis["dx"]),
            vis_dy=float(self.last_vis["dy"]),
            vis_vdx=float(self.last_vis["vdx"]),
            vis_vdy=float(self.last_vis["vdy"]),
            on_rail=bool(self.rail is not None and self.rail.on_rail),
            roll_rate_rad_s=float(self.last_gyro[2]),
            gyro_norm_rad_s=float(np.linalg.norm(self.last_gyro)),
            g_body_x=float(g_body[0]),
            action_delta_sq=float(np.sum((act - self.prev_action) ** 2)),
            action_norm_sq=float(np.sum(act ** 2)),
            first_contact_geoms=[
                self.m.geom(gid).name or f"geom_{gid}" for gid in sorted(contact_geom_ids)
            ],
        )
        reward, reward_terms = self.compute_reward(step_info)
        step_info["reward_terms"] = reward_terms
        if termination is not None:
            step_info["terminal_nose_rel_xyz_m"] = (nose_pos - self.landing_target_world).tolist()
            if termination == "hit_base":
                step_info["base_reward_branch"] = self._base_reward_branch(step_info)
        self.prev_dist_to_target = dist
        self.prev_action = act.copy()
        self.obs_history.append(self._build_actor_frame())
        obs = self._build_obs()
        return obs, float(reward), terminated, truncated, step_info
