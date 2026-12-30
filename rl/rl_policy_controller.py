"""Closed-loop RL PPO policy controller compatible with LaunchSession & 3D MuJoCo viewer."""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from collections import deque
import json
from pathlib import Path
import pickle
import numpy as np
import mujoco

from dart_rl_env import FastPinholeVision, decoupled_action_to_fins
from front_camera import settings as camera_settings
from stm32_flight_controller import DigitalServoBank330Hz
from vision_mcu_link import Stm32ImuSpiReceiver


class RlPolicyFlightLoop:
    """Runs a trained SB3 PPO model + VecNormalize stats inside ship_launch_trial.py."""

    def __init__(
        self,
        model_dir: str | Path,
        link_cfg: dict,
        tag: str = "best",
        seed: int = 0,
        control_hz: float = 50.0,
        max_flight_s: float = 3.5,
        invert_180: bool = True,
    ):
        import torch
        from stable_baselines3 import PPO
        import train_rl  # noqa: F401 - register AsymmetricActorCriticPolicy for PPO.load()

        # Keep CPU inference single-threaded (<0.2 ms) so 3D viewer never thrashes against 12 training workers
        torch.set_num_threads(1)

        self.model_dir = Path(model_dir).resolve()
        self.tag = str(tag)
        self.link_cfg = dict(link_cfg or {})
        self.seed = int(seed)
        self.control_hz = float(control_hz)
        self.control_dt = 1.0 / self.control_hz
        self.max_flight_s = float(max_flight_s)
        self.invert_180 = bool(invert_180)
        self.mode = f"rl_{self.tag}"

        self.is_hierarchical = False
        self.step_on_rail = True
        self.trained_fin_neutral_mode = "cad_zero"
        self.mixer_version = 1
        hier_path = self.model_dir / f"{self.tag}_outer_loop.pt"
        model_path = self.model_dir / f"{self.tag}_model.zip"
        norm_path = self.model_dir / f"{self.tag}_vecnorm.pkl"
        if hier_path.exists() and (not model_path.exists()):
            self.is_hierarchical = True
            self.use_decoupled_x_basis = True
            self.is_dict_obs = True
            self.obs_frame_dim = 22
            outer_ckpt = torch.load(str(hier_path), map_location="cpu")
            inner_path = Path(outer_ckpt["inner_ckpt"])
            if not inner_path.exists():
                inner_path = self.model_dir.parent / inner_path.parent.name / inner_path.name
            inner_ckpt = torch.load(str(inner_path), map_location="cpu")

            self.obs_stack = int(outer_ckpt.get("obs_stack", 10))
            self.critic_dim = 0
            self.obs_history: deque = deque(maxlen=self.obs_stack)
            self._outer_feature_version = int(outer_ckpt.get("outer_feature_version", 1))
            self.trained_fin_neutral_mode = str(outer_ckpt.get("fin_neutral_mode", "cad_zero"))
            self.mixer_version = int(outer_ckpt.get("mixer_version", 1))
            self._mask_t_air = bool(outer_ckpt.get("mask_t_air", False))
            self._outer_arch = str(outer_ckpt.get("arch", "mlp"))
            outer_hid = int(outer_ckpt.get("outer_hidden_dim", 128))
            if self._outer_arch == "gru_v1":
                gru_in = int(outer_ckpt.get("gru_in_dim", 33))
                gru_hid = int(outer_ckpt.get("gru_hidden_dim", 128))
                self._outer_gru_in = gru_in
                self._outer_gru_hid = gru_hid
                self._outer_enc = torch.nn.Sequential(
                    torch.nn.Linear(gru_in, gru_hid),
                    torch.nn.LayerNorm(gru_hid),
                    torch.nn.Tanh(),
                )
                self._outer_gru = torch.nn.GRU(gru_hid, gru_hid, num_layers=1)
                self._outer_head_mlp = torch.nn.Sequential(
                    torch.nn.Linear(gru_hid, gru_hid),
                    torch.nn.Tanh(),
                )
                self._outer_head = torch.nn.Linear(gru_hid, 2)
                self._outer_enc.load_state_dict(outer_ckpt["enc_state_dict"])
                self._outer_gru.load_state_dict(outer_ckpt["gru_state_dict"])
                self._outer_head_mlp.load_state_dict(outer_ckpt["head_mlp_state_dict"])
                self._outer_head.load_state_dict(outer_ckpt["action_net_state_dict"])
                self._outer_enc.eval(); self._outer_gru.eval(); self._outer_head_mlp.eval(); self._outer_head.eval()
                self._outer_net = None
                self._outer_gru_h = torch.zeros((1, 1, gru_hid), dtype=torch.float32)
            else:
                self._outer_net = torch.nn.Sequential(
                    torch.nn.Linear(int(outer_ckpt["actor_dim"]), outer_hid),
                    torch.nn.Tanh(),
                    torch.nn.Linear(outer_hid, outer_hid),
                    torch.nn.Tanh(),
                )
                self._outer_head = torch.nn.Linear(outer_hid, 2)
                self._outer_net.load_state_dict(outer_ckpt["policy_net_state_dict"])
                self._outer_head.load_state_dict(outer_ckpt["action_net_state_dict"])
                self._outer_net.eval(); self._outer_head.eval()
                self._outer_gru_h = None
            self._outer_mean = outer_ckpt["actor_mean"].numpy().astype(np.float64)
            self._outer_std = np.sqrt(outer_ckpt["actor_var"].numpy().astype(np.float64) + 1e-8)

            self._inner_stack = int(inner_ckpt.get("obs_stack", 6))
            self._inner_frame_dim = int(inner_ckpt.get("obs_frame_dim", 15))
            self._cmd_accel_max = float(inner_ckpt.get("cmd_accel_max", 3.5))
            self._inner_history: deque = deque(maxlen=self._inner_stack)
            self._inner_net = torch.nn.Sequential(
                torch.nn.Linear(int(inner_ckpt["actor_dim"]), 128),
                torch.nn.Tanh(),
                torch.nn.Linear(128, 128),
                torch.nn.Tanh(),
            )
            self._inner_head = torch.nn.Linear(128, 4)
            self._inner_net.load_state_dict(inner_ckpt["policy_net_state_dict"])
            self._inner_head.load_state_dict(inner_ckpt["action_net_state_dict"])
            self._inner_net.eval(); self._inner_head.eval()
            self._inner_mean = inner_ckpt["actor_mean"].numpy().astype(np.float64)
            self._inner_std = np.sqrt(inner_ckpt["actor_var"].numpy().astype(np.float64) + 1e-8)
            self.model = None
            self.obs_rms = None
            self.clip_obs = 10.0
            self.epsilon = 1e-8
        else:
            if not model_path.exists():
                raise FileNotFoundError(f"RL model not found: {model_path}")

            self.model = PPO.load(str(model_path), device="cpu")
            self.use_decoupled_x_basis = False
            st_path = self.model_dir / "train_state.json"
            if st_path.exists():
                try:
                    st = json.loads(st_path.read_text(encoding="utf-8"))
                    self.use_decoupled_x_basis = (st.get("action_space") == "x_decoupled_4dof")
                except Exception:
                    pass
            self.is_dict_obs = hasattr(self.model.observation_space, "spaces") and "actor" in self.model.observation_space.spaces
            self.obs_frame_dim = 22
            if self.is_dict_obs:
                actor_dim = int(self.model.observation_space["actor"].shape[0])
                self.critic_dim = int(self.model.observation_space["critic"].shape[0])
                self.obs_stack = max(1, actor_dim // self.obs_frame_dim)
            else:
                self.critic_dim = 0
                self.obs_stack = 1
            self.obs_history: deque = deque(maxlen=self.obs_stack)

            self.obs_rms = None
            self.clip_obs = 10.0
            self.epsilon = 1e-8
            if norm_path.exists():
                with norm_path.open("rb") as f:
                    vn = pickle.load(f)
                if hasattr(vn, "obs_rms") and vn.obs_rms is not None:
                    self.obs_rms = vn.obs_rms
                    self.clip_obs = float(getattr(vn, "clip_obs", 10.0))
                    self.epsilon = float(getattr(vn, "epsilon", 1e-8))

        self.vision = FastPinholeVision(camera_settings())
        self.servos = DigitalServoBank330Hz(self.link_cfg)
        self.mcu = self  # Compatibility shim for HUD reading controller.mcu.servos.actual_deg
        self.imu_spi = Stm32ImuSpiReceiver(
            delay_ms=0.0,
            jitter_ms=0.0,
            dlpf_hz=50.0,
            seed=self.seed ^ 0x535049,
        )
        self.reset()

    def reset(self):
        self.servos = DigitalServoBank330Hz(self.link_cfg)
        self.imu_spi.reset()
        uart_delay_ms = float(self.link_cfg.get("link_delay_ms", 5.0))
        uart_jitter_ms = float(self.link_cfg.get("link_jitter_ms", 1.5))
        imu_spi_ms = float(self.link_cfg.get("imu_delay_ms", 3.5))
        self.imu_uplink_delay_s = (imu_spi_ms + uart_delay_ms) / 1000.0
        if getattr(self, "_outer_arch", "mlp") == "gru_v1":
            self._outer_gru_h = torch.zeros((1, 1, self._outer_gru_hid), dtype=torch.float32)
        self.cmd_delay_s = uart_delay_ms / 1000.0
        self.cmd_jitter_s = uart_jitter_ms / 1000.0
        self.cmd_drop_prob = float(self.link_cfg.get("drop_probability", 0.0))

        self.imu_packet_queue = deque()
        self.action_queue = deque()
        self._rng = np.random.default_rng(self.seed ^ 0x524C3344)

        from simulation_randomization import settings as rand_settings
        from warp_link_settings import runtime_config as warp_runtime_config
        _rand_cfg = rand_settings()
        _pc_nom = _rand_cfg.get("perception_and_contact", {})
        _lr_cfg = warp_runtime_config(_rand_cfg)
        _cam_fps = float(_rand_cfg.get("camera_randomization", {}).get("capture_fps", 80.0))
        _cam_p_nom = float(self.link_cfg.get("camera_pitch_offset_deg", _pc_nom.get("camera_pitch_offset_deg", {}).get("value", 0.0)))
        _cam_y_nom = float(self.link_cfg.get("camera_yaw_offset_deg", _pc_nom.get("camera_yaw_offset_deg", {}).get("value", 0.0)))
        self.vision.reset(
            seed=self.seed ^ 0x564953,
            fps=_cam_fps,
            base_delay_ms=float(_lr_cfg["vision_delay_ms"]),
            detect_load_ms=float(_lr_cfg["detect_load_ms"]),
            uart_delay_ms=0.0,
            pixel_jitter_px=float(self.link_cfg.get("vision_pixel_jitter_px", 1.5)),
            dropout_prob=float(self.link_cfg.get("vision_dropout_prob", 0.03)),
            cam_pitch_off_deg=_cam_p_nom,
            cam_yaw_off_deg=_cam_y_nom,
            invert_180=self.invert_180,
            tx_hz=float(_lr_cfg["vision_tx_hz"]),
        )
        self.prev_action = np.zeros(4, dtype=np.float64)
        self._last_target_deg = np.zeros(4, dtype=np.float64)
        self.last_gyro = np.zeros(3, dtype=np.float64)
        self.last_accel = np.zeros(3, dtype=np.float64)
        self.last_g_body = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self.last_vis = dict(detected=0.0, dx=0.0, dy=0.0, vdx=0.0, vdy=0.0, r_norm=0.0, age_norm=1.0)
        self.obs_history.clear()
        if getattr(self, "is_hierarchical", False):
            self._inner_history.clear()
            self._v_launch_int = 0.0
            self._t_air = 0.0
            self._drag_decel_ema = 0.0
            self._lam_dot_x = 0.0
            self._lam_dot_y = 0.0
            self._vis_r_dot = 0.0
            self._vis_mem_dx = 0.0
            self._vis_mem_dy = 0.0
            self._vis_mem_r = 0.0
            self._plate_mem_dx = 0.0
            self._plate_mem_dy = 0.0
            self._vis_seen_ever = 0.0
            self._prev_outer_cmd = np.zeros(2, dtype=np.float64)
            _cs = camera_settings()
            _cw = float(_cs["width"]); _ch = float(_cs["height"])
            _fx = float(_cs["sensor"]["fx"]); _fy = float(_cs["sensor"]["fy"])
            self._cam_sx = 5.0 * (_cw / (2.0 * _fx))
            self._cam_sy = 5.0 * (_ch / (2.0 * _fy))
            self._cam_half_w_over_fx = 0.5 * _cw / _fx
            self._cam_half_h_over_fy = 0.5 * _ch / _fy
            self._cam_2fx_over_w = 2.0 * _fx / _cw
            self._cam_2fy_over_h = 2.0 * _fy / _ch
            self._cam_fx_r = _fx * float(self.vision.target_radius_m)
            self._gyro_sign_x = 1.0 if self.invert_180 else -1.0
            self._gyro_sign_y = -1.0 if self.invert_180 else 1.0
            # Nominal camera rotation in body frame (100% onboard mounting angle, matches outer_loop_env.py)
            _cp_r = np.radians(float(_pc_nom.get("camera_pitch_offset_deg", {}).get("value", -5.0)))
            _cy_r = np.radians(float(_pc_nom.get("camera_yaw_offset_deg", {}).get("value", 0.0)))
            _cp, _sp = float(np.cos(_cp_r)), float(np.sin(_cp_r))
            _cy, _sy = float(np.cos(_cy_r)), float(np.sin(_cy_r))
            _Rp = np.array([[1.0, 0.0, 0.0], [0.0, _cp, -_sp], [0.0, _sp, _cp]], dtype=np.float64)
            _Ry = np.array([[_cy, 0.0, _sy], [0.0, 1.0, 0.0], [-_sy, 0.0, _cy]], dtype=np.float64)
            _Rcb = _Ry @ _Rp
            if self.invert_180:
                _Rcb = np.diag([-1.0, -1.0, 1.0]) @ _Rcb
            self._R_cam_nom_T = _Rcb.T.copy()
        self.frozen_on_impact = False
        self._next_ctrl_t = self.control_dt
        self._last_step_t = -1.0
        self._body_id = None
        self._dof_adr = 0
        self._prev_v_origin = None
        self._green_world = None
        self._rail_slider_id = None

    def prepare_launch(self, m, d, on_rail: bool = True):
        """Initialize model IDs, initial velocity baseline, and t=0 obs/inner history before the first tick."""
        self._init_model_ids(m, d, on_rail=on_rail)

    def _init_model_ids(self, m, d, on_rail: bool | None = None):
        if self._body_id is not None:
            return
        self._body_id = m.body("base_link").id
        j_id = int(m.body_jntadr[self._body_id])
        self._dof_adr = int(m.jnt_dofadr[j_id]) if j_id >= 0 else 0
        self._rail_slider_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "rail_slider_slide")
        if self._rail_slider_id < 0:
            self._rail_slider_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "launch_rail_slider_slide")
        if on_rail is None:
            init_on_rail = bool(
                self._rail_slider_id is not None
                and self._rail_slider_id >= 0
                and d.qpos[int(m.jnt_qposadr[self._rail_slider_id])] < 0.495
                and float(d.time) < 0.25
            )
        else:
            init_on_rail = bool(on_rail)
        # When starting on the launch rail (including fallback if called after the first 1ms rail step),
        # baseline v_origin is 0 so the first IMU sample captures the true catapult acceleration (matching Warp GPU & ICM-42688-P).
        if init_on_rail and float(d.time) <= 0.0025:
            self._prev_v_origin = np.zeros(3, dtype=np.float64)
        else:
            self._prev_v_origin = d.qvel[self._dof_adr : self._dof_adr + 3].copy()
        is_outpost = "outpost" in str(getattr(self, "model_dir", "")).lower()
        try:
            st_p = Path(getattr(self, "model_dir", "")) / "train_state.json"
            if st_p.exists():
                import json as _json
                if str(_json.loads(st_p.read_text(encoding="utf-8")).get("target_mode", "")).lower() == "outpost":
                    is_outpost = True
        except Exception:
            pass
        site_name = "outpost_green_light" if is_outpost else "base_green_light_center"
        plate_name = "outpost_landing_plate" if is_outpost else "base_landing_plate"
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site_name)
        self._green_sid = int(sid)
        self._green_plate_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, plate_name))
        self._is_outpost_target = bool(is_outpost)
        if sid >= 0:
            self._green_world = d.site_xpos[sid].copy()
        else:
            gid = self._green_plate_gid
            if gid >= 0:
                self._green_world = d.geom_xpos[gid].copy() + (np.array([0.0, -0.0977, -0.0740]) if is_outpost else np.zeros(3))
            else:
                self._green_world = np.array([0.0, 12.0, 1.5])
        print(f"[RL Controller] target={'OUTPOST' if is_outpost else 'BASE'} | green_world={np.round(self._green_world, 3)}", flush=True)
        R_init = d.xmat[self._body_id].reshape(3, 3)
        self.last_g_body = R_init.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        # Pre-fill t=0 obs_history & _inner_history to match Warp GPU reset_all() exactly
        # (prevents t=20ms first-control-step from stamping a single in-flight/on-rail sample across all 10 history frames).
        if not self.obs_history:
            f0 = self._build_obs(0.0, init_on_rail)
            if getattr(self, "is_hierarchical", False) and getattr(self, "_outer_feature_version", 1) >= 2:
                f0 = f0.copy()
                f0[20] = 0.0
            for _ in range(self.obs_stack):
                self.obs_history.append(f0.copy())
        if getattr(self, "is_hierarchical", False) and not self._inner_history:
            in0 = np.array([
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                self.last_g_body[0], self.last_g_body[1], self.last_g_body[2],
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
            ], dtype=np.float64)
            for _ in range(self._inner_stack):
                self._inner_history.append(in0.copy())

    def _normalize_array(self, arr: np.ndarray, rms) -> np.ndarray:
        if rms is None:
            return arr.astype(np.float32)
        mean = np.asarray(rms.mean, dtype=np.float64)
        var = np.asarray(rms.var, dtype=np.float64)
        normed = (arr.astype(np.float64) - mean) / np.sqrt(var + self.epsilon)
        return np.clip(normed, -self.clip_obs, self.clip_obs).astype(np.float32)

    def _build_policy_input(self, sim_time_s: float, on_rail: bool):
        frame = self._build_obs(sim_time_s, on_rail)
        if not self.obs_history:
            for _ in range(self.obs_stack):
                self.obs_history.append(frame.copy())
        else:
            self.obs_history.append(frame)

        if self.is_dict_obs:
            actor_raw = np.concatenate(list(self.obs_history), axis=0).astype(np.float32)
            actor_rms = self.obs_rms.get("actor") if isinstance(self.obs_rms, dict) else None
            actor_norm = self._normalize_array(actor_raw, actor_rms)
            # Critic input is unused by Actor during inference; pass zeros (100% Sim2Real!)
            critic_dummy = np.zeros(self.critic_dim, dtype=np.float32)
            return {"actor": actor_norm, "critic": critic_dummy}
        return self._normalize_array(frame, self.obs_rms)

    def _build_obs(self, sim_time_s: float, on_rail: bool) -> np.ndarray:
        g_body = self.last_g_body
        v = self.last_vis
        obs = np.array([
            np.clip(self.last_gyro[0] / 5.0, -5.0, 5.0),
            np.clip(self.last_gyro[1] / 5.0, -5.0, 5.0),
            np.clip(self.last_gyro[2] / 5.0, -5.0, 5.0),
            np.clip(self.last_accel[0] / 30.0, -5.0, 5.0),
            np.clip(self.last_accel[1] / 30.0, -5.0, 5.0),
            np.clip(self.last_accel[2] / 30.0, -5.0, 5.0),
            g_body[0], g_body[1], g_body[2],
            v["detected"],
            v["dx"], v["dy"],
            v["vdx"], v["vdy"],
            v["r_norm"],
            v["age_norm"],
            self.prev_action[0], self.prev_action[1], self.prev_action[2], self.prev_action[3],
            np.clip(float(sim_time_s) / self.max_flight_s, 0.0, 1.5),
            1.0 if on_rail else 0.0,
        ], dtype=np.float32)
        return obs

    def freeze_on_impact(self):
        """Freeze RL policy inference and center fins cleanly after first impact."""
        self.frozen_on_impact = True
        self.action_queue.clear()
        self.prev_action = np.zeros(4, dtype=np.float64)
        self._last_target_deg = np.zeros(4, dtype=np.float64)
        self.servos.set_command_deg(self._last_target_deg)

    def step(self, m, d, sim_time_s: float, dt_s: float, imu_row=None, on_rail_override: bool | None = None):
        self._init_model_ids(m, d, on_rail=on_rail_override)
        t_cur = float(sim_time_s)
        if t_cur <= self._last_step_t + 1e-12:
            # Skip duplicate same-timestamp call on the rail-release -> free-flight handoff tick
            return np.radians(self.servos.actual_deg)
        self._last_step_t = t_cur
        if self.frozen_on_impact:
            self._last_target_deg = np.zeros(4, dtype=np.float64)
            self.servos.set_command_deg(self._last_target_deg)
            fin_deg = self.servos.step(t_cur, float(dt_s))
            return np.radians(fin_deg)

        # Exact on-rail state from LaunchSession if provided, else fallback to slider position
        if on_rail_override is not None:
            on_rail = bool(on_rail_override)
        else:
            on_rail = False
            if self._rail_slider_id is not None and self._rail_slider_id >= 0:
                qadr = int(m.jnt_qposadr[self._rail_slider_id])
                on_rail = bool(d.qpos[qadr] < 0.495 and t_cur < 0.25)

        # True base-origin proper acceleration (a_world - g) in body frame:
        # avoids MuJoCo mj_forward's unphysical explicit-qacc fin-actuator spike on CPU
        # and matches both Warp GPU training and real ICM-42688-P (16g full-scale limit).
        v_origin_now = d.qvel[self._dof_adr : self._dof_adr + 3].copy()
        a_kin_world = (v_origin_now - self._prev_v_origin) / max(float(dt_s), 1e-6)
        self._prev_v_origin = v_origin_now

        # 1. Push IMU sample through 50 Hz DLPF + SPI + Uplink UART delay buffer
        if imu_row is not None:
            if "measured_gyro_x" in imu_row:
                g_raw = np.array([imu_row["measured_gyro_x"], imu_row["measured_gyro_y"], imu_row["measured_gyro_z"]], dtype=np.float64)
            else:
                g_raw = np.asarray(imu_row.get("imu_gyro_rad_s", imu_row.get("gyro_rad_s", [0.0, 0.0, 0.0])), dtype=np.float64)
            R_now = d.xmat[self._body_id].reshape(3, 3)
            a_phys = R_now.T @ (a_kin_world - np.array([0.0, 0.0, -9.81], dtype=np.float64))
            # Preserve real ICM-42688-P noise & bias from imu_row when truth_accel is available
            if "measured_accel_x" in imu_row and "truth_accel_x" in imu_row and not on_rail:
                a_err = np.array([
                    imu_row["measured_accel_x"] - imu_row["truth_accel_x"],
                    imu_row["measured_accel_y"] - imu_row["truth_accel_y"],
                    imu_row["measured_accel_z"] - imu_row["truth_accel_z"],
                ], dtype=np.float64)
                # Ignore err if truth_accel itself was saturated by explicit-qacc spike
                if np.all(np.abs(a_err) < 5.0):
                    a_phys = a_phys + a_err
            # Enforce ICM-42688-P 16g full-scale saturation (exact match to Warp GPU & hardware)
            a_raw = np.clip(a_phys, -156.9064, 156.9064)
            self.imu_spi.push(t_cur, g_raw)
            g_filt = self.imu_spi.poll(t_cur)
            if g_filt is None:
                g_filt = g_raw
            g_b = R_now.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            jit_u = float(self._rng.uniform(-self.cmd_jitter_s, self.cmd_jitter_s)) if self.cmd_jitter_s > 0.0 else 0.0
            self.imu_packet_queue.append((t_cur + max(0.0, self.imu_uplink_delay_s + jit_u), g_filt, a_raw, g_b))

        while self.imu_packet_queue and self.imu_packet_queue[0][0] <= t_cur + 1e-12:
            _, g_rx, a_rx, gb_rx = self.imu_packet_queue.popleft()
            self.last_gyro = g_rx
            self.last_accel = a_rx
            self.last_g_body = gb_rx

        # 2. Update analytic pinhole vision (same observation model as RL training; tracks live base slider!)
        if getattr(self, "_green_sid", -1) >= 0:
            self._green_world = d.site_xpos[self._green_sid].copy()
        pos = d.xpos[self._body_id]
        xmat = d.xmat[self._body_id].reshape(3, 3)
        self.last_vis = self.vision.step(t_cur, pos, xmat, self._green_world)

        # 3. Run 50 Hz RL PPO policy inference (end-to-end SB3 or Stage 1+2 hierarchical)
        if t_cur + 1e-9 >= self._next_ctrl_t:
            while self._next_ctrl_t <= t_cur + 1e-9:
                self._next_ctrl_t += self.control_dt
            if self.is_hierarchical:
                import torch
                frame = self._build_obs(t_cur, on_rail)
                fv = getattr(self, "_outer_feature_version", 1)
                if fv >= 2:
                    # Mask absolute sim_time & update 100% onboard flight-memory features
                    frame = frame.copy()
                    frame[20] = 0.0
                    a_fwd = float(np.clip(-self.last_accel[2], 0.0, 600.0))
                    if on_rail:
                        self._v_launch_int += a_fwd * self.control_dt
                        self._t_air = 0.0
                        self._drag_decel_ema = 0.0
                    else:
                        self._t_air += self.control_dt
                        drag_n = float(np.clip(self.last_accel[2] / 5.0, -3.0, 5.0))
                        self._drag_decel_ema = 0.88 * self._drag_decel_ema + 0.12 * drag_n
                    v = self.last_vis
                    det = bool(v["detected"] > 0.5)
                    if det:
                        raw_lx = float(np.clip(self._cam_sx * v["vdx"] + self._gyro_sign_x * self.last_gyro[1], -3.0, 3.0))
                        raw_ly = float(np.clip(self._cam_sy * v["vdy"] + self._gyro_sign_y * self.last_gyro[0], -3.0, 3.0))
                        self._lam_dot_x = 0.55 * self._lam_dot_x + 0.45 * raw_lx
                        self._lam_dot_y = 0.55 * self._lam_dot_y + 0.45 * raw_ly
                        if self._vis_mem_r > 0.005:
                            raw_rdot = float(np.clip((float(v["r_norm"]) - self._vis_mem_r) / self.control_dt, -3.0, 3.0))
                            self._vis_r_dot = 0.60 * self._vis_r_dot + 0.40 * raw_rdot
                        else:
                            self._vis_r_dot *= 0.85
                        if fv >= 3:
                            r_px = max(float(v["r_norm"]) * 120.0, 2.0)
                            d_est = float(np.clip(self._cam_fx_r / r_px, 0.8, 30.0))
                            rel_gx = float(v["dx"]) * self._cam_half_w_over_fx * d_est
                            rel_gy = float(v["dy"]) * self._cam_half_h_over_fy * d_est
                            rel_gz = -d_est
                            up_cam = self._R_cam_nom_T @ (-self.last_g_body)
                            rel_px = rel_gx + 0.0767 * float(up_cam[0])
                            rel_py = rel_gy + 0.0767 * float(up_cam[1])
                            rel_pz = rel_gz + 0.0767 * float(up_cam[2]) - 0.0977
                            d_p = max(-rel_pz, 0.3)
                            self._plate_mem_dx = float(np.clip((rel_px / d_p) * self._cam_2fx_over_w, -1.5, 1.5))
                            self._plate_mem_dy = float(np.clip((rel_py / d_p) * self._cam_2fy_over_h, -1.5, 1.5))
                        self._vis_mem_dx = float(v["dx"])
                        self._vis_mem_dy = float(v["dy"])
                        self._vis_mem_r = float(v["r_norm"])
                        self._vis_seen_ever = 1.0
                    else:
                        self._lam_dot_x *= 0.85
                        self._lam_dot_y *= 0.85
                        self._vis_r_dot *= 0.85
                if not self.obs_history:
                    for _ in range(self.obs_stack):
                        self.obs_history.append(frame.copy())
                else:
                    self.obs_history.append(frame.copy())
                raw_outer = np.concatenate(list(self.obs_history), axis=0).astype(np.float64)
                if fv >= 3:
                    extra = np.array([
                        np.clip(self._t_air / 2.5, 0.0, 1.5),
                        np.clip(self._drag_decel_ema, -3.0, 5.0),
                        np.clip(self._lam_dot_x, -3.0, 3.0),
                        np.clip(self._lam_dot_y, -3.0, 3.0),
                        np.clip(self._vis_r_dot, -3.0, 3.0),
                        np.clip(self._vis_mem_dx, -1.5, 1.5),
                        np.clip(self._vis_mem_dy, -1.5, 1.5),
                        np.clip(self._vis_mem_r, 0.0, 1.0),
                        np.clip(self._plate_mem_dx, -1.5, 1.5),
                        np.clip(self._plate_mem_dy, -1.5, 1.5),
                        self._vis_seen_ever,
                    ], dtype=np.float64)
                    raw_outer = np.concatenate([raw_outer, extra], axis=0)
                elif fv == 2:
                    extra = np.array([
                        np.clip((self._v_launch_int - 18.63) / 3.0, -3.0, 3.0),
                        np.clip(self._drag_decel_ema, -3.0, 5.0),
                        np.clip(self._lam_dot_x, -3.0, 3.0),
                        np.clip(self._lam_dot_y, -3.0, 3.0),
                        np.clip(self._vis_mem_dx, -1.5, 1.5),
                        np.clip(self._vis_mem_dy, -1.5, 1.5),
                        np.clip(self._vis_mem_r, 0.0, 1.0),
                        self._vis_seen_ever,
                    ], dtype=np.float64)
                    raw_outer = np.concatenate([raw_outer, extra], axis=0)
                if fv >= 3 and getattr(self, "_mask_t_air", False) and raw_outer.shape[0] > self.obs_stack * self.obs_frame_dim:
                    raw_outer[self.obs_stack * self.obs_frame_dim] = 0.0
                norm_outer = np.clip((raw_outer - self._outer_mean) / self._outer_std, -10.0, 10.0)
                with torch.no_grad():
                    o_t = torch.from_numpy(norm_outer.astype(np.float32)).unsqueeze(0)
                    if getattr(self, "_outer_arch", "mlp") == "gru_v1":
                        x_step = o_t[:, -self._outer_gru_in:]
                        e_t = self._outer_enc(x_step).unsqueeze(0)  # (1, 1, H)
                        g_out, self._outer_gru_h = self._outer_gru(e_t, self._outer_gru_h)
                        h_t = self._outer_head_mlp(g_out.squeeze(0))
                        raw_cmd = torch.clamp(self._outer_head(h_t), -1.0, 1.0).squeeze(0).numpy().astype(np.float64)
                    else:
                        raw_cmd = torch.clamp(self._outer_head(self._outer_net(o_t)), -1.0, 1.0).squeeze(0).numpy().astype(np.float64)
                if fv >= 3:
                    outer_cmd = np.clip(0.70 * raw_cmd + 0.30 * self._prev_outer_cmd, -1.0, 1.0)
                else:
                    outer_cmd = raw_cmd
                if on_rail:
                    outer_cmd = np.zeros(2, dtype=np.float64)
                self._prev_outer_cmd = outer_cmd.copy()
                in_frame = np.array([
                    np.clip(self.last_gyro[0] / 5.0, -5.0, 5.0),
                    np.clip(self.last_gyro[1] / 5.0, -5.0, 5.0),
                    np.clip(self.last_gyro[2] / 5.0, -5.0, 5.0),
                    np.clip(self.last_accel[0] / 10.0, -5.0, 5.0),
                    np.clip(self.last_accel[1] / 10.0, -5.0, 5.0),
                    np.clip(self.last_accel[2] / 10.0, -5.0, 5.0),
                    self.last_g_body[0], self.last_g_body[1], self.last_g_body[2],
                    self.prev_action[0], self.prev_action[1], self.prev_action[2], self.prev_action[3],
                    np.clip(outer_cmd[0], -1.0, 1.0),
                    np.clip(outer_cmd[1], -1.0, 1.0),
                ], dtype=np.float64)
                if not self._inner_history:
                    for _ in range(self._inner_stack):
                        self._inner_history.append(in_frame.copy())
                else:
                    self._inner_history.append(in_frame.copy())
                raw_inner = np.concatenate(list(self._inner_history), axis=0).astype(np.float64)
                norm_inner = np.clip((raw_inner - self._inner_mean) / self._inner_std, -10.0, 10.0)
                with torch.no_grad():
                    i_t = torch.from_numpy(norm_inner.astype(np.float32)).unsqueeze(0)
                    act = torch.clamp(self._inner_head(self._inner_net(i_t)), -1.0, 1.0).squeeze(0).numpy().astype(np.float64)
                if on_rail:
                    act = np.zeros(4, dtype=np.float64)
            else:
                obs_in = self._build_policy_input(t_cur, on_rail)
                act, _ = self.model.predict(obs_in, deterministic=True)
                act = np.clip(np.asarray(act, dtype=np.float64).reshape(4), -1.0, 1.0)
            self.prev_action = act.copy()
            if self.cmd_drop_prob <= 0.0 or float(self._rng.random()) >= self.cmd_drop_prob:
                jit = float(self._rng.uniform(-self.cmd_jitter_s, self.cmd_jitter_s)) if self.cmd_jitter_s > 0.0 else 0.0
                self.action_queue.append((t_cur + max(0.0, self.cmd_delay_s + jit), act.copy()))

        # 4. Deliver arrived downlink commands to 330 Hz servos
        while self.action_queue and self.action_queue[0][0] <= t_cur + 1e-12:
            _, cmd_act = self.action_queue.popleft()
            fin_norm = decoupled_action_to_fins(cmd_act, mixer_version=self.mixer_version) if self.use_decoupled_x_basis else cmd_act
            self._last_target_deg = fin_norm * self.servos.limit_deg
            self.servos.set_command_deg(self._last_target_deg)

        if on_rail:
            self._last_target_deg = np.zeros(4, dtype=np.float64)
            self.servos.set_command_deg(self._last_target_deg)

        fin_deg = self.servos.step(t_cur, float(dt_s))
        return np.radians(fin_deg)

    def telemetry(self) -> dict:
        oc = getattr(self, "_prev_outer_cmd", np.zeros(2, dtype=np.float64))
        cmax = float(getattr(self, "_cmd_accel_max", 3.5))
        # Specific aerodynamic acceleration in body X/Y (subtract gravity component in body frame, convert m/s^2 -> g)
        ax_g = float(self.last_accel[0]) / 9.81
        ay_g = float(self.last_accel[1]) / 9.81
        return dict(
            ctrl_mode=self.mode,
            mcu_state=f"RL_PPO({self.tag})",
            mcu_fin_target_deg=self._last_target_deg.tolist(),
            servo_actual_deg=self.servos.actual_deg.tolist(),
            vision_detected=bool(self.last_vis["detected"] > 0.5),
            vision_seen_ever=bool(getattr(self, "_vis_seen_ever", 0.0) > 0.5),
            vision_dx=float(self.last_vis.get("dx", 0.0)),
            vision_dy=float(self.last_vis.get("dy", 0.0)),
            vision_yaw_deg=round(float(self.last_vis["dx"]) * 35.0, 2),
            vision_pitch_deg=round(float(self.last_vis["dy"]) * 25.0, 2),
            is_hierarchical=bool(getattr(self, "is_hierarchical", False)),
            outer_cmd=[float(oc[0]), float(oc[1])],
            outer_cmd_max_g=cmax,
            actual_acc_g=[ax_g, ay_g],
        )

    def summary(self) -> dict:
        return dict(
            mode=self.mode,
            model_dir=str(self.model_dir),
            tag=self.tag,
            control_hz=self.control_hz,
        )

    def live_state(self, sim_time_s: float = 0.0) -> dict:
        return dict(sim_time_s=float(sim_time_s), mode=self.mode, model_dir=str(self.model_dir))

    def apply_live_config(self, cfg: dict):
        pass
