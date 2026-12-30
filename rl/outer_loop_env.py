"""Stage 2 Hierarchical Outer-Loop Visual Guidance Wrapper on MuJoCo Warp GPU.

Freezes a trained Stage 1 Inner-Loop Overload Controller (best_inner_loop.pt) inside
the full-mission GpuDartVecEnv (launch rail + base + 13.6x12.4cm top plate + 80Hz green
beacon vision + UART delay + full DR).

Stage 2 v2 Enhancements (100% Onboard Sim2Real — ZERO privileged state):
  1. Masks out absolute `sim_time` from Actor obs so the policy CANNOT memorize
     open-loop time curves and MUST learn true IMU + visual closed-loop guidance.
  2. Appends 8 persistent onboard flight-memory & strapdown seeker features:
     - v_launch_est : IMU axial launch acceleration integral during rail phase
     - drag_decel_ema : free-flight IMU axial deceleration EMA (senses mass/drag/wind)
     - lam_dot_x, lam_dot_y : strapdown inertial LOS rates (camera rate + IMU gyro)
     - vis_mem_dx, vis_mem_dy, vis_mem_r : persistent last-valid green beacon memory
     - vis_seen_ever : 1.0 once green beacon has been acquired in current flight

Outer-Loop Action Space: 2D aerodynamic overload command
  outer_act = [a_x_cmd_norm (left/right), a_y_cmd_norm (up/down lift)] in [-1, 1]^2
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from gpu_dart_env import GpuDartVecEnv

OUTER_EXTRA_DIM_V2 = 8
OUTER_EXTRA_DIM_V3 = 11
OUTER_EXTRA_DIM = OUTER_EXTRA_DIM_V3
OUTER_FEATURE_VERSION = 3
PLATE_DZ_FROM_GREEN_M = 0.0767
PLATE_DBACK_FROM_GREEN_M = 0.0977


class FrozenInnerLoopController(nn.Module):
    """Lightweight frozen GPU module for Stage 1 overload inner-loop inference."""

    def __init__(self, ckpt_path: str | Path, device: str | torch.device = "cuda"):
        super().__init__()
        ckpt = torch.load(str(ckpt_path), map_location=device)
        self.obs_stack = int(ckpt["obs_stack"])
        self.obs_frame_dim = int(ckpt["obs_frame_dim"])
        self.actor_dim = int(ckpt["actor_dim"])
        self.cmd_accel_max = float(ckpt.get("cmd_accel_max", 3.5))

        self.policy_net = nn.Sequential(
            nn.Linear(self.actor_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
        ).to(device)
        self.action_net = nn.Linear(128, 4).to(device)
        self.policy_net.load_state_dict(ckpt["policy_net_state_dict"])
        self.action_net.load_state_dict(ckpt["action_net_state_dict"])
        self.register_buffer("actor_mean", ckpt["actor_mean"].to(device=device, dtype=torch.float32))
        self.register_buffer("actor_std", torch.sqrt(ckpt["actor_var"].to(device=device, dtype=torch.float32) + 1e-8))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, inner_obs_flat: torch.Tensor) -> torch.Tensor:
        norm = torch.clamp((inner_obs_flat - self.actor_mean) / self.actor_std, -10.0, 10.0)
        return torch.clamp(self.action_net(self.policy_net(norm)), -1.0, 1.0)


class OuterLoopGuidedEnv:
    """Wraps GpuDartVecEnv with a frozen Stage 1 inner-loop controller (2D action space)."""

    def __init__(
        self,
        inner_ckpt_path: str | Path,
        num_envs: int = 4096,
        device: str = "cuda",
        curriculum_level: float = 0.0,
        use_rail: bool = True,
        domain_randomization: bool = True,
        seed: int = 42,
        scene_bundle: dict | None = None,
        outer_obs_stack: int = 10,
        feature_version: int = OUTER_FEATURE_VERSION,
        target_mode: str = "base",
    ):
        self.device = torch.device(device)
        self.feature_version = int(feature_version)
        self.inner = FrozenInnerLoopController(inner_ckpt_path, device=self.device)
        self.env = GpuDartVecEnv(
            num_envs=num_envs,
            device=str(self.device),
            control_hz=50.0,
            physics_dt=0.001,
            max_flight_s=3.5,
            curriculum_level=curriculum_level,
            use_rail=use_rail,
            domain_randomization=domain_randomization,
            seed=seed,
            scene_bundle=scene_bundle,
            backend="warp",
            warp_nconmax=32,
            warp_njmax=64,
            obs_stack=outer_obs_stack,
            target_mode=target_mode,
        )
        self.num_envs = self.env.num_envs
        if self.feature_version >= 3:
            self.extra_dim = OUTER_EXTRA_DIM_V3
        elif self.feature_version == 2:
            self.extra_dim = OUTER_EXTRA_DIM_V2
        else:
            self.extra_dim = 0
        self.actor_dim = self.env.actor_dim + self.extra_dim
        self.critic_dim = self.env.critic_dim + self.extra_dim
        self.action_dim = 2
        self.inner_history = torch.zeros(
            (self.num_envs, self.inner.obs_stack, self.inner.obs_frame_dim),
            device=self.device,
            dtype=torch.float32,
        )
        self.last_outer_cmd = torch.zeros((self.num_envs, 2), device=self.device, dtype=torch.float32)

        # Camera pixel-rate -> rad/s conversion factors for strapdown inertial LOS rate
        self._cam_sx = float(5.0 * (self.env.cam_w / (2.0 * self.env.cam_fx)))
        self._cam_sy = float(5.0 * (self.env.cam_h / (2.0 * self.env.cam_fy)))
        self._cam_half_w_over_fx = float(0.5 * self.env.cam_w / self.env.cam_fx)
        self._cam_half_h_over_fy = float(0.5 * self.env.cam_h / self.env.cam_fy)
        self._cam_2fx_over_w = float(2.0 * self.env.cam_fx / self.env.cam_w)
        self._cam_2fy_over_h = float(2.0 * self.env.cam_fy / self.env.cam_h)
        self._cam_fx_r = float(self.env.cam_fx * self.env.target_radius_m)
        self._gyro_sign_x = 1.0 if self.env.invert_180 else -1.0
        self._gyro_sign_y = -1.0 if self.env.invert_180 else 1.0

        # Nominal camera rotation in body frame (100% onboard known mounting angle, NO privileged DR offset)
        import math as _math
        _pc = self.env.rand_cfg.get("perception_and_contact", {})
        _cp_nom = float(_pc.get("camera_pitch_offset_deg", {}).get("value", -5.0)) * (_math.pi / 180.0)
        _cy_nom = float(_pc.get("camera_yaw_offset_deg", {}).get("value", 0.0)) * (_math.pi / 180.0)
        _cp, _sp = _math.cos(_cp_nom), _math.sin(_cp_nom)
        _cy, _sy = _math.cos(_cy_nom), _math.sin(_cy_nom)
        _Rp = torch.tensor([[1.0, 0.0, 0.0], [0.0, _cp, -_sp], [0.0, _sp, _cp]], device=self.device, dtype=torch.float32)
        _Ry = torch.tensor([[_cy, 0.0, _sy], [0.0, 1.0, 0.0], [-_sy, 0.0, _cy]], device=self.device, dtype=torch.float32)
        _Rcb = _Ry @ _Rp
        if self.env.invert_180:
            _Rcb = torch.diag(torch.tensor([-1.0, -1.0, 1.0], device=self.device, dtype=torch.float32)) @ _Rcb
        self._R_cam_nom_T = _Rcb.T.contiguous()  # (3, 3)

        # Persistent 100% onboard flight-memory state buffers
        self.v_launch_int = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.t_air = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.drag_decel_ema = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.lam_dot_x = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.lam_dot_y = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.vis_r_dot = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.vis_mem_dx = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.vis_mem_dy = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.vis_mem_r = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.plate_mem_dx = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.plate_mem_dy = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        self.vis_seen_ever = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)

    def set_curriculum(self, level: float):
        self.env.set_curriculum_level(level)

    def _reset_onboard_memory(self, ids: torch.Tensor):
        self.v_launch_int[ids] = 0.0
        self.t_air[ids] = 0.0
        self.drag_decel_ema[ids] = 0.0
        self.lam_dot_x[ids] = 0.0
        self.lam_dot_y[ids] = 0.0
        self.vis_r_dot[ids] = 0.0
        self.vis_mem_dx[ids] = 0.0
        self.vis_mem_dy[ids] = 0.0
        self.vis_mem_r[ids] = 0.0
        self.plate_mem_dx[ids] = 0.0
        self.plate_mem_dy[ids] = 0.0
        self.vis_seen_ever[ids] = 0.0

    def _update_onboard_memory(self):
        e = self.env
        dt_c = float(e.control_dt)
        on_r = e.rail_on
        # 1. On-rail IMU axial acceleration integral (v2 compat) & post-release onboard air clock (v3)
        a_fwd = (-e.last_accel[:, 2]).clamp(min=0.0, max=600.0)
        self.v_launch_int = torch.where(on_r, self.v_launch_int + a_fwd * dt_c, self.v_launch_int)
        self.t_air = torch.where(on_r, torch.zeros_like(self.t_air), self.t_air + dt_c)
        # 2. Free-flight axial aerodynamic drag deceleration EMA (senses C_d/m and headwind/tailwind)
        drag_norm = (e.last_accel[:, 2] / 5.0).clamp(-3.0, 5.0)
        self.drag_decel_ema = torch.where(
            on_r,
            torch.zeros_like(self.drag_decel_ema),
            0.88 * self.drag_decel_ema + 0.12 * drag_norm,
        )
        # 3. Strapdown inertial line-of-sight rates (camera angular rate + IMU body gyro)
        det = e.vis_det > 0.5
        raw_lx = (self._cam_sx * e.vis_vdx + self._gyro_sign_x * e.last_gyro[:, 1]).clamp(-3.0, 3.0)
        raw_ly = (self._cam_sy * e.vis_vdy + self._gyro_sign_y * e.last_gyro[:, 0]).clamp(-3.0, 3.0)
        self.lam_dot_x = torch.where(det, 0.55 * self.lam_dot_x + 0.45 * raw_lx, 0.85 * self.lam_dot_x)
        self.lam_dot_y = torch.where(det, 0.55 * self.lam_dot_y + 0.45 * raw_ly, 0.85 * self.lam_dot_y)
        # 4. Apparent green-beacon radius growth rate EMA (closing speed / wind / mass cue)
        has_prev_r = det & (self.vis_mem_r > 0.005)
        raw_rdot = ((e.vis_r_norm - self.vis_mem_r) / dt_c).clamp(-3.0, 3.0)
        self.vis_r_dot = torch.where(has_prev_r, 0.60 * self.vis_r_dot + 0.40 * raw_rdot, 0.85 * self.vis_r_dot)
        # 5. Onboard pinhole projection of top landing plate center (+7.67cm up, +9.77cm behind green LED)
        if self.feature_version >= 3:
            r_px = (e.vis_r_norm * 120.0).clamp(min=2.0)
            d_est = (self._cam_fx_r / r_px).clamp(0.8, 30.0)
            rel_gx = e.vis_dx * self._cam_half_w_over_fx * d_est
            rel_gy = e.vis_dy * self._cam_half_h_over_fy * d_est
            rel_gz = -d_est
            up_cam = torch.matmul(-e.last_g_body, self._R_cam_nom_T.T)  # R_cam_nom^T @ (-g_body)
            rel_px = rel_gx + PLATE_DZ_FROM_GREEN_M * up_cam[:, 0]
            rel_py = rel_gy + PLATE_DZ_FROM_GREEN_M * up_cam[:, 1]
            rel_pz = rel_gz + PLATE_DZ_FROM_GREEN_M * up_cam[:, 2] - PLATE_DBACK_FROM_GREEN_M
            d_p = (-rel_pz).clamp(min=0.3)
            p_dx = ((rel_px / d_p) * self._cam_2fx_over_w).clamp(-1.5, 1.5)
            p_dy = ((rel_py / d_p) * self._cam_2fy_over_h).clamp(-1.5, 1.5)
            self.plate_mem_dx = torch.where(det, p_dx, self.plate_mem_dx)
            self.plate_mem_dy = torch.where(det, p_dy, self.plate_mem_dy)
        # 6. Persistent green-beacon memory across the full flight
        self.vis_mem_dx = torch.where(det, e.vis_dx, self.vis_mem_dx)
        self.vis_mem_dy = torch.where(det, e.vis_dy, self.vis_mem_dy)
        self.vis_mem_r = torch.where(det, e.vis_r_norm, self.vis_mem_r)
        self.vis_seen_ever = torch.where(det, torch.ones_like(self.vis_seen_ever), self.vis_seen_ever)

    def _build_extra_tensor(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        sl = slice(None) if ids is None else ids
        if self.feature_version >= 3:
            return torch.stack((
                (self.t_air[sl] / 2.5).clamp(0.0, 1.5),
                self.drag_decel_ema[sl].clamp(-3.0, 5.0),
                self.lam_dot_x[sl].clamp(-3.0, 3.0),
                self.lam_dot_y[sl].clamp(-3.0, 3.0),
                self.vis_r_dot[sl].clamp(-3.0, 3.0),
                self.vis_mem_dx[sl].clamp(-1.5, 1.5),
                self.vis_mem_dy[sl].clamp(-1.5, 1.5),
                self.vis_mem_r[sl].clamp(0.0, 1.0),
                self.plate_mem_dx[sl].clamp(-1.5, 1.5),
                self.plate_mem_dy[sl].clamp(-1.5, 1.5),
                self.vis_seen_ever[sl],
            ), dim=-1)
        return torch.stack((
            ((self.v_launch_int[sl] - 18.63) / 3.0).clamp(-3.0, 3.0),
            self.drag_decel_ema[sl].clamp(-3.0, 5.0),
            self.lam_dot_x[sl].clamp(-3.0, 3.0),
            self.lam_dot_y[sl].clamp(-3.0, 3.0),
            self.vis_mem_dx[sl].clamp(-1.5, 1.5),
            self.vis_mem_dy[sl].clamp(-1.5, 1.5),
            self.vis_mem_r[sl].clamp(0.0, 1.0),
            self.vis_seen_ever[sl],
        ), dim=-1)

    def _augment_obs(self, obs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if self.feature_version < 2:
            return obs
        B = self.num_envs
        # Mask out absolute sim_time (index 20 in each 22-dim frame) from Actor obs
        # so the policy relies on clean post-release t_air + IMU + visual closed-loop guidance!
        hist = obs["actor"].view(B, self.env.obs_stack, self.env.obs_frame_dim).clone()
        hist[:, :, 20] = 0.0
        actor_base = hist.reshape(B, self.env.actor_dim)
        extra = self._build_extra_tensor()
        return {
            "actor": torch.cat((actor_base, extra), dim=-1),
            "critic": torch.cat((obs["critic"], extra), dim=-1),
        }

    def build_obs(self) -> dict[str, torch.Tensor]:
        return self._augment_obs(self.env._build_obs())

    def _make_inner_frame(self, ids: torch.Tensor, cmd_norm: torch.Tensor) -> torch.Tensor:
        e = self.env
        return torch.stack((
            (e.last_gyro[ids, 0] / 5.0).clamp(-5.0, 5.0),
            (e.last_gyro[ids, 1] / 5.0).clamp(-5.0, 5.0),
            (e.last_gyro[ids, 2] / 5.0).clamp(-5.0, 5.0),
            (e.last_accel[ids, 0] / 10.0).clamp(-5.0, 5.0),
            (e.last_accel[ids, 1] / 10.0).clamp(-5.0, 5.0),
            (e.last_accel[ids, 2] / 10.0).clamp(-5.0, 5.0),
            e.last_g_body[ids, 0],
            e.last_g_body[ids, 1],
            e.last_g_body[ids, 2],
            e.prev_action[ids, 0],
            e.prev_action[ids, 1],
            e.prev_action[ids, 2],
            e.prev_action[ids, 3],
            cmd_norm[:, 0].clamp(-1.0, 1.0),
            cmd_norm[:, 1].clamp(-1.0, 1.0),
        ), dim=-1)

    @torch.no_grad()
    def reset_all(self) -> dict[str, torch.Tensor]:
        obs = self.env.reset_all()
        self.last_outer_cmd.zero_()
        self._reset_onboard_memory(self.env.b_idx)
        f0 = self._make_inner_frame(self.env.b_idx, self.last_outer_cmd)
        self.inner_history[:] = f0.unsqueeze(1).expand(self.num_envs, self.inner.obs_stack, self.inner.obs_frame_dim)
        return self._augment_obs(obs)

    @torch.no_grad()
    def reset_idx(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        self.env.reset_idx(env_ids)
        self.last_outer_cmd[env_ids] = 0.0
        self._reset_onboard_memory(env_ids)
        f0 = self._make_inner_frame(env_ids, self.last_outer_cmd[env_ids])
        self.inner_history[env_ids] = f0.unsqueeze(1).expand(env_ids.numel(), self.inner.obs_stack, self.inner.obs_frame_dim)

    @torch.no_grad()
    def step(self, outer_actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, Any]]:
        raw_cmd = outer_actions.to(device=self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        prev_cmd = self.last_outer_cmd
        if self.feature_version >= 3:
            # 1st-order outer-loop command filter (0.70*new + 0.30*prev) suppresses 20ms chatter
            cmd_norm = (0.70 * raw_cmd + 0.30 * prev_cmd).clamp(-1.0, 1.0)
        else:
            cmd_norm = raw_cmd
        # Zero outer command while on launch rail
        was_on_rail = self.env.rail_on
        cmd_norm = torch.where(was_on_rail[:, None], torch.zeros_like(cmd_norm), cmd_norm)
        d_ocmd_sq = ((cmd_norm - prev_cmd) ** 2).sum(dim=-1)
        self.last_outer_cmd = cmd_norm

        # Inject current outer command into inner-loop observation & query frozen Stage 1 controller
        cur_frame = self._make_inner_frame(self.env.b_idx, cmd_norm)
        inner_in = torch.cat((self.inner_history[:, 1:, :], cur_frame.unsqueeze(1)), dim=1)
        fin_act = self.inner(inner_in.reshape(self.num_envs, self.inner.actor_dim))
        fin_act = torch.where(was_on_rail[:, None], torch.zeros_like(fin_act), fin_act)

        obs, rew, dones, info = self.env.step(fin_act)
        if self.feature_version >= 3:
            # Outer-loop smoothness + command-energy + soft anti-saturation regularization:
            # suppresses 20ms non-minimum-phase oscillation and terminal full-deflection stall
            # (1,000-ep diagnostic showed low-sat flights hit 92-93% vs 57-62% when slamming >0.95).
            ocmd_sq = (cmd_norm ** 2).sum(dim=-1)
            sat_pen = ((cmd_norm.abs() - 0.85).clamp(min=0.0) ** 2).sum(dim=-1)
            rew = rew - torch.where(
                (~was_on_rail) & (~dones),
                0.08 * d_ocmd_sq + 0.05 * ocmd_sq + 0.15 * sat_pen,
                torch.zeros_like(rew),
            )
        if self.feature_version >= 2:
            self._update_onboard_memory()
            if "trunc_ids" in info and "trunc_critic_obs" in info:
                t_ids = info["trunc_ids"]
                extra_t = self._build_extra_tensor(t_ids)
                info["trunc_critic_obs"] = torch.cat((info["trunc_critic_obs"], extra_t), dim=-1)

        # Commit updated inner-loop history & reset onboard memory for finished worlds
        self.inner_history = inner_in
        if dones.any():
            d_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
            self.last_outer_cmd[d_ids] = 0.0
            self._reset_onboard_memory(d_ids)
            f0 = self._make_inner_frame(d_ids, self.last_outer_cmd[d_ids])
            self.inner_history[d_ids] = f0.unsqueeze(1).expand(d_ids.numel(), self.inner.obs_stack, self.inner.obs_frame_dim)
        return self._augment_obs(obs), rew, dones, info
